"""Time-dependent deformation of concrete: EN 1992-1-1:2004 (+ SCM correction).

Implements, with explicit units (MPa, mm, days, micro-strain):

* Creep coefficient  phi(t, t0) = phi_0 * beta_c(t, t0)          (Annex B)
* Drying shrinkage   eps_cd(t)  = beta_ds(t, ts) * k_h * eps_cd,0 (3.1.4(6))
* Autogenous shrink. eps_ca(t)  = beta_as(t) * eps_ca(inf)        (3.1.4(6))
* Total shrinkage    eps_cs     = eps_cd + eps_ca

Two variants are computed side by side:

``modified=False``  *Standard EC2*: binder-blind, cement class R (CEM I 42.5R).
``modified=True``   *Modified EC2*: an SCM correction layer that
    (i)   shifts the effective cement-class exponent alpha (slower early
          hydration of FA/GGBFS binders -> "slower" cement class),
    (ii)  scales creep by eta_phi,SCM,
    (iii) scales autogenous shrinkage by eta_ca,SCM (pore refinement /
          self-desiccation) and drying shrinkage by eta_cd,SCM.

IMPORTANT: the default SCM coefficients in :class:`SCMCoefficients` are
*illustrative* values reflecting qualitative trends reported in the
literature (they are NOT taken from EN 1992-1-1, fib MC2010 or prEN
1992-1-1 text). Calibrate them on your own test data before publishing.

All functions are NumPy-vectorised and broadcast over array-valued
``fcm``, ``rh`` and ``h0`` (used by the Monte Carlo module).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Union

import numpy as np

ArrayLike = Union[float, np.ndarray]

#: Cement-class exponent alpha of Eq. (B.9): S = -1, N = 0, R = +1
ALPHA_CLASS: Dict[str, float] = {"S": -1.0, "N": 0.0, "R": 1.0}
#: Drying-shrinkage coefficients of Eq. (3.11) for classes S, N, R
_ALPHA_DS1 = (3.0, 4.0, 6.0)
_ALPHA_DS2 = (0.13, 0.12, 0.11)
#: Table 3.3 (k_h versus h0)
_KH_H0 = (100.0, 200.0, 300.0, 500.0)
_KH_VAL = (1.00, 0.85, 0.75, 0.70)

T_MAX_DAYS = 18250.0   # 50 years


@dataclass(frozen=True)
class EnvConditions:
    """Environment, geometry and age parameters.

    rh : relative humidity [%];  h0 : notional size 2*Ac/u [mm]
    t0 : age at loading [days]; ts : age at start of drying [days]
    """

    rh: ArrayLike = 60.0
    h0: ArrayLike = 200.0
    t0: float = 28.0
    ts: float = 7.0


@dataclass(frozen=True)
class SCMCoefficients:
    """Illustrative SCM correction coefficients (calibrate before use).

    Linear in the mass fraction of the binder replaced by the SCM:
        eta_X = 1 + a_X_FA * fa_frac + a_X_SL * sl_frac
    ``alpha_shift_*`` reduce the cement-class exponent alpha:
        alpha_eff = max(-1, alpha_cem - shift_FA*fa - shift_SL*sl)
    """

    alpha_shift_fa: float = 2.0
    alpha_shift_sl: float = 1.5
    phi_fa: float = -0.15      # fly ash lowers long-term creep
    phi_sl: float = 0.10       # GGBFS slightly raises creep at 28-d loading
    ca_fa: float = 0.10
    ca_sl: float = 0.60        # GGBFS: pronounced autogenous shrinkage
    cd_fa: float = 0.10
    cd_sl: float = 0.15


@dataclass(frozen=True)
class ConcreteProperties:
    """Concrete data entering the EC2 equations."""

    fcm: ArrayLike                    # mean 28-d cylinder strength [MPa]
    fa_frac: float = 0.0              # FA / binder (mass)
    sl_frac: float = 0.0              # GGBFS / binder (mass)
    cement_class: str = "R"           # S, N or R (CEM I 42.5R -> R)

    @property
    def fck(self) -> ArrayLike:
        """f_ck = f_cm - 8 MPa (EN 1992-1-1, Table 3.1)."""
        return np.asarray(self.fcm, dtype=float) - 8.0


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def effective_alpha(props: ConcreteProperties, modified: bool,
                    scm: SCMCoefficients = SCMCoefficients()) -> float:
    """Cement-class exponent alpha (continuous in the modified model)."""
    a = ALPHA_CLASS[props.cement_class]
    if modified:
        a = a - scm.alpha_shift_fa * props.fa_frac - scm.alpha_shift_sl * props.sl_frac
    return float(np.clip(a, -1.0, 1.0))


def eta_factors(props: ConcreteProperties, modified: bool,
                scm: SCMCoefficients = SCMCoefficients()) -> Dict[str, float]:
    """SCM scale factors eta_phi, eta_ca, eta_cd (all 1.0 for standard EC2)."""
    if not modified:
        return {"phi": 1.0, "ca": 1.0, "cd": 1.0}
    fa, sl = props.fa_frac, props.sl_frac
    return {
        "phi": max(0.0, 1.0 + scm.phi_fa * fa + scm.phi_sl * sl),
        "ca": max(0.0, 1.0 + scm.ca_fa * fa + scm.ca_sl * sl),
        "cd": max(0.0, 1.0 + scm.cd_fa * fa + scm.cd_sl * sl),
    }


def adjusted_loading_age(t0: float, alpha: float) -> float:
    """Eq. (B.9): t0 = t0,T * (9/(2 + t0,T^1.2) + 1)^alpha >= 0.5 d."""
    return max(0.5, t0 * (9.0 / (2.0 + t0 ** 1.2) + 1.0) ** alpha)


# --------------------------------------------------------------------------
# Creep (Annex B)
# --------------------------------------------------------------------------
def alpha_factors(fcm: ArrayLike):
    """alpha_1, alpha_2, alpha_3 of Eq. (B.8c); equal to 1 for f_cm <= 35 MPa."""
    fcm = np.asarray(fcm, dtype=float)
    hi = fcm > 35.0
    r = 35.0 / np.maximum(fcm, 1e-9)
    return (np.where(hi, r ** 0.7, 1.0), np.where(hi, r ** 0.2, 1.0),
            np.where(hi, r ** 0.5, 1.0))


def phi_rh(fcm: ArrayLike, rh: ArrayLike, h0: ArrayLike) -> np.ndarray:
    """Eqs. (B.3a/b): influence of relative humidity and size on phi_0."""
    a1, a2, _ = alpha_factors(fcm)
    rh = np.asarray(rh, dtype=float)
    h0 = np.asarray(h0, dtype=float)
    return (1.0 + (1.0 - rh / 100.0) / (0.1 * h0 ** (1.0 / 3.0)) * a1) * a2


def beta_fcm(fcm: ArrayLike) -> np.ndarray:
    """Eq. (B.4): beta(f_cm) = 16.8 / sqrt(f_cm)  [f_cm in MPa]."""
    return 16.8 / np.sqrt(np.asarray(fcm, dtype=float))


def beta_t0(t0_adj: float) -> float:
    """Eq. (B.5): beta(t0) = 1 / (0.1 + t0^0.20)."""
    return 1.0 / (0.1 + t0_adj ** 0.20)


def beta_h(fcm: ArrayLike, rh: ArrayLike, h0: ArrayLike) -> np.ndarray:
    """Eqs. (B.8a/b): beta_H with the upper limit 1500*alpha_3."""
    _, _, a3 = alpha_factors(fcm)
    rh = np.asarray(rh, dtype=float)
    h0 = np.asarray(h0, dtype=float)
    bh = 1.5 * (1.0 + (0.012 * rh) ** 18) * h0 + 250.0 * a3
    return np.minimum(bh, 1500.0 * a3)


def creep_coefficient(t: ArrayLike, props: ConcreteProperties, env: EnvConditions,
                      modified: bool = False,
                      scm: SCMCoefficients = SCMCoefficients()) -> np.ndarray:
    """Creep coefficient phi(t, t0) [-]; zero for t <= t0.

    phi(t, t0) = phi_0 * beta_c(t, t0),  phi_0 = phi_RH * beta(fcm) * beta(t0),
    beta_c = ((t - t0)/(beta_H + t - t0))^0.3.
    """
    t = np.asarray(t, dtype=float)
    alpha = effective_alpha(props, modified, scm)
    t0_adj = adjusted_loading_age(env.t0, alpha)
    phi0 = phi_rh(props.fcm, env.rh, env.h0) * beta_fcm(props.fcm) * beta_t0(t0_adj)
    dt = np.maximum(t - env.t0, 0.0)
    bc = (dt / (beta_h(props.fcm, env.rh, env.h0) + dt)) ** 0.3
    return eta_factors(props, modified, scm)["phi"] * phi0 * bc


# --------------------------------------------------------------------------
# Shrinkage (3.1.4)
# --------------------------------------------------------------------------
def k_h(h0: ArrayLike) -> np.ndarray:
    """Table 3.3, linearly interpolated (clamped outside 100-500 mm)."""
    return np.interp(np.asarray(h0, dtype=float), _KH_H0, _KH_VAL)


def eps_cd0(props: ConcreteProperties, env: EnvConditions, alpha: float) -> np.ndarray:
    """Eq. (B.11): nominal unrestrained drying shrinkage [-] (strain, not 1e-6)."""
    a1 = np.interp(alpha, (-1.0, 0.0, 1.0), _ALPHA_DS1)
    a2 = np.interp(alpha, (-1.0, 0.0, 1.0), _ALPHA_DS2)
    rh = np.asarray(env.rh, dtype=float)
    beta_rh = 1.55 * (1.0 - (rh / 100.0) ** 3)                      # Eq. (B.12)
    fcm = np.asarray(props.fcm, dtype=float)
    return 0.85 * (220.0 + 110.0 * a1) * np.exp(-a2 * fcm / 10.0) * 1e-6 * beta_rh


def drying_shrinkage(t: ArrayLike, props: ConcreteProperties, env: EnvConditions,
                     modified: bool = False,
                     scm: SCMCoefficients = SCMCoefficients()) -> np.ndarray:
    """eps_cd(t) in micro-strain; beta_ds = (t-ts)/((t-ts) + 0.04*sqrt(h0^3))."""
    t = np.asarray(t, dtype=float)
    alpha = effective_alpha(props, modified, scm)
    h0 = np.asarray(env.h0, dtype=float)
    dts = np.maximum(t - env.ts, 0.0)
    beta_ds = dts / (dts + 0.04 * np.sqrt(h0 ** 3))
    eps = beta_ds * k_h(h0) * eps_cd0(props, env, alpha)
    return eta_factors(props, modified, scm)["cd"] * eps * 1e6


def autogenous_shrinkage(t: ArrayLike, props: ConcreteProperties,
                         modified: bool = False,
                         scm: SCMCoefficients = SCMCoefficients()) -> np.ndarray:
    """eps_ca(t) in micro-strain.

    eps_ca(inf) = 2.5 (f_ck - 10) 1e-6 ;  beta_as = 1 - exp(-0.2 sqrt(t)).
    """
    t = np.asarray(t, dtype=float)
    eps_inf = 2.5 * np.maximum(np.asarray(props.fck, dtype=float) - 10.0, 0.0)  # [ue]
    beta_as = 1.0 - np.exp(-0.2 * np.sqrt(np.maximum(t, 0.0)))
    return eta_factors(props, modified, scm)["ca"] * beta_as * eps_inf


def shrinkage_components(t: ArrayLike, props: ConcreteProperties, env: EnvConditions,
                         modified: bool = False,
                         scm: SCMCoefficients = SCMCoefficients()) -> Dict[str, np.ndarray]:
    """Return eps_cd, eps_ca and eps_cs = eps_cd + eps_ca [micro-strain]."""
    cd = drying_shrinkage(t, props, env, modified, scm)
    ca = autogenous_shrinkage(t, props, modified, scm)
    return {"eps_cd": cd, "eps_ca": ca, "eps_cs": cd + ca}


# --------------------------------------------------------------------------
# Convenience API
# --------------------------------------------------------------------------
def default_time_grid(t_min: float = 1.0, t_max: float = T_MAX_DAYS,
                      n_log: int = 300, n_lin: int = 120) -> np.ndarray:
    """Union of a logarithmic and a linear day grid (1 d ... 50 y)."""
    grid = np.concatenate([np.logspace(np.log10(t_min), np.log10(t_max), n_log),
                           np.linspace(t_min, t_max, n_lin)])
    return np.unique(np.round(grid, 6))


def simulate(props: ConcreteProperties, env: EnvConditions, modified: bool,
             t: Optional[np.ndarray] = None,
             scm: SCMCoefficients = SCMCoefficients()) -> Dict[str, np.ndarray]:
    """Creep and shrinkage histories on the grid ``t`` (days since casting)."""
    t = default_time_grid() if t is None else np.asarray(t, dtype=float)
    out = {"t": t, "phi": creep_coefficient(t, props, env, modified, scm)}
    out.update(shrinkage_components(t, props, env, modified, scm))
    return out


def props_from_mix(mix, cement_class: str = "R") -> ConcreteProperties:
    """Build :class:`ConcreteProperties` from a ``mix_optimizer.MixDesign``."""
    return ConcreteProperties(fcm=mix.fcm28, fa_frac=mix.fa_frac,
                              sl_frac=mix.sl_frac, cement_class=cement_class)


if __name__ == "__main__":
    # Sanity check: C30/37-type concrete, RH 60 %, h0 = 200 mm, t0 = 28 d
    p = ConcreteProperties(fcm=38.0)
    e = EnvConditions()
    tt = np.array([28.0, 100.0, 1000.0, 18250.0])
    print("t [d]          :", tt)
    print("phi (standard) :", np.round(creep_coefficient(tt, p, e), 3))
    print("eps_cs [ue]    :", np.round(shrinkage_components(tt, p, e)["eps_cs"], 1))
