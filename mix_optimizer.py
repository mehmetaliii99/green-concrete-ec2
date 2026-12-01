"""Multi-objective optimisation of low-carbon concrete mixes (NSGA-II).

Objectives (both minimised)
    1. Embodied carbon  [kg CO2e / m3]
    2. Material cost    [USD / m3]

Constraints
    * Absolute volume equation  sum(m_i / rho_i) + V_air = 1.000 m3
      (satisfied *by construction*: the aggregate volume is the closing term,
      and the residual is re-checked for every reported mix).
    * 28-day characteristic strength  f_ck >= target  (default 35 MPa),
      f_ck = f_cm - 8 MPa (EN 1992-1-1, Table 3.1).
    * 0.32 <= w/b <= 0.52  (decision-variable bounds).
    * EN 206 k-value concept (see below).

Strength model (Bolomey form with k-value efficiency)
    f_cm,28 = K_B * ( (C + k_FA*min(FA, 0.33*C) + k_SL*SL) / W - 0.5 )

k-value concept and its link to the Bolomey equation
    EN 206 (clause 5.2.5.2, "concept of k-value") replaces the cement
    content C by an equivalent binder  C_eq = C + k * A  in the water/cement
    ratio, i.e. (w/c)_eq = W / (C + k*A). The Bolomey equation is fed with
    this *equivalent* ratio, so the strength contribution of each SCM is
    k times that of cement. Values used (user-specified, see caveats):
      * fly ash (EN 450-1), clause 5.2.5.2.2: k_FA = 0.40 for CEM I 42.5;
        FA counted only up to FA/C <= 0.33 by mass, the excess is ignored.
      * GGBFS: k_SL = 0.80. NOTE: I could not verify that EN 206 itself
        prescribes a k-value for GGBFS; k-values for GGBFS are normally
        set by national provisions (typically 0.6 for CEM I 42.5). Confirm
        0.80 against the standard / national annex that applies to your
        study before citing a clause number for it.
    The Bolomey constant K_B and the 8 MPa f_ck -> f_cm margin are
    assumptions that should be fitted to your own cube/cylinder data.

Emission factors
    Values specified by the user as ICE-Database (v3.0) / EN 15804 EPD
    averages. They have not been re-checked against the ICE spreadsheet
    here (published ICE values for CEM I are close to, but not always
    identical to, 0.86); verify every factor before publication.

NSGA-II is implemented in pure NumPy (fast non-dominated sorting with
Deb's constraint-domination, crowding distance, SBX crossover and
polynomial mutation), so the module has no dependency beyond NumPy.
All emission factors, unit costs and model coefficients are *assumptions*
collected in ``OptimizerConfig`` / module constants; replace them with
project- or EPD-specific values before drawing conclusions.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Tuple

import numpy as np

# --------------------------------------------------------------------------
# Material data
# --------------------------------------------------------------------------
#: Particle densities [kg/m3]
RHO: Dict[str, float] = {
    "C": 3150.0, "FA": 2200.0, "SL": 2900.0, "W": 1000.0,
    "S": 2650.0, "G": 2700.0, "SP": 1100.0,
}
#: Embodied-carbon factors [kg CO2e / kg]
EF: Dict[str, float] = {
    "C": 0.86, "FA": 0.02, "SL": 0.07, "W": 0.0,
    "S": 0.005, "G": 0.005, "SP": 1.88,
}
#: Unit prices [USD / kg] (illustrative market values, edit for your region)
UNIT_COST: Dict[str, float] = {
    "C": 0.11, "FA": 0.04, "SL": 0.07, "W": 0.002,
    "S": 0.012, "G": 0.014, "SP": 1.80,
}

#: Scenario definitions: (FA fraction of binder, GGBFS fraction of binder)
SCENARIOS: Dict[str, Tuple[float, float]] = {
    "M0_Control": (0.00, 0.00),
    "M1_LowCO2_FA": (0.35, 0.00),
    "M2_LowCO2_GGBFS": (0.00, 0.50),
    "M3_Hybrid_Green": (0.20, 0.35),
}


@dataclass
class OptimizerConfig:
    """Parameters of the optimisation problem and of the NSGA-II search."""

    fck_target: float = 35.0          # MPa, characteristic cylinder strength
    fck_margin: float = 8.0           # MPa, f_cm = f_ck + 8
    bolomey_k: float = 27.0           # MPa, Bolomey constant (CEM I 42.5R)
    k_fa: float = 0.40                # EN 206 5.2.5.2.2 k-value, fly ash
    k_sl: float = 0.80                # k-value, GGBFS (user-specified; verify)
    fa_cap_ratio: float = 0.33        # max counted FA / C (EN 206)
    air_volume: float = 0.020         # m3/m3 entrapped air
    wb_bounds: Tuple[float, float] = (0.32, 0.52)
    binder_bounds: Tuple[float, float] = (280.0, 600.0)     # kg/m3
    sp_bounds: Tuple[float, float] = (0.2, 2.0)             # % of binder
    sand_bounds: Tuple[float, float] = (0.36, 0.46)         # sand / aggregate vol.
    water_bounds: Tuple[float, float] = (160.0, 200.0)      # kg/m3 (workability)
    agg_vol_bounds: Tuple[float, float] = (0.60, 0.71)      # m3/m3
    fa_free_max: float = 0.40         # free-search bound for FA fraction
    sl_free_max: float = 0.65         # free-search bound for GGBFS fraction
    scm_total_max: float = 0.65       # max FA + SL fraction of binder
    pop_size: int = 100
    n_gen: int = 150
    seed: int = 42

    @property
    def fcm_target(self) -> float:
        return self.fck_target + self.fck_margin


@dataclass
class MixDesign:
    """A fully specified mix [kg/m3] with its performance indicators."""

    name: str
    C: float
    FA: float
    SL: float
    W: float
    S: float
    G: float
    SP: float
    fcm28: float
    fck28: float
    co2: float
    cost: float
    air: float = 0.020
    extras: Dict[str, float] = field(default_factory=dict)

    @property
    def binder(self) -> float:
        return self.C + self.FA + self.SL

    @property
    def wb(self) -> float:
        return self.W / self.binder

    @property
    def fa_frac(self) -> float:
        return self.FA / self.binder

    @property
    def sl_frac(self) -> float:
        return self.SL / self.binder

    @property
    def volume_residual(self) -> float:
        """|sum(m_i/rho_i) + V_air - 1| [m3]; must be ~0."""
        v = sum(getattr(self, k) / RHO[k] for k in RHO) + self.air
        return abs(v - 1.0)

    def as_row(self) -> Dict[str, float]:
        d = asdict(self)
        d.pop("extras")
        d.update(binder=self.binder, wb=self.wb, fa_frac=self.fa_frac,
                 sl_frac=self.sl_frac, volume_residual=self.volume_residual)
        return d


# --------------------------------------------------------------------------
# Mix mechanics (vectorised)
# --------------------------------------------------------------------------
VAR_NAMES = ["binder", "wb", "fa_frac", "sl_frac", "sp_pct", "sand_frac"]


def compressive_strength(C, FA, SL, W, cfg: OptimizerConfig):
    """28-day mean cylinder strength f_cm [MPa] (Bolomey + k-value)."""
    fa_eff = np.minimum(FA, cfg.fa_cap_ratio * C)
    b_eff = C + cfg.k_fa * fa_eff + cfg.k_sl * SL
    return cfg.bolomey_k * (b_eff / W - 0.5)


def decode(X: np.ndarray, cfg: OptimizerConfig) -> Dict[str, np.ndarray]:
    """Map decision vectors (N x 6) to component masses [kg/m3]."""
    X = np.atleast_2d(X)
    B, wb, fa, sl, sp, sf = (X[:, i] for i in range(6))
    C = B * (1.0 - fa - sl)
    FA = B * fa
    SL = B * sl
    W = B * wb
    SP = B * sp / 100.0
    v_paste = C / RHO["C"] + FA / RHO["FA"] + SL / RHO["SL"] + W / RHO["W"] + SP / RHO["SP"]
    v_agg = 1.0 - cfg.air_volume - v_paste          # closes the volume equation
    S = sf * v_agg * RHO["S"]
    G = (1.0 - sf) * v_agg * RHO["G"]
    return dict(C=C, FA=FA, SL=SL, W=W, S=S, G=G, SP=SP, v_agg=v_agg)


def objectives(m: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Embodied CO2 [kg/m3] and cost [USD/m3] of decoded mixes."""
    co2 = sum(m[k] * EF[k] for k in EF)
    cost = sum(m[k] * UNIT_COST[k] for k in UNIT_COST)
    return co2, cost


def make_evaluator(cfg: OptimizerConfig) -> Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Return f(X) -> (F[N,2], CV[N]); CV = aggregated normalised violation."""

    def evaluate(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        m = decode(X, cfg)
        co2, cost = objectives(m)
        fcm = compressive_strength(m["C"], m["FA"], m["SL"], m["W"], cfg)
        cv = np.maximum(0.0, (cfg.fcm_target - fcm) / cfg.fcm_target)
        cv += np.maximum(0.0, cfg.water_bounds[0] - m["W"]) / cfg.water_bounds[0]
        cv += np.maximum(0.0, m["W"] - cfg.water_bounds[1]) / cfg.water_bounds[1]
        cv += np.maximum(0.0, cfg.agg_vol_bounds[0] - m["v_agg"])
        cv += np.maximum(0.0, m["v_agg"] - cfg.agg_vol_bounds[1])
        cv += np.maximum(0.0, X[:, 2] + X[:, 3] - cfg.scm_total_max)
        return np.column_stack([co2, cost]), cv

    return evaluate


# --------------------------------------------------------------------------
# NSGA-II
# --------------------------------------------------------------------------
def _dominance_matrix(F: np.ndarray, CV: np.ndarray) -> np.ndarray:
    """dom[i, j] is True if i constraint-dominates j (Deb, 2002)."""
    le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
    pareto = le & lt
    feas = CV <= 0.0
    dom = pareto & (feas[:, None] & feas[None, :])
    dom |= feas[:, None] & ~feas[None, :]
    dom |= (~feas[:, None] & ~feas[None, :]) & (CV[:, None] < CV[None, :])
    return dom


def _fast_nd_sort(dom: np.ndarray) -> List[np.ndarray]:
    """Return the list of non-dominated fronts (index arrays)."""
    remaining = dom.sum(axis=0).astype(int)
    current = np.where(remaining == 0)[0]
    fronts: List[np.ndarray] = []
    while current.size:
        fronts.append(current)
        remaining = remaining - dom[current].sum(axis=0)
        remaining[current] = -(10 ** 6)
        current = np.where(remaining == 0)[0]
    return fronts


def _crowding(F: np.ndarray, front: np.ndarray) -> np.ndarray:
    """Crowding distance of the members of one front."""
    n = len(front)
    d = np.zeros(n)
    if n <= 2:
        d[:] = np.inf
        return d
    for m in range(F.shape[1]):
        fm = F[front, m]
        o = np.argsort(fm)
        rng_ = fm[o[-1]] - fm[o[0]]
        d[o[0]] = d[o[-1]] = np.inf
        if rng_ > 0:
            d[o[1:-1]] += (fm[o[2:]] - fm[o[:-2]]) / rng_
    return d


def _rank_and_crowd(F: np.ndarray, CV: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    fronts = _fast_nd_sort(_dominance_matrix(F, CV))
    rank = np.zeros(len(F), dtype=int)
    crowd = np.zeros(len(F))
    for r, fr in enumerate(fronts):
        rank[fr] = r
        crowd[fr] = _crowding(F, fr)
    return rank, crowd


def _tournament(rank: np.ndarray, crowd: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.integers(0, len(rank), n)
    b = rng.integers(0, len(rank), n)
    better = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b]))
    return np.where(better, a, b)


def _sbx(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator,
         eta: float = 15.0, pc: float = 0.9) -> Tuple[np.ndarray, np.ndarray]:
    """Simulated binary crossover."""
    u = rng.random(p1.shape)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)),
                    (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    use = (rng.random((p1.shape[0], 1)) < pc) & (rng.random(p1.shape) < 0.5)
    return np.where(use, c1, p1), np.where(use, c2, p2)


def _poly_mutation(x: np.ndarray, lb: np.ndarray, ub: np.ndarray,
                   rng: np.random.Generator, eta: float = 20.0) -> np.ndarray:
    """Polynomial mutation with probability 1/n per variable."""
    u = rng.random(x.shape)
    delta = np.where(u < 0.5, (2 * u) ** (1 / (eta + 1)) - 1,
                     1 - (2 * (1 - u)) ** (1 / (eta + 1)))
    mask = rng.random(x.shape) < (1.0 / x.shape[1])
    return np.clip(x + mask * delta * (ub - lb), lb, ub)


def nsga2(evaluate: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
          lb: np.ndarray, ub: np.ndarray, pop_size: int, n_gen: int,
          rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run NSGA-II; return the final population (X, F, CV)."""
    X = lb + rng.random((pop_size, len(lb))) * (ub - lb)
    F, CV = evaluate(X)
    for _ in range(n_gen):
        rank, crowd = _rank_and_crowd(F, CV)
        i1 = _tournament(rank, crowd, pop_size, rng)
        i2 = _tournament(rank, crowd, pop_size, rng)
        c1, c2 = _sbx(X[i1], X[i2], rng)
        off = _poly_mutation(np.vstack([c1, c2])[:pop_size], lb, ub, rng)
        Fo, CVo = evaluate(off)
        Xa, Fa, CVa = np.vstack([X, off]), np.vstack([F, Fo]), np.concatenate([CV, CVo])
        selected: List[int] = []
        for fr in _fast_nd_sort(_dominance_matrix(Fa, CVa)):
            if len(selected) + len(fr) <= pop_size:
                selected.extend(fr.tolist())
            else:
                order = np.argsort(-_crowding(Fa, fr))
                selected.extend(fr[order[: pop_size - len(selected)]].tolist())
                break
        idx = np.array(selected)
        X, F, CV = Xa[idx], Fa[idx], CVa[idx]
    return X, F, CV


# --------------------------------------------------------------------------
# High-level API
# --------------------------------------------------------------------------
def _bounds(cfg: OptimizerConfig, fa_fixed, sl_fixed) -> Tuple[np.ndarray, np.ndarray]:
    """Variable bounds; fixed SCM fractions get lb == ub."""
    lb = np.array([cfg.binder_bounds[0], cfg.wb_bounds[0], 0.0, 0.0,
                   cfg.sp_bounds[0], cfg.sand_bounds[0]])
    ub = np.array([cfg.binder_bounds[1], cfg.wb_bounds[1], cfg.fa_free_max,
                   cfg.sl_free_max, cfg.sp_bounds[1], cfg.sand_bounds[1]])
    if fa_fixed is not None:
        lb[2] = ub[2] = fa_fixed
    if sl_fixed is not None:
        lb[3] = ub[3] = sl_fixed
    return lb, ub


def build_mix(name: str, x: np.ndarray, cfg: OptimizerConfig) -> MixDesign:
    """Create a :class:`MixDesign` from one decision vector."""
    m = decode(x, cfg)
    co2, cost = objectives(m)
    fcm = float(compressive_strength(m["C"], m["FA"], m["SL"], m["W"], cfg)[0])
    return MixDesign(
        name=name, C=float(m["C"][0]), FA=float(m["FA"][0]), SL=float(m["SL"][0]),
        W=float(m["W"][0]), S=float(m["S"][0]), G=float(m["G"][0]), SP=float(m["SP"][0]),
        fcm28=fcm, fck28=fcm - cfg.fck_margin, co2=float(co2[0]), cost=float(cost[0]),
        air=cfg.air_volume)


def knee_index(F: np.ndarray) -> int:
    """Index of the point closest to the utopia point (normalised objectives)."""
    f = (F - F.min(axis=0)) / np.maximum(np.ptp(F, axis=0), 1e-12)
    return int(np.argmin(np.linalg.norm(f, axis=1)))


def optimize(cfg: OptimizerConfig, fa_fixed=None, sl_fixed=None, seed_offset: int = 0
             ) -> Tuple[np.ndarray, np.ndarray]:
    """Run NSGA-II and return the feasible non-dominated set (X, F)."""
    rng = np.random.default_rng(cfg.seed + seed_offset)
    lb, ub = _bounds(cfg, fa_fixed, sl_fixed)
    X, F, CV = nsga2(make_evaluator(cfg), lb, ub, cfg.pop_size, cfg.n_gen, rng)
    feas = CV <= 0
    if not feas.any():
        raise RuntimeError("NSGA-II found no feasible mix; relax the constraints.")
    X, F = X[feas], F[feas]
    nd = _fast_nd_sort(_dominance_matrix(F, np.zeros(len(F))))[0]
    X, F = X[nd], F[nd]
    _, uniq = np.unique(np.round(F, 4), axis=0, return_index=True)
    return X[uniq], F[uniq]


def run_all(cfg: OptimizerConfig | None = None) -> Dict[str, object]:
    """Optimise the four scenarios and the unconstrained (free-SCM) front.

    Returns a dict with keys ``mixes`` (name -> MixDesign), ``fronts``
    (name -> F array of the scenario Pareto fronts) and ``global_front``
    (F array of the free-SCM Pareto front, Fig. 1 background).
    """
    cfg = cfg or OptimizerConfig()
    mixes: Dict[str, MixDesign] = {}
    fronts: Dict[str, np.ndarray] = {}
    for i, (name, (fa, sl)) in enumerate(SCENARIOS.items()):
        X, F = optimize(cfg, fa, sl, seed_offset=i)
        k = knee_index(F)
        mixes[name] = build_mix(name, X[k:k + 1], cfg)
        fronts[name] = F
    _, Fg = optimize(cfg, None, None, seed_offset=99)
    return {"mixes": mixes, "fronts": fronts, "global_front": Fg, "config": cfg}


def mixes_to_table(mixes: Dict[str, MixDesign]):
    """Pandas DataFrame with one row per mix."""
    import pandas as pd
    return pd.DataFrame([m.as_row() for m in mixes.values()]).set_index("name")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the mix optimisation only.")
    parser.add_argument("--fck", type=float, default=35.0)
    parser.add_argument("--pop", type=int, default=100)
    parser.add_argument("--gen", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()
    cfg = OptimizerConfig(fck_target=a.fck, pop_size=a.pop, n_gen=a.gen, seed=a.seed)
    res = run_all(cfg)
    import pandas as pd
    pd.set_option("display.width", 200)
    print(mixes_to_table(res["mixes"]).round(3).T)


if __name__ == "__main__":
    main()
