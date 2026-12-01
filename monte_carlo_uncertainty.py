"""Monte Carlo uncertainty propagation for creep and shrinkage predictions.

Random inputs (defaults follow the study specification)
    RH   ~ N(60 %, 8 %)            truncated to [20, 99] %
    f_cm ~ N(f_cm,target, 3.5 MPa) truncated to >= 20 MPa
    h0   ~ U(0.9, 1.1) * h0_nominal   (+/- 10 %)

For every sample the full EC2 creep/shrinkage history over 1...18 250 d is
evaluated in one vectorised call and summarised by the mean, standard
deviation and the 5th / 95th percentiles (90 % central band; with the
5-95 % pair this is the "90 % confidence band" of the sample distribution).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np

from eurocode2_viscoelastic import (
    ConcreteProperties, EnvConditions, SCMCoefficients, creep_coefficient,
    default_time_grid, shrinkage_components,
)

QUANTITIES = ("phi", "eps_cd", "eps_ca", "eps_cs")


@dataclass(frozen=True)
class MCConfig:
    """Monte Carlo settings."""

    n: int = 1000
    seed: int = 2024
    rh_mean: float = 60.0
    rh_sd: float = 8.0
    fcm_sd: float = 3.5
    h0_nominal: float = 200.0
    h0_rel: float = 0.10
    t0: float = 28.0
    ts: float = 7.0


def sample_inputs(fcm_target: float, cfg: MCConfig) -> Dict[str, np.ndarray]:
    """Draw N samples of (RH, f_cm, h0) as column vectors (N, 1)."""
    rng = np.random.default_rng(cfg.seed)
    rh = np.clip(rng.normal(cfg.rh_mean, cfg.rh_sd, cfg.n), 20.0, 99.0)
    fcm = np.maximum(rng.normal(fcm_target, cfg.fcm_sd, cfg.n), 20.0)
    h0 = cfg.h0_nominal * rng.uniform(1.0 - cfg.h0_rel, 1.0 + cfg.h0_rel, cfg.n)
    return {"rh": rh[:, None], "fcm": fcm[:, None], "h0": h0[:, None]}


def run_monte_carlo(fcm_target: float, fa_frac: float, sl_frac: float,
                    cfg: MCConfig = MCConfig(), modified: bool = True,
                    cement_class: str = "R", t: Optional[np.ndarray] = None,
                    scm: SCMCoefficients = SCMCoefficients()) -> Dict[str, object]:
    """Propagate the input scatter through the EC2 model.

    Returns a dict with ``t`` (days), ``samples`` (quantity -> array N x T)
    and ``stats`` (quantity -> dict of mean/std/p05/p95/p025/p975 arrays over time).
    """
    t = default_time_grid() if t is None else np.asarray(t, dtype=float)
    s = sample_inputs(fcm_target, cfg)
    props = ConcreteProperties(fcm=s["fcm"], fa_frac=fa_frac, sl_frac=sl_frac,
                               cement_class=cement_class)
    env = EnvConditions(rh=s["rh"], h0=s["h0"], t0=cfg.t0, ts=cfg.ts)
    tt = t[None, :]
    samples = {"phi": creep_coefficient(tt, props, env, modified, scm)}
    samples.update(shrinkage_components(tt, props, env, modified, scm))
    stats = {}
    for q in QUANTITIES:
        a = samples[q]
        stats[q] = {
            "mean": a.mean(axis=0),
            "std": a.std(axis=0, ddof=1),
            "p05": np.percentile(a, 5, axis=0),
            "p95": np.percentile(a, 95, axis=0),
            "p025": np.percentile(a, 2.5, axis=0),
            "p975": np.percentile(a, 97.5, axis=0),
        }
    return {"t": t, "samples": samples, "stats": stats, "n": cfg.n, "modified": modified}


def summary_at(result: Dict[str, object], days: Iterable[float] = (365.0, 3650.0, 18250.0)):
    """Tabulate mean, SD, P5, P95 and CoV at selected ages (pandas DataFrame)."""
    import pandas as pd
    t = result["t"]
    rows = []
    for d in days:
        i = int(np.argmin(np.abs(t - d)))
        for q in QUANTITIES:
            st = result["stats"][q]
            mean = float(st["mean"][i])
            rows.append({
                "t_days": float(t[i]), "quantity": q, "mean": mean,
                "std": float(st["std"][i]), "p05": float(st["p05"][i]),
                "p95": float(st["p95"][i]),
                "cov_pct": 100.0 * float(st["std"][i]) / mean if mean > 0 else np.nan,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    res = run_monte_carlo(fcm_target=43.0, fa_frac=0.20, sl_frac=0.35)
    print(summary_at(res).round(3).to_string(index=False))
