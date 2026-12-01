"""Statistical validation, publication-quality figures and table export.

Running this file executes the *whole* study:

    python validation_and_plots.py                    # full run, results in ./results
    python validation_and_plots.py --calibrate        # fit SCM coefficients first
    python validation_and_plots.py --quick            # fast smoke test

Pipeline
    1. mix_optimizer.run_all            -> M0-M3 mixes + Pareto fronts
    2. eurocode2_viscoelastic.simulate  -> standard & modified EC2 histories
    3. monte_carlo_uncertainty          -> N = 1000 uncertainty bands
    4. validation vs. measurements      -> R2, RMSE, MAPE (needs real data)
    5. Fig1-Fig5 (300 DPI PNG), results_summary.csv, latex_tables.tex

Experimental data (``real_exp_data.csv``)
    The study NEVER fabricates or simulates "experimental" data. Validation
    and calibration read measured records that YOU enter into
    ``real_exp_data.csv`` (one row per measured point, columns below).
    While the file holds no rows, steps 1-3 and Fig1-Fig4 still run, and
    the validation table / Fig5 are skipped with an explicit message.

    Columns (all required):
        mix       label of the specimen mix in the source paper
        quantity  creep (creep coefficient phi, -) or shrinkage (total, ue)
        dt_days   days under load (creep) / since start of drying (shrinkage)
        observed  measured value
        fcm       mean 28-d cylinder strength of that mix [MPa]
        fa_frac   fly ash / binder (mass fraction, 0-1)
        sl_frac   GGBFS / binder (mass fraction, 0-1)
        rh, h0    relative humidity [%] and notional size 2Ac/u [mm]
        t0, ts    age at loading / start of drying [days]
        source    citation or DOI of the record (mandatory)
    Lines beginning with ``#`` are ignored. Records whose ``source`` mentions
    "synthetic" are rejected.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.optimize import least_squares

from eurocode2_viscoelastic import (
    ConcreteProperties, EnvConditions, SCMCoefficients, default_time_grid,
    props_from_mix, simulate,
)
from mix_optimizer import MixDesign, OptimizerConfig, run_all
from monte_carlo_uncertainty import MCConfig, run_monte_carlo, summary_at

COLORS = {"M0_Control": "#4d4d4d", "M1_LowCO2_FA": "#1f77b4",
          "M2_LowCO2_GGBFS": "#d62728", "M3_Hybrid_Green": "#2ca02c"}
MARKERS = {"M0_Control": "o", "M1_LowCO2_FA": "s",
           "M2_LowCO2_GGBFS": "^", "M3_Hybrid_Green": "D"}
LABELS = {"M0_Control": "M0 Control", "M1_LowCO2_FA": "M1 FA-35",
          "M2_LowCO2_GGBFS": "M2 GGBFS-50", "M3_Hybrid_Green": "M3 Hybrid (FA20+GGBFS35)"}
REQUIRED_COLS = ["mix", "quantity", "dt_days", "observed", "fcm", "fa_frac", "sl_frac",
                 "rh", "h0", "t0", "ts", "source"]
DEFAULT_DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_exp_data.csv")
DEFAULT_ENV = EnvConditions(rh=60.0, h0=200.0, t0=28.0, ts=7.0)


# --------------------------------------------------------------------------
# Style
# --------------------------------------------------------------------------
def set_style() -> None:
    """Journal-style Matplotlib defaults (Times New Roman -> serif fallbacks)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
        "legend.fontsize": 8, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.grid": True, "grid.alpha": 0.35, "grid.linestyle": "--",
        "grid.linewidth": 0.5, "legend.frameon": True, "legend.framealpha": 0.9,
        "legend.edgecolor": "0.7", "savefig.dpi": 300, "figure.dpi": 100,
        "axes.linewidth": 0.8, "lines.linewidth": 1.6,
    })


def _save(fig: plt.Figure, out_dir: str, name: str) -> str:
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Benchmark data and metrics
# --------------------------------------------------------------------------
def load_benchmark(path: str = DEFAULT_DATA_PATH) -> Optional[pd.DataFrame]:
    """Read measured records; return None when the file is missing or empty.

    Raises ValueError on a malformed file, a missing ``source`` or any record
    flagged as synthetic.
    """
    if not os.path.exists(path):
        print(f"      {path} not found -> validation skipped.")
        return None
    df = pd.read_csv(path, comment="#", skip_blank_lines=True)
    if df.empty:
        print(f"      {os.path.basename(path)} contains no records -> validation skipped.")
        return None
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} lacks columns: {missing}")
    src = df["source"].astype(str).str.strip()
    if (src == "").any() or df["source"].isna().any():
        raise ValueError("every record needs a non-empty 'source' (citation / DOI)")
    if src.str.lower().str.contains("synthetic").any():
        raise ValueError("synthetic records are not accepted as experimental data")
    if not df["quantity"].isin(["creep", "shrinkage"]).all():
        raise ValueError("quantity must be 'creep' or 'shrinkage'")
    return df


def _model_value(r: pd.Series, modified: bool, scm: SCMCoefficients) -> float:
    """EC2 prediction for one measured record (its own composition and environment)."""
    props = ConcreteProperties(fcm=float(r["fcm"]), fa_frac=float(r["fa_frac"]),
                               sl_frac=float(r["sl_frac"]), cement_class="R")
    env = EnvConditions(float(r["rh"]), float(r["h0"]), float(r["t0"]), float(r["ts"]))
    if r["quantity"] == "creep":
        t = np.array([env.t0 + float(r["dt_days"])])
        return float(simulate(props, env, modified, t, scm)["phi"][0])
    t = np.array([env.ts + float(r["dt_days"])])
    return float(simulate(props, env, modified, t, scm)["eps_cs"][0])


def predict_benchmark(bench: pd.DataFrame, scm: SCMCoefficients = SCMCoefficients()) -> pd.DataFrame:
    """Append standard / modified EC2 predictions to the measured records."""
    out = bench.copy()
    out["pred_standard"] = [_model_value(r, False, scm) for _, r in out.iterrows()]
    out["pred_modified"] = [_model_value(r, True, scm) for _, r in out.iterrows()]
    return out


# --------------------------------------------------------------------------
# Calibration of the SCM coefficients on measured data
# --------------------------------------------------------------------------
SCM_FIELDS = [f.name for f in dataclasses.fields(SCMCoefficients)]
SCM_LOWER = np.array([0.0, 0.0, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5])
SCM_UPPER = np.array([3.0, 3.0, 0.5, 0.5, 1.5, 1.5, 0.5, 0.5])


def _scm_from_theta(theta: np.ndarray) -> SCMCoefficients:
    return SCMCoefficients(**dict(zip(SCM_FIELDS, map(float, theta))))


def calibrate_scm(bench: pd.DataFrame, ridge: float = 0.05) -> SCMCoefficients:
    """Fit the SCM coefficients by bounded least squares on log(pred/obs).

    A weak ridge penalty towards the default values stabilises coefficients
    that the data cannot identify (e.g. no GGBFS records -> slopes of GGBFS
    stay near their defaults). Report which coefficients are identifiable.
    """
    theta0 = np.array([getattr(SCMCoefficients(), n) for n in SCM_FIELDS])
    obs = bench["observed"].to_numpy(float)
    w = np.where(bench["quantity"] == "creep", 1.0, 1.0)

    def resid(theta: np.ndarray) -> np.ndarray:
        scm = _scm_from_theta(theta)
        pred = np.array([_model_value(r, True, scm) for _, r in bench.iterrows()])
        return np.concatenate([w * np.log(np.maximum(pred, 1e-9) / obs),
                               ridge * (theta - theta0)])

    sol = least_squares(resid, theta0, bounds=(SCM_LOWER, SCM_UPPER), diff_step=1e-3)
    return _scm_from_theta(sol.x)


def cross_validate(bench: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Leave-one-source-out cross-validation of the calibration.

    Returns out-of-sample metrics for the modified model, or None when the
    data hold fewer than three independent sources.
    """
    groups = bench["source"].astype(str).unique()
    if len(groups) < 3:
        print("      CV skipped: fewer than 3 independent sources in the data.")
        return None
    held = []
    for g in groups:
        train, test = bench[bench["source"].astype(str) != g], bench[bench["source"].astype(str) == g]
        scm = calibrate_scm(train)
        t = test.copy()
        t["pred_modified"] = [_model_value(r, True, scm) for _, r in t.iterrows()]
        held.append(t)
    h = pd.concat(held)
    rows = [{"quantity": q, "model": "Modified EC2 (leave-one-source-out)",
             **regression_metrics(h[h["quantity"] == q]["observed"], h[h["quantity"] == q]["pred_modified"])}
            for q in ("creep", "shrinkage") if (h["quantity"] == q).any()]
    return pd.DataFrame(rows)


def regression_metrics(obs: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """R2 (1 - SSE/SST), RMSE and MAPE [%]."""
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    sse = float(np.sum((obs - pred) ** 2))
    sst = float(np.sum((obs - obs.mean()) ** 2))
    return {"n": int(obs.size), "R2": 1.0 - sse / sst if sst > 0 else np.nan,
            "RMSE": float(np.sqrt(np.mean((obs - pred) ** 2))),
            "MAPE": float(100.0 * np.mean(np.abs((obs - pred) / obs)))}


def validation_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Metrics for each quantity and EC2 variant."""
    rows = []
    for q in ("creep", "shrinkage"):
        sub = pred[pred["quantity"] == q]
        if sub.empty:
            continue
        for model, col in (("Standard EC2", "pred_standard"), ("Modified EC2", "pred_modified")):
            rows.append({"quantity": q, "model": model,
                         **regression_metrics(sub["observed"], sub[col])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig1_pareto(res: Dict[str, object], out_dir: str) -> str:
    """Fig. 1 - Pareto fronts (CO2 vs cost) and the selected mixes."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    Fg = res["global_front"]
    o = np.argsort(Fg[:, 0])
    ax.plot(Fg[o, 0], Fg[o, 1], "-", color="0.55", lw=1.2, label="Global front (free SCM content)")
    ax.scatter(Fg[:, 0], Fg[:, 1], s=8, color="0.55", zorder=2)
    for name, F in res["fronts"].items():
        o = np.argsort(F[:, 0])
        ax.plot(F[o, 0], F[o, 1], "-", color=COLORS[name], lw=1.0, alpha=0.6, zorder=3)
    for name, m in res["mixes"].items():
        ax.scatter(m.co2, m.cost, s=90, marker=MARKERS[name], color=COLORS[name],
                   edgecolor="k", linewidth=0.8, zorder=5, label=LABELS[name])
    ax.set_xlabel(r"Embodied carbon (kg CO$_2$e/m$^3$)")
    ax.set_ylabel(r"Material cost (USD/m$^3$)")
    ax.legend(loc="best")
    return _save(fig, out_dir, "Fig1_Pareto_CO2_Cost.png")


def fig2_creep(sims: Dict[str, Dict[str, Dict[str, np.ndarray]]], out_dir: str,
               t0: float) -> str:
    """Fig. 2 - 50-year creep coefficient, standard vs modified EC2."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, s in sims.items():
        for tag, ls in (("standard", "--"), ("modified", "-")):
            d = s[tag]
            k = d["t"] > t0
            ax.plot(d["t"][k], d["phi"][k], ls=ls, color=COLORS[name])
    ax.set_xscale("log")
    ax.set_xlim(t0, 18250)
    ax.set_xlabel(r"Concrete age $t$ (days)")
    ax.set_ylabel(r"Creep coefficient $\varphi(t,t_0)$ (-)")
    handles = [Line2D([0], [0], color=COLORS[n], lw=2, label=LABELS[n]) for n in sims]
    handles += [Line2D([0], [0], color="k", ls="-", label="Modified EC2 (SCM-corrected)"),
                Line2D([0], [0], color="k", ls="--", label="Standard EC2")]
    ax.legend(handles=handles, loc="upper left")
    ax.text(0.98, 0.04, rf"$t_0$ = {t0:.0f} d, RH = 60 %, $h_0$ = 200 mm",
            transform=ax.transAxes, ha="right", fontsize=8)
    return _save(fig, out_dir, "Fig2_Creep_50Years_Comparison.png")


def fig3_shrinkage(sims: Dict[str, Dict[str, Dict[str, np.ndarray]]], out_dir: str) -> str:
    """Fig. 3 - drying, autogenous and total shrinkage (2 x 2 panels)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6), sharex=True, sharey=True)
    comp = (("eps_cd", "#1f77b4", r"$\varepsilon_{cd}$"),
            ("eps_ca", "#d62728", r"$\varepsilon_{ca}$"),
            ("eps_cs", "k", r"$\varepsilon_{cs}$"))
    for ax, (name, s) in zip(axes.ravel(), sims.items()):
        for key, col, _ in comp:
            ax.plot(s["modified"]["t"], s["modified"][key], "-", color=col)
            ax.plot(s["standard"]["t"], s["standard"][key], "--", color=col, lw=1.1)
        ax.set_xscale("log")
        ax.set_xlim(1, 18250)
        ax.set_title(LABELS[name], fontsize=9)
    for ax in axes[1, :]:
        ax.set_xlabel(r"Concrete age $t$ (days)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Shrinkage strain ($\mu\varepsilon$)")
    handles = [Line2D([0], [0], color=c, lw=2, label=l) for _, c, l in comp]
    handles += [Line2D([0], [0], color="k", ls="-", label="Modified EC2"),
                Line2D([0], [0], color="k", ls="--", label="Standard EC2")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return _save(fig, out_dir, "Fig3_Shrinkage_Components.png")


def fig4_monte_carlo(mc: Dict[str, object], nominal: Dict[str, np.ndarray],
                     out_dir: str, t0: float, mix_name: str = "M3_Hybrid_Green") -> str:
    """Fig. 4 - Monte Carlo mean and prediction intervals for one mix.

    Dark band: 90 % interval (5th-95th percentile). Light band: 95 % interval
    (2.5th-97.5th percentile). Both are percentile intervals of the N model
    outputs (prediction intervals of the propagated input scatter).
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.3))
    t = mc["t"]
    panels = (("phi", r"Creep coefficient $\varphi(t,t_0)$ (-)", t > t0),
              ("eps_cs", r"Total shrinkage $\varepsilon_{cs}$ ($\mu\varepsilon$)", t >= 1))
    col = COLORS[mix_name]
    for ax, (q, ylab, k) in zip(axes, panels):
        st = mc["stats"][q]
        ax.fill_between(t[k], st["p025"][k], st["p975"][k], color=col, alpha=0.15, lw=0)
        ax.fill_between(t[k], st["p05"][k], st["p95"][k], color=col, alpha=0.35, lw=0)
        ax.plot(t[k], st["mean"][k], color=col)
        ax.plot(t[k], nominal[q][k], "k--", lw=1.0)
        ax.set_xscale("log")
        ax.set_xlabel(r"Concrete age $t$ (days)")
        ax.set_ylabel(ylab)
        ax.set_xlim(t0 if q == "phi" else 1, 18250)
        mean, sd = st["mean"][-1], st["std"][-1]
        ax.text(0.97, 0.05, rf"50 y: {mean:.2f} $\pm$ {sd:.2f} (SD)" if q == "phi"
                else rf"50 y: {mean:.0f} $\pm$ {sd:.0f} (SD)",
                transform=ax.transAxes, ha="right", fontsize=8,
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    axes[0].set_title("(a) Creep coefficient", loc="left", fontsize=9)
    axes[1].set_title("(b) Total shrinkage", loc="left", fontsize=9)
    handles = [Patch(facecolor=col, alpha=0.15, label="95 % prediction interval (2.5th-97.5th percentile)"),
               Patch(facecolor=col, alpha=0.35, label="90 % prediction interval (5th-95th percentile)"),
               Line2D([0], [0], color=col, label=f"Monte Carlo mean (N = {mc['n']})"),
               Line2D([0], [0], color="k", ls="--", lw=1.0, label="Deterministic (nominal inputs)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    return _save(fig, out_dir, "Fig4_MonteCarlo_Confidence.png")


def fig5_validation(pred: pd.DataFrame, metrics: pd.DataFrame, out_dir: str,
                   model_label: str = "Modified EC2") -> str:
    """Fig. 5 - parity plots (measured vs. predicted) with a +/-15 % band."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.4))
    groups = list(pred["mix"].astype(str).unique())
    mk = ["o", "s", "^", "D", "v", "P", "X", "h", "<", ">"]
    cmap = plt.get_cmap("tab10")
    for ax, (q, lab, unit) in zip(axes, (("creep", r"$\varphi$", "-"),
                                          ("shrinkage", r"$\varepsilon_{cs}$", r"$\mu\varepsilon$"))):
        sub = pred[pred["quantity"] == q]
        if sub.empty:
            ax.set_visible(False)
            continue
        lim = max(sub["observed"].max(), sub["pred_standard"].max(), sub["pred_modified"].max()) * 1.1
        x = np.linspace(0, lim, 50)
        ax.fill_between(x, 0.85 * x, 1.15 * x, color="0.85", lw=0)
        ax.plot(x, x, "k-", lw=0.9)
        for gi, g in enumerate(groups):
            s_ = sub[sub["mix"].astype(str) == g]
            ax.scatter(s_["observed"], s_["pred_modified"], marker=mk[gi % len(mk)], s=26,
                       color=cmap(gi % 10), edgecolor="k", linewidth=0.5, zorder=4)
            ax.scatter(s_["observed"], s_["pred_standard"], marker=mk[gi % len(mk)], s=26,
                       facecolor="none", edgecolor=cmap(gi % 10), linewidth=0.9, zorder=3)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"Measured {lab} ({unit})")
        ax.set_ylabel(f"Predicted {lab} ({unit})")
    for ax, q in zip(axes, ("creep", "shrinkage")):
        lines = []
        for model in ("Modified EC2", "Standard EC2"):
            r = metrics[(metrics["quantity"] == q) & (metrics["model"] == model)]
            if len(r):
                r = r.iloc[0]
                lines.append(f"{model}: R$^2$ = {r['R2']:.2f}, RMSE = {r['RMSE']:.2f}, MAPE = {r['MAPE']:.1f} %")
        ax.set_title(f"({'a' if q == 'creep' else 'b'}) " + ("Creep coefficient" if q == "creep"
                     else "Total shrinkage"), loc="left", fontsize=9)
        ax.annotate("\n".join(lines), xy=(0.5, -0.30), xycoords="axes fraction",
                    ha="center", va="top", fontsize=6.5)
    handles = [Line2D([0], [0], marker=mk[i % len(mk)], color="w", markerfacecolor=cmap(i % 10),
                      markeredgecolor="k", label=g, markersize=6) for i, g in enumerate(groups)]
    handles += [Line2D([0], [0], marker="o", color="w", markerfacecolor="k", markersize=6,
                       label="Modified EC2 (filled)"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
                       markeredgecolor="k", markersize=6, label="Standard EC2 (open)"),
                Patch(facecolor="0.85", label=r"$\pm$15 % band")]
    fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), fontsize=7,
               bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return _save(fig, out_dir, "Fig5_Literature_Validation.png")


# --------------------------------------------------------------------------
# Exports
# --------------------------------------------------------------------------
def _tex(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%")


def _latex_table(caption: str, label: str, header: List[str], rows: List[List[str]]) -> str:
    """booktabs table string."""
    cols = "l" + "r" * (len(header) - 1)
    lines = [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}",
             rf"\label{{{label}}}", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def build_summary(mixes: Dict[str, MixDesign], sims, mcs,
                  metrics: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Tidy (long-format) table with every numerical result."""
    rows: List[Dict[str, object]] = []

    def add(section, mix, model, quantity, metric, value, unit):
        rows.append(dict(section=section, mix=mix, model=model, quantity=quantity,
                         metric=metric, value=value, unit=unit))

    for n, m in mixes.items():
        for k, u in (("C", "kg/m3"), ("FA", "kg/m3"), ("SL", "kg/m3"), ("W", "kg/m3"),
                     ("S", "kg/m3"), ("G", "kg/m3"), ("SP", "kg/m3"), ("binder", "kg/m3"),
                     ("wb", "-"), ("fcm28", "MPa"), ("fck28", "MPa"), ("co2", "kgCO2e/m3"),
                     ("cost", "USD/m3"), ("volume_residual", "m3")):
            add("mix", n, "", "design", k, float(getattr(m, k)), u)
        for tag, model in (("standard", "Standard EC2"), ("modified", "Modified EC2")):
            s = sims[n][tag]
            for q, u in (("phi", "-"), ("eps_cd", "ue"), ("eps_ca", "ue"), ("eps_cs", "ue")):
                add("ec2_50y", n, model, q, "value_at_50y", float(s[q][-1]), u)
                for d in (365.0, 3650.0):
                    i = int(np.argmin(np.abs(s["t"] - d)))
                    add("ec2_history", n, model, q, f"value_at_{int(round(s['t'][i]))}d",
                        float(s[q][i]), u)
        st = mcs[n]["stats"]
        for q, u in (("phi", "-"), ("eps_cd", "ue"), ("eps_ca", "ue"), ("eps_cs", "ue")):
            for stat in ("mean", "std", "p05", "p95", "p025", "p975"):
                add("monte_carlo_50y", n, "Modified EC2", q, stat, float(st[q][stat][-1]), u)
    for _, r in (metrics if metrics is not None else pd.DataFrame()).iterrows():
        for k in ("n", "R2", "RMSE", "MAPE"):
            add("validation", "all", r["model"], r["quantity"], k, float(r[k]),
                {"n": "-", "R2": "-", "RMSE": "- / ue", "MAPE": "%"}[k])
    return pd.DataFrame(rows)


def write_latex(path: str, mixes: Dict[str, MixDesign], sims, mcs,
                metrics: Optional[pd.DataFrame], cfg: OptimizerConfig) -> None:
    """Write the four ready-to-paste LaTeX tables (booktabs)."""
    t1 = _latex_table(
        rf"Optimised mix proportions (kg/m$^3$) for $f_{{ck}}\geq {cfg.fck_target:.0f}$ MPa.",
        "tab:mixes",
        ["Mix", "C", "FA", "GGBFS", "W", "Sand", "CA", "SP", "w/b", r"$f_{cm}$ (MPa)",
         r"CO$_2$ (kg/m$^3$)", r"Cost (USD/m$^3$)"],
        [[_tex(n), f"{m.C:.1f}", f"{m.FA:.1f}", f"{m.SL:.1f}", f"{m.W:.1f}", f"{m.S:.1f}",
          f"{m.G:.1f}", f"{m.SP:.2f}", f"{m.wb:.3f}", f"{m.fcm28:.1f}", f"{m.co2:.1f}",
          f"{m.cost:.2f}"] for n, m in mixes.items()])
    rows2 = []
    for n in mixes:
        s, m_ = sims[n]["standard"], sims[n]["modified"]
        rows2.append([_tex(n), f"{s['phi'][-1]:.2f}", f"{m_['phi'][-1]:.2f}",
                      f"{s['eps_cd'][-1]:.0f}", f"{m_['eps_cd'][-1]:.0f}",
                      f"{s['eps_ca'][-1]:.0f}", f"{m_['eps_ca'][-1]:.0f}",
                      f"{s['eps_cs'][-1]:.0f}", f"{m_['eps_cs'][-1]:.0f}"])
    t2 = _latex_table(
        r"Fifty-year ($t=18\,250$ d) EC2 predictions, standard (Std) vs.\ modified (Mod) model; "
        r"RH = 60 \%, $h_0$ = 200 mm, $t_0$ = 28 d, $t_s$ = 7 d. Strains in $\mu\varepsilon$.",
        "tab:ec2_50y",
        ["Mix", r"$\varphi$ Std", r"$\varphi$ Mod", r"$\varepsilon_{cd}$ Std",
         r"$\varepsilon_{cd}$ Mod", r"$\varepsilon_{ca}$ Std", r"$\varepsilon_{ca}$ Mod",
         r"$\varepsilon_{cs}$ Std", r"$\varepsilon_{cs}$ Mod"], rows2)
    rows3 = []
    for n in mixes:
        st = mcs[n]["stats"]
        f = lambda q, d: (f"{st[q]['mean'][-1]:.{d}f} $\\pm$ {st[q]['std'][-1]:.{d}f} "
                          f"[{st[q]['p05'][-1]:.{d}f}, {st[q]['p95'][-1]:.{d}f}]")
        rows3.append([_tex(n), f("phi", 2), f("eps_ca", 0), f("eps_cd", 0), f("eps_cs", 0)])
    t3 = _latex_table(
        rf"Monte Carlo results at 50 years (N = {mcs[next(iter(mixes))]['n']}): mean $\pm$ SD "
        r"[5th, 95th percentile] (modified EC2).",
        "tab:mc", ["Mix", r"$\varphi$ (-)", r"$\varepsilon_{ca}$ ($\mu\varepsilon$)",
                   r"$\varepsilon_{cd}$ ($\mu\varepsilon$)", r"$\varepsilon_{cs}$ ($\mu\varepsilon$)"],
        rows3)
    tables = [t1, t2, t3]
    if metrics is not None and len(metrics):
        rows4 = [[r["quantity"].capitalize(), _tex(r["model"]), f"{int(r['n'])}", f"{r['R2']:.3f}",
                  f"{r['RMSE']:.3f}", f"{r['MAPE']:.1f}"] for _, r in metrics.iterrows()]
        tables.append(_latex_table(
            "Agreement between model predictions and measured data.", "tab:validation",
            ["Quantity", "Model", "n", r"$R^2$", "RMSE", "MAPE (\\%)"], rows4))
    else:
        tables.append("% Validation table omitted: no measured data in real_exp_data.csv\n")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("% Requires \\usepackage{booktabs}\n" + "\n".join(tables))


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def run_pipeline(out_dir: str = "results", fck: float = 35.0, pop: int = 100, gen: int = 150,
                 mc_n: int = 1000, seed: int = 42, exp_data: str = DEFAULT_DATA_PATH,
                 calibrate: bool = False, scm_json: Optional[str] = None) -> Dict[str, object]:
    """Execute the complete study and write all outputs into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    set_style()
    cfg = OptimizerConfig(fck_target=fck, pop_size=pop, n_gen=gen, seed=seed)

    print("[1/5] Multi-objective optimisation (NSGA-II) ...")
    res = run_all(cfg)
    mixes: Dict[str, MixDesign] = res["mixes"]
    for n, m in mixes.items():
        print(f"      {n:<17s} CO2 = {m.co2:6.1f} kg/m3 | cost = {m.cost:5.2f} USD/m3 | "
              f"fcm = {m.fcm28:5.1f} MPa | w/b = {m.wb:.3f}")
        assert m.volume_residual < 1e-9, "volume equation violated"

    print("[2/5] Measured data and SCM coefficients ...")
    bench = load_benchmark(exp_data)
    scm, scm_status = SCMCoefficients(), "UNCALIBRATED illustrative defaults"
    if scm_json and os.path.exists(scm_json):
        with open(scm_json, encoding="utf-8") as fh:
            scm, scm_status = SCMCoefficients(**json.load(fh)), f"loaded from {scm_json}"
    if calibrate:
        if bench is None:
            raise SystemExit("--calibrate needs measured records in real_exp_data.csv")
        scm = calibrate_scm(bench)
        scm_status = f"calibrated on {len(bench)} measured records"
        with open(os.path.join(out_dir, "scm_calibrated.json"), "w", encoding="utf-8") as fh:
            json.dump(dataclasses.asdict(scm), fh, indent=2)
    print("      SCM coefficients:", scm_status)
    print("     ", dataclasses.asdict(scm))

    print("      EC2 creep & shrinkage (standard / modified) ...")
    t = default_time_grid()
    env = DEFAULT_ENV
    sims = {n: {"standard": simulate(props_from_mix(m), env, False, t, scm),
                "modified": simulate(props_from_mix(m), env, True, t, scm)}
            for n, m in mixes.items()}

    print(f"[3/5] Monte Carlo (N = {mc_n}) ...")
    mcs = {n: run_monte_carlo(m.fcm28, m.fa_frac, m.sl_frac, MCConfig(n=mc_n), True, "R", t, scm)
           for n, m in mixes.items()}

    print("[4/5] Validation ...")
    metrics = pred = None
    if bench is not None:
        pred = predict_benchmark(bench, scm)
        metrics = validation_table(pred)
        cv = cross_validate(bench) if calibrate else None
        if cv is not None:
            metrics = pd.concat([metrics, cv], ignore_index=True)
        print(metrics.round(3).to_string(index=False))
        pred.to_csv(os.path.join(out_dir, "validation_data_predictions.csv"), index=False)

    print("[5/5] Figures and tables ...")
    files = [fig1_pareto(res, out_dir), fig2_creep(sims, out_dir, env.t0),
             fig3_shrinkage(sims, out_dir),
             fig4_monte_carlo(mcs["M3_Hybrid_Green"], sims["M3_Hybrid_Green"]["modified"],
                              out_dir, env.t0)]
    if pred is not None:
        files.append(fig5_validation(pred, metrics, out_dir))
    else:
        print("      Fig5 skipped: add measured records to real_exp_data.csv.")
    summary = build_summary(mixes, sims, mcs, metrics)
    summary.to_csv(os.path.join(out_dir, "results_summary.csv"), index=False)
    write_latex(os.path.join(out_dir, "latex_tables.tex"), mixes, sims, mcs, metrics, cfg)
    print("      MC summary (M3) at 50 years:")
    print(summary_at(mcs["M3_Hybrid_Green"], (18250.0,)).round(2).to_string(index=False))
    print("Done. Files written to:", os.path.abspath(out_dir))
    for f in files:
        print("  ", f)
    return {"mixes": mixes, "sims": sims, "mcs": mcs, "metrics": metrics, "pred": pred,
            "files": files, "scm": scm}


def main() -> None:
    p = argparse.ArgumentParser(description="Run the complete green-concrete study.")
    p.add_argument("--out", default="results", help="output directory")
    p.add_argument("--fck", type=float, default=35.0, help="target f_ck [MPa]")
    p.add_argument("--pop", type=int, default=100, help="NSGA-II population")
    p.add_argument("--gen", type=int, default=150, help="NSGA-II generations")
    p.add_argument("--mc-n", type=int, default=1000, help="Monte Carlo samples")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exp-data", default=DEFAULT_DATA_PATH, help="measured-data CSV")
    p.add_argument("--calibrate", action="store_true", help="fit SCM coefficients to the data")
    p.add_argument("--scm-json", default=None, help="load previously calibrated coefficients")
    p.add_argument("--quick", action="store_true", help="small run for smoke testing")
    a = p.parse_args()
    if a.quick:
        a.pop, a.gen, a.mc_n = 40, 40, 200
    run_pipeline(a.out, a.fck, a.pop, a.gen, a.mc_n, a.seed, a.exp_data, a.calibrate, a.scm_json)


if __name__ == "__main__":
    main()
