"""Streamlit interface: live mix optimisation and EC2 creep/shrinkage analysis.

Run with:   streamlit run app.py
"""
from __future__ import annotations

from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from eurocode2_viscoelastic import (
    EnvConditions, SCMCoefficients, default_time_grid, props_from_mix, simulate,
)
from mix_optimizer import MixDesign, OptimizerConfig, mixes_to_table, run_all
from monte_carlo_uncertainty import MCConfig, run_monte_carlo, summary_at

st.set_page_config(page_title="Green concrete: EC2 creep & shrinkage", layout="wide")

COLORS = {"M0_Control": "#4d4d4d", "M1_LowCO2_FA": "#1f77b4",
          "M2_LowCO2_GGBFS": "#d62728", "M3_Hybrid_Green": "#2ca02c"}


@st.cache_data(show_spinner="Running NSGA-II optimisation ...")
def cached_optimisation(fck: float, pop: int, gen: int, seed: int) -> Dict[str, object]:
    """Optimise the four scenarios (cached per parameter set)."""
    return run_all(OptimizerConfig(fck_target=fck, pop_size=pop, n_gen=gen, seed=seed))


@st.cache_data(show_spinner="Running Monte Carlo ...")
def cached_mc(mix: MixDesign, n: int, rh_mean: float, rh_sd: float, fcm_sd: float,
              h0: float, t0: float, ts: float, scm: SCMCoefficients) -> Dict[str, object]:
    """Monte Carlo for one mix (cached)."""
    cfg = MCConfig(n=n, rh_mean=rh_mean, rh_sd=rh_sd, fcm_sd=fcm_sd,
                   h0_nominal=h0, t0=t0, ts=ts)
    return run_monte_carlo(mix.fcm28, mix.fa_frac, mix.sl_frac, cfg, True, "R", None, scm)


# ------------------------------- sidebar --------------------------------
st.sidebar.header("Optimisation")
fck = st.sidebar.select_slider("Target f_ck (MPa)", options=[30, 35, 40, 45, 50], value=35)
pop = st.sidebar.slider("NSGA-II population", 40, 200, 80, 10)
gen = st.sidebar.slider("Generations", 40, 300, 100, 10)
seed = st.sidebar.number_input("Random seed", value=42, step=1)

st.sidebar.header("Environment")
rh = st.sidebar.slider("Relative humidity RH (%)", 30, 95, 60)
h0 = st.sidebar.slider("Notional size h0 = 2Ac/u (mm)", 50, 1000, 200, 10)
t0 = st.sidebar.slider("Age at loading t0 (days)", 1, 365, 28)
ts = st.sidebar.slider("Start of drying ts (days)", 1, 28, 7)

st.sidebar.header("SCM correction coefficients")
with st.sidebar.expander("Edit (illustrative defaults)"):
    d = SCMCoefficients()
    scm = SCMCoefficients(
        alpha_shift_fa=st.number_input("alpha shift, FA", value=d.alpha_shift_fa, step=0.1),
        alpha_shift_sl=st.number_input("alpha shift, GGBFS", value=d.alpha_shift_sl, step=0.1),
        phi_fa=st.number_input("eta_phi slope, FA", value=d.phi_fa, step=0.05),
        phi_sl=st.number_input("eta_phi slope, GGBFS", value=d.phi_sl, step=0.05),
        ca_fa=st.number_input("eta_ca slope, FA", value=d.ca_fa, step=0.05),
        ca_sl=st.number_input("eta_ca slope, GGBFS", value=d.ca_sl, step=0.05),
        cd_fa=st.number_input("eta_cd slope, FA", value=d.cd_fa, step=0.05),
        cd_sl=st.number_input("eta_cd slope, GGBFS", value=d.cd_sl, step=0.05),
    )

st.title("Low-carbon green concrete: optimisation and EN 1992-1-1 time-dependent behaviour")
try:
    res = cached_optimisation(float(fck), int(pop), int(gen), int(seed))
except RuntimeError as exc:
    st.error(f"Optimisation failed: {exc}")
    st.stop()

mixes: Dict[str, MixDesign] = res["mixes"]
env = EnvConditions(rh=float(rh), h0=float(h0), t0=float(t0), ts=float(ts))
t = default_time_grid()
sims = {n: {"standard": simulate(props_from_mix(m), env, False, t, scm),
            "modified": simulate(props_from_mix(m), env, True, t, scm)}
        for n, m in mixes.items()}

tab_mix, tab_creep, tab_shr, tab_mc, tab_sens = st.tabs(
    ["Mixes & Pareto", "Creep", "Shrinkage", "Monte Carlo", "Sensitivity"])

# ------------------------------- tab 1 ----------------------------------
with tab_mix:
    st.dataframe(mixes_to_table(mixes).round(3).T, use_container_width=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    Fg = res["global_front"]
    o = np.argsort(Fg[:, 0])
    ax.plot(Fg[o, 0], Fg[o, 1], "-o", ms=3, color="0.55", label="Global front")
    for n, m in mixes.items():
        ax.scatter(m.co2, m.cost, s=80, color=COLORS[n], edgecolor="k", label=n, zorder=5)
    ax.set_xlabel("Embodied carbon (kg CO2e/m3)")
    ax.set_ylabel("Cost (USD/m3)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    st.pyplot(fig)

# ------------------------------- tab 2 ----------------------------------
with tab_creep:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for n, s in sims.items():
        for tag, ls in (("standard", "--"), ("modified", "-")):
            k = s[tag]["t"] > t0
            ax.plot(s[tag]["t"][k], s[tag]["phi"][k], ls=ls, color=COLORS[n],
                    label=f"{n} ({tag})")
    ax.set_xscale("log")
    ax.set_xlabel("Age t (days)")
    ax.set_ylabel("Creep coefficient phi(t, t0)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=2)
    st.pyplot(fig)
    st.dataframe(pd.DataFrame({n: {"phi_50y standard": s["standard"]["phi"][-1],
                                   "phi_50y modified": s["modified"]["phi"][-1]}
                               for n, s in sims.items()}).round(3), use_container_width=True)

# ------------------------------- tab 3 ----------------------------------
with tab_shr:
    choice = st.selectbox("Mix", list(mixes))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for key, col in (("eps_cd", "#1f77b4"), ("eps_ca", "#d62728"), ("eps_cs", "k")):
        ax.plot(t, sims[choice]["modified"][key], "-", color=col, label=f"{key} modified")
        ax.plot(t, sims[choice]["standard"][key], "--", color=col, label=f"{key} standard")
    ax.set_xscale("log")
    ax.set_xlabel("Age t (days)")
    ax.set_ylabel("Shrinkage strain (microstrain)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=3)
    st.pyplot(fig)

# ------------------------------- tab 4 ----------------------------------
with tab_mc:
    c1, c2, c3, c4 = st.columns(4)
    mix_mc = c1.selectbox("Mix ", list(mixes), index=3)
    n_mc = c2.slider("Samples N", 200, 5000, 1000, 100)
    rh_sd = c3.slider("RH std. dev. (%)", 1.0, 15.0, 8.0, 0.5)
    fcm_sd = c4.slider("f_cm std. dev. (MPa)", 0.5, 8.0, 3.5, 0.5)
    mc = cached_mc(mixes[mix_mc], int(n_mc), float(rh), float(rh_sd), float(fcm_sd),
                   float(h0), float(t0), float(ts), scm)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (q, lab) in zip(axes, (("phi", "phi(t, t0)"), ("eps_cs", "eps_cs (microstrain)"))):
        k = mc["t"] > (t0 if q == "phi" else 0)
        st_ = mc["stats"][q]
        ax.fill_between(mc["t"][k], st_["p025"][k], st_["p975"][k], alpha=0.15, color="g")
        ax.fill_between(mc["t"][k], st_["p05"][k], st_["p95"][k], alpha=0.35, color="g")
        ax.plot(mc["t"][k], st_["mean"][k], color="g")
        ax.set_xscale("log")
        ax.set_xlabel("Age t (days)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    st.pyplot(fig)
    st.dataframe(summary_at(mc).round(3), use_container_width=True)

# ------------------------------- tab 5 ----------------------------------
with tab_sens:
    mix_s = st.selectbox("Mix  ", list(mixes), index=3)
    props = props_from_mix(mixes[mix_s])
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for rh_i, ls in zip((40, 60, 80), ("-", "--", ":")):
        for h_i, col in zip((100, 300, 500), ("#1f77b4", "#d62728", "#2ca02c")):
            e = EnvConditions(float(rh_i), float(h_i), float(t0), float(ts))
            s = simulate(props, e, True, t, scm)
            k = s["t"] > t0
            axes[0].plot(s["t"][k], s["phi"][k], ls=ls, color=col, label=f"RH {rh_i}%, h0 {h_i}")
            axes[1].plot(s["t"], s["eps_cs"], ls=ls, color=col)
            rows.append({"RH (%)": rh_i, "h0 (mm)": h_i, "phi_50y": s["phi"][-1],
                         "eps_cs_50y (ue)": s["eps_cs"][-1]})
    for ax, lab in zip(axes, ("phi(t, t0)", "eps_cs (microstrain)")):
        ax.set_xscale("log")
        ax.set_xlabel("Age t (days)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=5, ncol=3)
    st.pyplot(fig)
    st.dataframe(pd.DataFrame(rows).round(3), use_container_width=True)

st.caption("SCM coefficients are illustrative defaults - calibrate with your own test data.")
