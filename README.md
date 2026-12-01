# Green concrete: NSGA-II mix optimisation + EN 1992-1-1 creep & shrinkage

## One-command run (all analyses + 5 figures at 300 DPI)
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python validation_and_plots.py --out results          # add --quick for a smoke test
```
Outputs in `results/`: `Fig1_Pareto_CO2_Cost.png`, `Fig2_Creep_50Years_Comparison.png`,
`Fig3_Shrinkage_Components.png`, `Fig4_MonteCarlo_Confidence.png`,
`Fig5_Literature_Validation.png`, `results_summary.csv`, `latex_tables.tex`
(+ `validation_data_predictions.csv`).

Interactive app: `streamlit run app.py`

## Modules
| File | Role |
|---|---|
| `mix_optimizer.py` | NSGA-II (pure NumPy), CO2 / cost objectives, Bolomey + EN 206 k-value strength, volume closure |
| `eurocode2_viscoelastic.py` | EN 1992-1-1 Annex B creep, 3.1.4 shrinkage; standard and SCM-modified variants |
| `monte_carlo_uncertainty.py` | N = 1000 propagation of RH, f_cm, h0 scatter |
| `validation_and_plots.py` | benchmark, R2 / RMSE / MAPE, figures, CSV + LaTeX export, full pipeline |
| `app.py` | Streamlit interface |

## Before submitting a paper
1. **Benchmark data**: by default a *synthetic* ACI 209R-92 trend benchmark is used.
   Replace it with real measurements: `python validation_and_plots.py --exp-data data.csv`
   (columns `mix, quantity, dt_days, observed`; quantity = `creep` or `shrinkage`).
2. **SCM coefficients** (`SCMCoefficients`) are illustrative; calibrate them on test data.
3. Emission factors, unit costs, Bolomey constant K = 27 MPa and k-values are assumptions
   (see `mix_optimizer.py`); replace with EPD / local values.
