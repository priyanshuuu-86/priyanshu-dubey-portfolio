# Priyanshu Dubey — Data Analytics & Data Science Portfolio

Four end-to-end projects built to answer business questions, not just run models.

| # | Project | Type | Core tools | Status |
|---|---------|------|------------|--------|
| 01 | [Revenue-at-Risk & Customer Retention Control Tower](01-retention-control-tower/) | Data Analyst | SQL, Python, pandas, Streamlit | ✅ Complete |
| 02 | [E-commerce Fulfilment & Customer Experience Control Tower](02-fulfilment-control-tower/) | Data Analyst | SQL (DuckDB), Python, statistics, Streamlit | ✅ Complete |
| 03 | [Credit Default Risk — Explainable Scorecard & Decision Simulator](03-credit-risk-lab/) | Data Scientist | Python, scikit-learn, LightGBM, SHAP, Streamlit | ✅ Complete |
| 04 | [Demand Forecasting & Inventory Simulator](04-demand-forecasting-lab/) | Data Scientist | Python, LightGBM, rolling-origin backtest, inventory simulation, Streamlit | ✅ Complete |

Each project folder contains its own README, source code, SQL, outputs, and a teaching pack (teach pack, interview Q&A, demo script, quiz).

## Repository layout

```
01-retention-control-tower/     # DA-1: UCI Online Retail II — complete
02-fulfilment-control-tower/    # DA-2: Olist Brazilian E-Commerce — complete
03-credit-risk-lab/             # DS-1: Home Credit Default Risk — complete
04-demand-forecasting-lab/      # DS-2: Rossmann Store Sales — complete
index.html, styles.css, script.js, assets/   # Public portfolio site (served at the repo root)
docs/                           # LinkedIn profile rewrite + portfolio review notes
```

## Live links

- **Portfolio:** https://priyanshuuu-86.github.io/priyanshu-dubey-portfolio/
- **01 · Retention Control Tower:** https://priyanshu-dubey-portfolio-xebwdjdisbr2cszc6ewyk9.streamlit.app/
- **02 · Fulfilment Control Tower:** https://priyanshu-dubey-portfolio-cginjw5hutgfgenlhxmwtg.streamlit.app/
- **03 · Credit Risk Lab:** https://priyanshu-dubey-portfolio-whl2a3izghci6s7fsdinzt.streamlit.app/
- **04 · Demand Forecasting & Inventory Simulator:** https://priyanshu-dubey-portfolio-baedjmttczv5ncwijboptu.streamlit.app/

## Portfolio site (local preview)

```bash
# from the repository root
python3 -m http.server 8080   # open http://localhost:8080
```

The site is served from the repository root: `index.html`, `styles.css`, `script.js`, `assets/` (GitHub Pages: branch `main`, folder `/ (root)`). Project code lives in the four numbered folders; portfolio links point to `github.com/priyanshuuu-86/priyanshu-dubey-portfolio`.

Every project folder also has its own `README.md`, `outputs/executive_summary.md`, Streamlit dashboard and `docs/` teach pack (walk-through, interview Q&A, demo script, quiz).

## Data policy

Raw datasets are **not committed** to GitHub. Each project README explains how to download the public dataset and reproduce the outputs. Processed, non-confidential summary tables are committed where useful.

## Author

**Priyanshu Dubey** — Operational Analyst (Merchant Acquiring) | M.Sc. Statistics | Data Analyst / Data Scientist
