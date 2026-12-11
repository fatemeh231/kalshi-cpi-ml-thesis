# Calibration Bias in Kalshi Macroeconomic Prediction Markets: A Cross-Market Study of Non-Persistence

**Author:** Seyedeh Fatemeh Hosseininasab  
**Supervisor:** M.J. Shayegan  
**Institution:** University of Science and Culture, Tehran, Iran  
**Status:** ✅ Published on SSRN | [Read the Paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7771381)

---

## 📌 Project Overview

This repository contains the complete data pipeline, machine learning models, statistical analysis, and trading backtests for our research paper on calibration bias in Kalshi prediction markets. The study examines whether calibration bias in macroeconomic prediction markets (CPI, Core CPI, GDP) is a stable, correctable structural feature or non-persistent noise.

### Research Questions
1. Does calibration bias exist in modern prediction markets?
2. Is this bias persistent and correctable using historical data?
3. Can machine learning or statistical methods improve probability forecasts?
4. Is any predictive edge economically viable after transaction costs?

---

## 🎯 Key Findings

### Main Result: Bias is Non-Persistent
- **In-sample bias exists:** Bucket biases reach magnitudes up to **0.27** in mid-range contracts
- **Out-of-sample correction fails:** All four correction methods (static, empirical-Bayes, walk-forward, AR(1)) fail to improve Brier scores
- **Formal proof:** AR(1) analysis shows **39 of 40** bucket-time-series exhibit no significant autocorrelation (mean ρ = +0.033)
- **Economic reality:** Walk-forward backtests with realistic transaction costs show no consistent profitability

### Methodological Contribution
- **Data leakage warning:** We document that naive observation-year train/test splits create information leakage that inflates apparent improvements by 4-5%
- **Correct approach:** Always split by **release year** (event identifier), not observation date

### Implications
- Modern prediction markets (Kalshi) exhibit **strong-form efficiency**
- Historical bias cannot be systematically exploited
- Raw market prices are defensible probability estimates

---

## 📊 Dataset

### Data Source
- **Market:** Kalshi (CFTC-regulated event-contract exchange)
- **API:** `https://api.elections.kalshi.com/trade-api/v2`
- **Markets:** 4 macroeconomic prediction markets
  - CPI Year-over-Year (KXCPIYOY)
  - CPI Month-over-Month (KXCPI)
  - Core CPI (KXCPICORE)
  - GDP (KXGDP)

### Sample Composition
| Market | Total Events | Train Releases | Test Releases | Train Obs | Test Obs |
|--------|--------------|----------------|---------------|-----------|----------|
| CPI YoY | 46 | 26 | 20 | 842 | 1,369 |
| CPI MoM | 63 | 43 | 20 | 1,447 | 922 |
| Core CPI | 51 | 31 | 20 | 892 | 596 |
| GDP | 21 | 14 | 7 | 495 | 417 |
| **Total** | **181** | **114** | **67** | **3,676** | **3,304** |

**Time Period:** January 2022 – August 2026  
**Sampling:** 6 horizons per event (30, 14, 7, 3, 1 day, 1 hour before settlement)  
**Total Observations:** ~7,000 price observations

---

## 🧪 Methodology

### Correction Methods Tested (All Failed Out-of-Sample)

1. **Static Piecewise Correction**
   - Learns bucket bias on train set, applies additive correction to test set
   - Stabilization rule: zeros out corrections where |bias| < 0.06 or n < 20
   - **Result:** Brier changes from -0.8% to -14.2% (worsening)

2. **Empirical-Bayes Shrinkage**
   - Smooth shrinkage toward zero based on sample size and variance
   - Formula: `d_b^EB = w_b × d_b` where `w_b = τ² / (τ² + s_b²/n_b)`
   - **Result:** Brier changes from -1.2% to -14.4%

3. **Walk-Forward Retraining**
   - Retrains bucket bias on rolling window of prior releases
   - Most realistic evaluation of real-time trackability
   - **Result:** Mean Brier delta ≈ 0, help rate 25-65%

4. **AR(1) Time-Varying Bias Model**
   - Formal test: `bias_b(t) = c + ρ_b × bias_b(t-1) + ε_b(t)`
   - Tests whether bias has temporal persistence
   - **Result:** 39/40 buckets show no significant autocorrelation (ρ ≈ 0)

### Machine Learning Baselines (All Failed)

We tested three ML models as baselines:
- **Logistic Regression + Platt Scaling**
- **Random Forest**
- **HistGradientBoosting**

**All performed WORSE than the raw market price**, confirming that ML cannot improve calibration when the underlying bias is non-persistent white noise.

---

## 📂 Repository Structure

.⁫
├── data/
│   ├── raw/                          # Raw API responses (gitignored)
│   │   ├── kxcpi_yoy_markets.csv
│   │   ├── kxcpi_yoy_prices.csv
│   │   └── .‪.‪.‪
│   └── processed/                    # Cleaned panel datasets
│       ├── kxcpi_yoy_panel_v4.csv
│       ├── kxcpi_mom_panel_v4.csv
│       ├── kxcore_cpi_panel_v4.csv
│       └── kxgdp_panel_v4.csv
├── scripts/
│   ├── 00_pull_multi_markets.py      # Step 1: Data extraction
│   ├── 00b_rebuild_panels_from_raw.py # Step 2: Bug fix & panel rebuild
│   ├── 04_ml_and_correction_v4.py     # Step 3: ML baselines
│   ├── 08_unified_pipeline.py         # Step 4: Main analysis pipeline
│   ├── 11_cross_market_event_audit.py # Step 5: Multi-edge backtest
│   ├── 13_bucket_bias_diagnostic.py   # Step 6: Train vs test comparison
│   ├── 14_walkforward_test.py         # Step 7: Walk-forward validation
│   ├── 16_ar1_bias_model.py           # Step 8: AR(1) formal test
│   ├── generate_figures.py            # Step 9: Paper figures
│   └── build_docx.py                  # Step 10: Manuscript generator
├── results/
│   ├── cross_market_summary.csv       # Main results table
│   ├── cross_market_event_audit.csv   # Backtest results
│   ├── ar1_bias_results.csv           # AR(1) coefficients
│   ├── per_market/                    # Per-market bias tables
│   └── figures/                       # Paper figures
├── manuscript/
│   └── Hosseininasab_Kalshi_Calibration_Manuscript.pdf
├── requirements.txt
└── README.md


---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.9+
- Internet connection (for Kalshi API)
- ~2GB disk space for data

### Installation

```bash
# Clone the repository
git clone https://github.com/fatemeh231/kalshi-calibration-bias.git
cd kalshi-calibration-bias

# Install dependencies
pip install -r requirements.txt

# Create directory structure
mkdir -p data/raw data/processed results/per_market results/figures manuscript
```

### Requirements
pandas>=2.0.0
numpy>=1.24.0
requests>=2.28.0
tqdm>=4.65.0
scikit-learn>=1.2.0
statsmodels>=0.14.0
matplotlib>=3.7.0
python-docx>=0.8.11


---

## 🔧 Execution Pipeline

Run the scripts in this exact order to reproduce all results:

### Step 1: Data Extraction
```bash
python scripts/00_pull_multi_markets.py
```
**What it does:** Pulls historical market data and daily candlesticks from Kalshi API for all 4 markets.⁡  
**Output:** `data/raw/kx<market>_markets.csv` and `data/raw/kx<market>_prices.csv`  
**Time:** ~15-30 minutes (rate-limited API calls)

### Step 2: Panel Reconstruction (Bug Fix)
```bash
python scripts/00b_rebuild_panels_from_raw.py
```
**What it does:** Fixes the 100x scaling bug (Kalshi API changed from integer cents to dollar strings in 2026) and builds the final panel datasets.︄  
**Output:** `data/processed/kx<market>_panel_v4.csv`  
**Time:** ~1 minute

### Step 3: ML Baselines
```bash
python scripts/04_ml_and_correction_v4.py
```
**What it does:** Trains Logistic Regression,︋ Random Forest, and HistGradientBoosting models with Platt scaling.⁡ Tests region-specific logistic regression.︅  
**Output:** `data/processed/h2_predictions_<market>.csv`  
**Time:** ~2-5 minutes

### Step 4: Main Analysis Pipeline
```bash
python scripts/08_unified_pipeline.py
```
**What it does:** Runs the stabilized piecewise correction with proper release-year splits,⁪ block bootstrap confidence intervals,⁬ and basic backtest.⁡  
**Output:** `results/cross_market_summary.csv`,‍ `results/per_market/bias_<market>.csv`  
**Time:** ~5-10 minutes

### Step 5: Multi-Edge Backtest
```bash
python scripts/11_cross_market_event_audit.py
```
**What it does:** Tests trading strategy across 12 edge/cost combinations (edges: 0.03, 0.05, 0.07, 0.10; costs: 0.01, 0.02, 0.03). Computes release-level PnL,︋ win rates, and max drawdown.‬  
**Output:** `results/cross_market_event_audit.csv`  
**Time:** ~1 minute

### Step 6: Train vs Test Diagnostic
```bash
python scripts/13_bucket_bias_diagnostic.py
```
**What it does:** Compares train-period and test-period bucket biases.︄ Computes Pearson correlation and sign agreement to test persistence.﻿  
**Output:** Console output with detailed tables  
**Time:** ~30 seconds

### Step 7: Walk-Forward Validation
```bash
python scripts/14_walkforward_test.py
```
**What it does:** Retrains bucket bias on rolling window of previous releases for each test release.​ Most realistic evaluation of real-time trackability.‪  
**Output:** Console output with per-release results  
**Time:** ~2-3 minutes

### Step 8: AR(1) Formal Test
```bash
python scripts/16_ar1_bias_model.py
```
**What it does:** Fits AR(1) model to every bucket-time-series to formally test temporal persistence.﻿  
**Output:** `results/ar1_bias_results.csv`  
**Time:** ~1 minute

### Step 9: Generate Figures
```bash
python scripts/generate_figures.py
```
**What it does:** Creates all figures for the paper (train vs test bias plots,⁮ walk-forward cumulative delta,︉ etc.).  
**Output:** `results/figures/figure1_train_test_bias.png`,⁮ etc.  
**Time:** ~30 seconds

### Step 10: Build Manuscript
```bash
python scripts/build_docx.py
```
**What it does:** Compiles all tables,⁤ figures, and text into a Word document formatted for journal submission.︎  
**Output:** `manuscript/Hosseininasab_Kalshi_Calibration_Manuscript.pdf`  
**Time:** ~30 seconds

---

## 📈 Key Results

### Out-of-Sample Correction Performance

| Market | Brier (Market) | Brier (Corrected) | Improvement (%) | P(imp > 0) |
|--------|----------------|-------------------|-----------------|------------|
| CPI YoY | 0.0639 | 0.0644 | -0.80% | 0.441 |
| CPI MoM | 0.0689 | 0.0699 | -1.47% | 0.170 |
| Core CPI | 0.0994 | 0.1134 | -14.16% | 0.000 |
| GDP | 0.1154 | 0.1283 | -11.21% | 0.017 |

**Interpretation:** Negative improvement = correction made predictions **worse**.‎ All corrections failed.‌

### AR(1) Persistence Results

| Market | Buckets Analyzed | Persistent | Anti-Persistent | No Persistence | Mean ρ |
|--------|------------------|------------|-----------------|----------------|--------|
| CPI YoY | 10 | 1 | 0 | 9 | +0.094 |
| CPI MoM | 10 | 0 | 0 | 10 | -0.038 |
| Core CPI | 10 | 0 | 0 | 10 | +0.054 |
| GDP | 10 | 0 | 0 | 10 | +0.020 |
| **Total** | **40** | **1** | **0** | **39** | **+0.033** |

**Interpretation:** Just 1 of 40 buckets shows significant persistence (consistent with 5% false-positive rate). Bias is white noise.‭

### Train-Test Correlation

| Market | Pearson Correlation | Sign Agreement |
|--------|---------------------|----------------|
| CPI YoY | -0.045 | 40% (4/10) |
| CPI MoM | -0.428 | 50% (5/10) |
| Core CPI | -0.651 | 20% (2/10) |
| GDP | -0.253 | 78% (7/9) |

**Interpretation:** Train-period bias does NOT predict test-period bias.︊ Correlations are near zero or negative.︊

---

## ⚠️ Critical Methodological Warning

### The Data Leakage Trap

**Problem:** If you split data by **observation year** (e.g., all 2024 observations in train,‪ all 2025 in test),︎ you create information leakage.‎

**Why:** A single CPI release (e.g., January 2025) has observations at multiple horizons,︋ some in late December 2024.︋ An observation-year split places some observations of the same release in train and others in test.⁫

**Impact:** This creates a fake 4-5% improvement that vanishes when you correct the split.‎

**Solution:** Always split by **release year** (parse from `event_id`),‌ not observation date.⁣

**Example:**
```python
# WRONG: Split by observation date
df_train = df[df['date'].dt.year <= 2024]
df_test = df[df['date'].dt.year >= 2025]

# CORRECT: Split by release year (parsed from event_id)
df['release_year'] = df['event_id'].apply(parse_release_year)
df_train = df[df['release_year'] <= 2024]
df_test = df[df['release_year'] >= 2025]
```

---

## 🔬 Technical Stack

- **Language:** Python 3.9+
- **Data Processing:** pandas, numpy
- **API Integration:** requests, tqdm
- **Machine Learning:** scikit-learn (LogisticRegression, RandomForestClassifier, HistGradientBoostingClassifier, CalibratedClassifierCV)
- **Statistical Modeling:** statsmodels (OLS for AR(1))
- **Visualization:** matplotlib
- **Document Generation:** python-docx

---

## 📊 Reproducibility

### Random Seeds
All stochastic processes use `seed=42` for reproducibility:
- Block bootstrap resampling
- ML model training
- Data shuffling

### Block Bootstrap
- **Resampling unit:** Event release (not individual observations)
- **Number of iterations:** 1,000
- **Confidence level:** 95%
- **Rationale:** Observations within the same release are correlated

### Evaluation Metrics
- **Primary:** Brier Score (mean squared error between predicted probability and binary outcome)
- **Secondary:** Block bootstrap confidence intervals,⁬ Pearson correlation, AR(1) coefficients

---

## 📄 Citation

If you use this code or data in your research,﻿ please cite:

@article{hosseininasab2026calibration,
  title={Calibration Bias in Kalshi Macroeconomic Prediction Markets: A Cross-Market Study of Non-Persistence},
  author={Hosseininasab, Seyedeh Fatemeh and Shayegan, M.J.},
  journal={SSRN Working Paper},
  year={2026},
  url={https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7771381}
}


---

## 🎓 Academic Context

This project was completed as part of undergraduate research in Computer Science at the University of Science and Culture,︌ Tehran, Iran. The research demonstrates:

- **End-to-end quantitative research pipeline:** Data collection → cleaning → analysis → backtesting → manuscript
- **Rigorous methodology:** Proper handling of look-ahead bias,​ block bootstrap validation,​ walk-forward testing
- **Critical thinking:** Identifying and correcting data leakage,︌ testing multiple correction methods,︉ reporting negative results honestly
- **Practical application:** Real-world financial data,‭ realistic transaction costs,︎ economic viability assessment

---

## 📫 Contact

**Seyedeh Fatemeh Hosseininasab**  
- GitHub: [@fatemeh231](https://github.com/fatemeh231)
- LinkedIn: [fatemeh-hosseininasab](https://linkedin.com/in/fatemeh-hosseininasab/)
- Email: seyedehfatemehhosseininasab2@gmail.com
- ORCID: [0009-0005-5601-6348](https://orcid.org/0009-0005-5601-6348)

**M.J. Shayegan (Corresponding Author)**  
- Email: shayegan@usc.ac.ir
- Institution: University of Science and Culture,︌ Tehran, Iran

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.‭

---

## 🙏 Acknowledgments
We thank the Kalshi team for providing public API access to historical market data.‪ This research did not receive any specific grant from funding agencies.⁫

---

## 📝 Declaration
**Competing Interests:** The authors report no competing interests.‬

**AI Assistance:** During the preparation of this work,​ the authors used AI assistance (Z.ai) for methodology discussion,︂ code debugging, results interpretation, and manuscript drafting.⁠ After utilizing this tool,⁮ the authors reviewed,‍ verified, and edited all content,⁣ carried out all data analysis personally,︃ and take full responsibility for the content of the manuscript.︍

---

**Keywords:** Prediction Markets, Calibration Bias, Kalshi, Market Efficiency, Brier Score, Machine Learning, Backtesting, Data Leakage, AR(1) Model
