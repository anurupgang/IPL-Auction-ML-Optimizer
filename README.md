# 🏏 IPL 2027 Auction Player Valuation & Analytics Pipeline

A modular machine learning and data analytics pipeline designed to predict player valuations and evaluate franchise squad fits for the upcoming IPL auction. Built using historical Cricsheet match records, domestic T20 leagues (SMAT, DPL, UPT20, TNPL), and global T20 leagues (ILT20, SA20, BBL, CPL).

---

## 🚀 Project Overview & Architecture

To ensure a clean, production-ready environment and avoid notebook clutter, the pipeline is split into modular execution layers:

- **`ipl_auction_pipeline.ipynb`**: The primary, streamlined notebook used for running live auction pool simulations, retention list analyses, and valuation outputs.
- **`utils.py`**: A dedicated external script housing core pipeline logic, including Cricsheet name normalization (`V Kohli`, `MS Dhoni`), feature merging, and missing value imputation wrappers.
- **`player_features.csv`**: A cumulative historical feature matrix tracking key player metrics across seasons.
- **`ipl_exploration_archive.ipynb`**: Deprecated sandbox containing historical code, exploratory data analysis (EDA), and initial prototyping steps.

---

## 📊 Features Tracked

The pipeline aggregates and evaluates players across several core dimensions:
* **Experience & History:** Career seasons played, IPL history flag (`has_ipl_history`).
* **Batting Performance:** Prior runs, balls faced, and career batting strike rates.
* **Bowling Performance:** Prior wickets, balls bowled, runs conceded, and bowling economy.
* **Valuation Layers:** Multi-layered predictive modeling (Base L1 valuation and franchise tactical fit scoring).

---

## 🛠️ Quick Start & Usage

1. **Clone the Repository & Activate Environment:**
   ```bash
   git clone [https://github.com/anurupgang/IPL-Auction-ML-Optimizer.git](https://github.com/your-username/IPL-Auction-ML-Optimizer.git)
   cd IPL-Auction-ML-Optimizer
   conda activate conda-ipl_auction_env
