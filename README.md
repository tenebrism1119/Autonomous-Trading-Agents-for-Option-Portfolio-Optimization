# Autonomous Trading Agents for HS300 ETF Option Portfolio Optimization

Deep Reinforcement Learning approach to option portfolio management on the Chinese CSI 300 ETF options market, using 5 algorithms (A2C, DDPG, PPO, TD3, SAC).

Code accompanying the paper *"Autonomous Trading Agents for Option Portfolio Optimization: A Deep Reinforcement Learning Approach"*.

## Protocol at a glance

- **No validation set.** For every algorithm and every random seed, the model obtained at the end of training is used directly. No checkpoint selection is performed.
- **Three random seeds** (42, 123, 456). Results are reported as mean ± standard deviation. Because the seeds share the same market dates, paired tests average the PPO-minus-comparator difference across seeds on each date (n = 182), with moving-block bootstrap intervals and Holm adjustment across six comparisons.
- **Configurations** reported in the paper:

| Paper section | Configuration | Training / test window | Produced by |
|---------------|---------------|------------------------|-------------|
| 4.2 | Main experiment | train 2022-07-01 – 2023-03-31 (184 d) / test 2023-04-03 – 2023-05-31 (39 d) | `walk_forward_noval.py` |
| 4.3.3 | Second rebalancing window | train 2023-01-03 – 2023-09-28 (182 d) / test 2023-10-09 – 2023-11-30 (39 d) | `walk_forward_noval.py` |
| 4.3.4 | Extended sample | train 2022-01-04 – 2023-03-31 (301 d) / test 2023-04-03 – 2023-12-29 (183 d) | `extended_noval.py` |
| 4.5 | Supplementary (American options) | single exploratory window, three reward specifications | `soybean_meal_american_options/` |
| Appendix H | Realistic-market supplement | train 2022-01-04 – 2023-03-31 (301 d) / test 2023-04-03 – 2023-12-29 (183 d) | `run_appendix_c.py` |

The main experiment and the second rebalancing window are two of the seven consecutive windows produced by `walk_forward_noval.py`; all seven windows are reported in Appendix I, together with the train/test market-condition table explaining why the two main-text windows (the only down-trending train/test pair) were highlighted.

## Project Structure

```
Autonomous-Trading-Agents-for-Option-Portfolio-Optimization/
├── config.py                   # Configuration (paths, hyperparameters, indicators)
├── data_loader.py              # Data loading, contract selection, HV / BS Greeks
├── trading_env.py              # Custom Gymnasium trading environment
├── evaluate.py                 # Backtesting, metrics (TVM / MDD / Sharpe), benchmarks
├── pipeline.py                 # Shared utilities: window definitions, data loading,
│                               #   period slicing, summaries, paired t-tests
│
├── walk_forward_noval.py       # Rolling out-of-sample backtest, no validation
│                               #   -> paper Sections 4.2 and 4.3
├── extended_noval.py           # Extended-sample experiment, no validation
│                               #   -> paper Section 4.4
├── build_experiment_folders.py # Assembles the per-experiment result folders
├── report_three_experiments.py # Three-experiment comparison report (xlsx / docx / md)
├── gen_noval_report.py         # Rolling-backtest workbook and NAV figure
├── report_rollback_noval.py    # Rolling-backtest report
├── portfolio_rl_hs300_con.py   # Base single-window pipeline
├── portfolio_rl_hs300_con.ipynb
│
├── plot_paper_nav_with_ew.py   # Redraws the paper NAV figures (both benchmarks)
├── verify_paper_numbers.py     # Cross-checks every number in the paper
│                               #   against the stored result files
├── verify_tables12.py          # Recomputes Tables 1-2 descriptive statistics
├── major3_stats.py             # Date-level tests, block bootstrap, Holm correction
│
├── env_c.py                    # Appendix H realistic-market environment
├── run_appendix_c.py           # Train/evaluate Appendix H (5 algorithms x 3 seeds)
├── benchmark_equal_weight_c.py # Appendix H equal-weight benchmark
├── summarize_appendix_c.py     # Appendix H performance table
├── summarize_spreads.py        # Appendix H spread scenarios S1-S3
├── verify_ledger.py            # Appendix H ledger identities and key-date tables
├── verify_plan_c_env.py        # Appendix H environment acceptance checks
│
├── results_wf_noval/           # Seven rolling windows, three seeds
├── results_ext_noval/          # Extended sample, three seeds
├── results_appendix_C/         # Appendix H results, spread replays, ledgers
├── results_major3/             # Table 7 date-level stats and Appendix I table
├── trained_models_appendix_C/  # Appendix H model archives (GitHub Release)
├── data/                       # Derived panels and Tushare fetch script
├── ledgers/                    # Combined key-date ledger extracts
├── figures/                    # Appendix H figure and plotting script
├── docs/                       # Data dictionary, protocol, verification report
├── soybean_meal_american_options/  # Supplementary American-option experiment (4.5)
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Rolling out-of-sample backtest (seven windows, three seeds).
# Window indices are 0-based: index 3 is the main experiment,
# index 6 is the second rebalancing window.
python walk_forward_noval.py --windows 3 6

# Full rolling backtest (all seven windows)
python walk_forward_noval.py

# Extended-sample experiment, three seeds
python extended_noval.py

# Supplementary American-option experiment
python soybean_meal_american_options/main.py

# Appendix H realistic-market supplement: 15 baseline runs + spread replays
python run_appendix_c.py --all
python benchmark_equal_weight_c.py
python summarize_appendix_c.py
python summarize_spreads.py
python verify_ledger.py
```

The result CSV files, ledgers, derived data panels, and figures are tracked in this repository. Trained model archives (`*.zip`) are excluded from the Git tree and attached to the tagged GitHub Release. Raw Tushare option bars are not redistributed; the derived panels in `data/` and the fetch script document how to rebuild them.

## Reproducing the Reported Numbers

Three standalone scripts check the manuscript against the archived results. Their
input and output locations are configurable, so they run on any machine:

| Variable | Default | Purpose |
|----------|---------|---------|
| `PAPER_ROOT` | parent of this code directory | root of the paper workspace |
| `EXP_MAIN_DIR` | `<PAPER_ROOT>/exp1_main_experiment/results` | main experiment results |
| `EXP_SECOND_DIR` | `<PAPER_ROOT>/exp2_second_rebalancing_window/results` | second-window results |
| `EXP_EXT_DIR` | `<PAPER_ROOT>/exp3_extended_sample/results` | extended-sample results |
| `EXP_SOY_DIR` | `<PAPER_ROOT>/exp4_soybean_meal/results/results_ablation_reward` | American-option results |
| `FIG_OUT_DIR` | `<PAPER_ROOT>/figures` | output folder for redrawn NAV figures |

```bash
# Recompute TVM / MDD / Sharpe from the daily returns and print one
# PASS / DIFF line per number quoted in the paper (tables 3-9, abstract, text).
python verify_paper_numbers.py

# Recompute the descriptive statistics of tables 1-2 from the raw option data.
python verify_tables12.py

# Redraw the seven NAV figures with both benchmarks
# (buy-and-hold ETF and equal-weight option portfolio).
python plot_paper_nav_with_ew.py

# Recompute date-level tests (Table 7) and the Appendix I seven-window table.
python major3_stats.py

# Verify Appendix H ledgers and export key-date tables.
python verify_ledger.py

# Redraw the Appendix H NAV figure.
python figures/plot_appendix_C_nav.py
```

`verify_tables12.py`, `verify_ledger.py`, `verify_plan_c_env.py`, and
`major3_stats.py` run directly from the repository root using the archived
`data/` and `results_*/` files. `verify_paper_numbers.py` is the legacy
full-manuscript cross-checker; it expects the original in-sample result archive
and can be pointed at it with the `EXP_MAIN_DIR`, `EXP_SECOND_DIR`,
`EXP_EXT_DIR`, and `EXP_SOY_DIR` environment variables. The Appendix H ledger
check reports `PASS` for all 15 baseline runs (23 checks per run); see
`docs/verification_report.md`.

## Pipeline Overview

| Step | Module | Description |
|------|--------|-------------|
| 1 | `data_loader.py` | Load Tushare CSV data, select 6 liquid contracts per rebalancing period |
| 2 | `pipeline.py` | Window boundaries, feature engineering, turbulence index, period slicing |
| 3 | `trading_env.py` | Build the Gymnasium trading environment |
| 4 | `walk_forward_noval.py` / `extended_noval.py` | Train A2C, DDPG, PPO, TD3 and SAC; retain the final model |
| 5 | `evaluate.py` | Compute TVM / MDD / Sharpe, aggregate across seeds, plot NAV curves |

## Data

Data source: Tushare Pro (provided as local CSV files).

- **Option daily bars**: `<DATA_ROOT>/options/daily/*.csv` (per trading day)
- **Contract info**: `<DATA_ROOT>/options/contracts/all_option_contracts.csv`
- **ETF prices**: `<DATA_ROOT>/underlyings/etf/510300.SH.csv`

`DATA_ROOT` defaults to `./data/data` and can be overridden with the `DATA_ROOT` environment variable:

```bash
set DATA_ROOT=D:\path\to\your\data\data      # Windows
export DATA_ROOT=/path/to/your/data/data     # bash
```

**Credentials.** No API token is stored in this repository. The supplementary soybean-meal script reads its (optional) Tushare token from the environment:

```bash
set TUSHARE_TOKEN=xxxxxxxx      # Windows
export TUSHARE_TOKEN=xxxxxxxx   # bash
```

## Contract Selection Logic

At each monthly rebalancing date (next trading day after option expiration):
1. Select the top-3 **call** contracts by trading value (money)
2. Select the top-3 **put** contracts by trading value
3. Sort each group by strike price
4. Assign labels: b1/b2/b3 (calls) + s1/s2/s3 (puts)

Non-turnover days carry forward the previous period's contracts.

## Trading Environment

- **State space**: `[cash] + price(×6) + holdings(×6) + indicators(×9×6)` = **67 dimensions**
  - 9 per-contract features: `exercise_price, base_p, diff_days, hv, iv, delta, gamma, vega, moneyness`
- **Action space**: `Box([-1, 1], shape=(6,))` — scaled by hmax = 30000 and floored to integer
- **Reward**: `(V_t - V_{t-1}) × reward_scaling (0.1)`, where `V_t` is the NAV net of transaction costs
- **Transaction cost**: 0.01 % per side (`buy_cost_pct` / `sell_cost_pct` = 0.0001)
- **Constraints**: long-only positions; turbulence index ≥ 90 triggers forced liquidation

## Evaluation Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| TVM | V_T / V_0 | Terminal Value Multiple (1.0 = break-even) |
| MDD | min(V_t / max(V_s) - 1) | Maximum Drawdown |
| SR | (E[r_d] - r_f) / σ(r_d) × √252 | Annualized Sharpe Ratio (r_f = 0) |

## Training Hyperparameters

| Algorithm | Timesteps | Key Parameters |
|-----------|-----------|---------------|
| A2C | 50,000 | default |
| DDPG | 50,000 | default |
| PPO | 200,000 | lr = 0.00025, batch = 128, n_steps = 2048 |
| TD3 | 50,000 | lr = 0.001, batch = 50, buffer = 100k |
| SAC | 70,000 | lr = 0.0001, batch = 50, buffer = 100k, ent_coef = auto_0.1 |

## Appendix H: Realistic-Market Supplement

Appendix H keeps the main experiment unchanged and adds a separate whole-contract,
next-open supplement with:

- initial capital 600,000 CNY, contract multiplier 10,000 ETF units;
- long-only integer contracts, at most 480 contracts per series, at most 30 net
  contracts per series per day;
- close-of-day observation and order submission, next-session open fill;
- 0.01% proportional fee per side, also charged on expiry settlement notional;
- baseline S0 with no bid-ask spread and spread scenarios S1 (one tick),
  S2 (0.5%) and S3 (1.0%);
- 15 training runs (5 algorithms x 3 seeds) and 45 spread replays;
- equal-weight option and buy-and-hold ETF benchmarks under the same rules.

The protocol is documented in `docs/appendix_protocol.md`, units and ledger
fields in `docs/data_dictionary.md`, and ledger verification in
`docs/verification_report.md`. Key-date extracts are in
`ledgers/key_dates_20230403_20230426.csv`; full trade and daily ledgers are in
`results_appendix_C/<run>/trades.csv` and `daily.csv`.

## Data and Ledger Archive

- `data/selected_contracts_2022_2023.csv`: 484 trading days x 6 selected
  contracts, with HV, implied volatility, Delta, Gamma, Vega and moneyness.
- `data/etf_510300_2022_2023.csv`: underlying ETF closes.
- `data/fetch_tushare.py`: rebuilds the raw Tushare inputs from a user token.
- `results_wf_noval/`: seven rolling windows, three seeds.
- `results_ext_noval/`: extended sample, three seeds.
- `results_appendix_C/`: Appendix H results, spread replays, benchmarks, ledgers.
- `results_major3/`: date-level tests and the Appendix I seven-window table.

Model archives are attached to the GitHub Release tagged `v2.0-appendix`.
No API token or raw third-party option bars are included in the repository.
