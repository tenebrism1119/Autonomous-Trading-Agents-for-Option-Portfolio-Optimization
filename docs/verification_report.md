# Verification Report

## 1. Main experiment unchanged

The revision does not modify the main experiment's data, training runs, result files, Tables 1-6, or main figures. The main text changes are limited to wording, statistical reporting, citations, and the new Appendix H. The original main-result baseline is preserved in `results_wf_noval/` and `results_ext_noval/`.

## 2. Appendix H ledger checks

`verify_ledger.py` checks all 15 baseline runs (five algorithms x three seeds) on 21 ledger identities plus the day-count and return-count checks (23 checks per run). All 15 runs pass every check:

- cash recursion, holdings recursion, gross-amount and fee recursion;
- NAV recursion and daily-return recursion;
- cumulative-return and fee reconciliation;
- non-negative cash and holdings, position cap (480), daily trade cap (30);
- fills after signal dates, settlement on expiry, no signal on expiry;
- signal dates are trading days, participation <= 1, positive volume;
- closed-loop replay of cash and holdings.

Report file: `results_appendix_C/_ledger_checks/verify_ledger_report.csv`.

## 3. Key-date checks

| Date | Event | Check |
|---|---|---|
| 2023-04-03 signal / 2023-04-04 open | Three April puts, 30 contracts each | Gross 30,720 CNY; fee 3.07 CNY; cash 600,000 -> 569,276.93; holdings 30 per series |
| 2023-04-26 expiry | Intrinsic settlement, `S_T = 3.951` | PPO seed 42: 1,418 contracts, gross 932,110 CNY, fee 93.21 CNY; full 480-contract caps on three puts: 950,400 CNY |

## 4. Date-level paired tests (Table 7)

Each date first averages the PPO-minus-comparator return difference over three seeds, giving n = 182. Inference uses a moving-block bootstrap (block length 5, 10,000 replications) and Holm adjustment over six comparisons.

| Comparison | Mean difference | Unadjusted p | Holm p |
|---|---:|---:|---:|
| Equal-weight | 0.0203 | 0.0877 | 0.1755 |
| Buy-and-hold ETF | 0.0173 | 0.0273 | 0.1070 |
| A2C | 0.0095 | 0.0221 | 0.1070 |
| DDPG | 0.0158 | 0.0073 | 0.0438 |
| TD3 | 0.0176 | 0.0214 | 0.1070 |
| SAC | 0.0120 | 0.1329 | 0.1755 |

Only PPO versus DDPG remains significant after Holm correction at the 5% level. The manuscript therefore describes a positive point advantage, not statistically robust superiority over all comparators.

## 5. Reproducibility

```bash
python verify_ledger.py
python major3_stats.py
python verify_paper_numbers.py
python verify_tables12.py
python figures/plot_appendix_C_nav.py
```

`major3_stats.py` reads `results_ext_noval/` by default and writes `results_major3/`. `verify_tables12.py`, `verify_ledger.py`, and `verify_plan_c_env.py` run from the archived `data/` and `results_*/` files. `verify_paper_numbers.py` is the legacy full-manuscript checker and requires the original in-sample archive through the `EXP_*` environment variables documented in `README.md`.
