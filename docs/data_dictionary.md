# Data Dictionary and Accounting Conventions

## 1. Units

| Item | Main experiment | Appendix H realistic-market supplement |
|---|---|---|
| Initial capital `V0` | 60,000 CNY | 600,000 CNY |
| Position unit | one normalized contract | one exchange contract |
| Contract multiplier | 1 (normalized) | 10,000 ETF units per contract |
| Premium quote | CNY per unit | CNY per ETF unit |
| Contract value | price x 1 | price x 10,000 |
| Price tick | 0.0001 CNY per ETF unit | 0.0001 CNY per ETF unit |
| Maximum daily net trade | 30,000 contracts per series | 30 contracts per series |
| Position cap | not explicitly capped | 480 contracts per series |
| Transaction fee | 0.01% of notional per side | 0.01% of notional per side; also on expiry settlement notional |
| Bid-ask spread | none in baseline | none in S0; S1 one tick, S2 0.5%, S3 1.0% half-spread |

The exchange contract terms are those of the Shanghai Stock Exchange CSI 300 ETF options: multiplier 10,000 ETF units and minimum price increment 0.0001 CNY.

## 2. Derived data files

### `data/selected_contracts_2022_2023.csv`

One row per selected contract-day: 484 trading days x 6 contracts = 2,904 rows.

| Column | Meaning |
|---|---|
| `code` | Tushare option contract code |
| `date` | trading date |
| `exchange` | exchange code (`SSE`) |
| `pre_settle`, `pre_close` | previous settlement and close |
| `open`, `high`, `low`, `close`, `settle` | daily option prices (CNY per ETF unit) |
| `volume` | daily trading volume (contracts) |
| `money` | daily traded value used for contract ranking (Tushare raw unit) |
| `money_cny` | daily traded value in CNY (`money x 1,000`), used in Tables 1-2 |
| `oi` | open interest |
| `name` | contract name |
| `contract_type` | `CO` call or `PO` put |
| `underlying_symbol` | underlying ETF code |
| `exercise_price` | strike `K` |
| `expire_date` | expiration date |
| `tic` | fixed label `b1`-`b3` for calls, `s1`-`s3` for puts, sorted by strike |
| `base_p` | underlying ETF close `S` |
| `diff_days` | calendar days to expiration |
| `hv` | annualized historical volatility used by the state |
| `hv_daily` | daily historical volatility (`hv / sqrt(252)`), used in Tables 1-2 |
| `iv` | Black-Scholes implied volatility |
| `delta`, `gamma`, `vega` | Black-Scholes Greeks |
| `moneyness` | `S / K` |
| `turbulence` | turbulence index; set to 100 on expiration dates |

The raw Tushare option bars and contract master file are not redistributed; `data/fetch_tushare.py` documents how to rebuild them with a user-supplied token.

### `data/etf_510300_2022_2023.csv`

Columns: `date`, `close` (CNY per ETF unit). Used for the buy-and-hold benchmark and historical volatility.

## 3. Result folders

| Folder | Content |
|---|---|
| `results_wf_noval/` | Seven rolling windows (main, second, rolling1-rolling7), three seeds; `metrics.csv` and `test_returns.csv` per run, plus pooled summaries |
| `results_ext_noval/` | Extended sample (April-December 2023), three seeds; `metrics_test.csv`, `metrics_train.csv`, `returns_test.csv`, `returns_train.csv` |
| `results_appendix_C/` | Appendix H: 15 baseline runs and 45 spread replays, benchmarks, summaries, environment checks, and ledger checks |
| `results_major3/` | Date-level paired tests (`major3_date_level_stats.csv`) and the seven-window table (`appendix_A2_rolling_windows.csv`) |

Trained model archives (`*.zip`) are excluded from the Git tree and attached to the tagged GitHub Release.

## 4. Appendix H trade-level ledger

Each run has `results_appendix_C/<algo>_seed<seed>/trades.csv` (and a `_S1_tick` / `_S2_050pct` / `_S3_100pct` suffix for spread replays).

| Column | Meaning |
|---|---|
| `signal_date` | date whose close produced the order |
| `trade_date` | date of execution (next trading day open) or expiry settlement |
| `algo`, `seed` | algorithm and random seed |
| `ts_code`, `tic` | option code and fixed contract label |
| `side` | `buy`, `sell`, or `settle` |
| `requested_contracts`, `filled_contracts`, `unfilled_contracts` | whole-contract quantities |
| `price_type`, `price_unit` | `open` / `settlement` and quote unit |
| `multiplier` | 10,000 |
| `price_contract` | CNY per contract |
| `gross_amount` | `filled_contracts x 10,000 x price_unit` |
| `fee_rate`, `fee` | 0.0001 and fee amount |
| `cash_before`, `cash_after` | cash balance (CNY) |
| `holdings_before`, `holdings_after` | contracts held in the named series |
| `nav_before`, `nav_after` | net asset value (CNY) |
| `volume`, `participation` | contract daily volume and `filled_contracts / volume` |
| `note` | execution or settlement annotation |

Daily ledger: `results_appendix_C/<run>/daily.csv` with `date, cash, holdings_value, nav, daily_return, cumulative_return, turbulence, num_positions, total_fees_cum`.

Required identities:

- `cash_after = cash_before - sign x gross_amount - fee`, where `sign = +1` for buy and `-1` for sell/settle.
- `holdings_after = holdings_before + sign x filled_contracts`.
- `nav = cash + sum(holdings x close x 10,000)`; on expiry, intrinsic value replaces close.
- `daily_return = nav_t / nav_{t-1} - 1`.
- `sum(fees) = total_fees_cum` at the final date.

## 5. Key dates

- **3 April 2023 close / 4 April 2023 open:** April contracts `s1 = 10005212.SH` (K=3.90), `s2 = 10005213.SH` (K=4.00), `s3 = 10005214.SH` (K=4.10); 4 April opens 0.0103, 0.0270, 0.0651 CNY per unit. Thirty contracts of each put cost 30,720 CNY gross (5.12% of 600,000), fee 3.07 CNY.
- **26 April 2023 expiry:** underlying close `S_T = 3.951`; intrinsic values `s1 = 0`, `s2 = 0.049`, `s3 = 0.149`; full 480-contract caps on all three puts give `480 x 10,000 x (0 + 0.049 + 0.149) = 950,400 CNY`.
- PPO seed 42 settles 1,418 contracts for 932,110 CNY gross and 93.21 CNY fee; the three PPO seeds span 1,276-1,418 contracts and 840,260-939,130 CNY gross.

## 6. Source and reproducibility

The derived panel is generated from Tushare Pro data with `data_loader.prepare_data()` and `data_loader.calculate_bs_greeks()`. No API token is stored in the repository. Set `DATA_ROOT` to a local Tushare data directory to regenerate the raw panels, or use the archived CSVs in `data/` to reproduce the reported tables.
