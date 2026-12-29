# Appendix H Protocol: Realistic-Market Supplement

**Status:** Protocol fixed before implementation  
**Date:** 2026-12-29  
**Scope:** Appendix H only. The main experiment and its results are not changed.

## 1. Purpose

This protocol specifies the supplementary experiment in Appendix H. It responds to:

- **Major 1:** contract multiplier, whole contracts, funding, and a cash/holdings ledger consistent with available volume.
- **Major 2:** execution timing, pre-order information, and bid-ask spread sensitivity.

The main text keeps its original normalized-unit experiment and results. Appendix H is a separate, realistic-market replication under the same underlying and test window as the extended sample. It is not a replacement for the main results, and its numbers should not be mixed with the main tables.

## 2. Data and universe

- Underlying: CSI 300 ETF options (510300/159919), same data source and sample as the main experiment.
- Universe: six contracts per rebalancing period, three calls (`b1`–`b3`) and three puts (`s1`–`s3`).
- Selection: on each turnover date, rank calls and puts separately by traded value (`money`) on that date, take the top three of each type, and sort by strike. The selection uses turnover-date close information; the first eligible fill is the next trading day's open.
- Turnover dates: first trading day after each expiry date. Non-turnover days carry forward the previous period's contracts.
- Training period: 2022-01-04 to 2023-03-31 (301 trading dates).
- Test period: 2023-04-03 to 2023-12-29. There are **183 trading dates** and **182 daily return observations** (the first date is the initial valuation). The reviewer's "182 trading days" corresponds to the 182 return observations; this protocol records both numbers explicitly.
- Expiry dates in the test period: 2023-04-26, 2023-05-24, 2023-06-28, 2023-07-26, 2023-08-23, 2023-09-27, 2023-10-25, 2023-11-22, 2023-12-27.
- Turnover dates in the test period: 2023-04-27, 2023-05-25, 2023-06-29, 2023-07-27, 2023-08-24, 2023-09-28, 2023-10-26, 2023-11-23, 2023-12-28.
- Data completeness in the selected test rows: 1,098 contract-days, zero missing/non-positive opens, zero zero-volume rows. The fallback rule in Section 5 still applies if a future data refresh introduces gaps.

## 3. Timing and information set

| Stage | Rule |
|---|---|
| Observe at `t` close | Prices, underlying price, IV, Greeks, HV, moneyness, turbulence and all state features use data up to `t` close only. |
| Decide at `t` close | The policy observes the state at `t` close and produces the order for each contract. |
| Submit | Order is submitted after `t` close. No same-day close execution. |
| Fill at `t+1` open | Fill at the option's `open` on `t+1` (plus/minus the spread scenario). |
| Mark at `t+1` close | Holdings are marked at `t+1` close; reward uses the close-to-close NAV change. |
| Expiry day `T` | Orders from `T-1` close fill at `T` open. Remaining positions at `T` close are cash-settled at intrinsic value using the underlying close `S_T`. No order is submitted at `T` close. |
| Next turnover `T+1` | New contracts are selected using `T+1` close traded value; first fill is `T+2` open. |

No feature, selection, or execution decision may use information after the decision time.

## 4. Portfolio, contracts, and accounting

- Initial capital: **600,000 CNY**.
- Multiplier: **10,000**. One contract equals 10,000 ETF units. Premium is quoted in CNY per ETF unit; contract value = premium x 10,000.
- Whole contracts only. Holdings `h_{t,i}` are integer contracts.
- Long-only, no short selling.
- Position limit: `0 <= h_{t,i} <= 480` contracts per contract series.
- Daily net trade limit: `a_{t,i}` is an integer in `[-30, 30]` contracts per series per day. The action is a net change, not a target weight.
- Execution order: process sells first, then buys. A sell is capped at current holdings; a buy is capped by available cash. Any unexecuted quantity is recorded as unfilled.
- Fees: 0.01% of notional on both buys and sells, matching the main experiment's `buy_cost_pct = sell_cost_pct = 0.0001`. Expiry settlement is charged 0.01% of settlement notional for accounting consistency. No fixed per-contract fee is added in Appendix H; the fee convention and this limitation are documented in the paper and response letter.
- Expiry settlement: for a put, `max(K - S_T, 0)`; for a call, `max(S_T - K, 0)`, where `S_T` is the underlying ETF close on the expiry date. Settlement is a cash settlement, not a market sale, and holdings become zero after settlement.

## 5. Execution edge cases

- If the `t+1` open is missing or non-positive, or the contract has zero volume on `t+1`, no fill is recorded for that series on that day; the order is not silently moved to the close.
- If cash is insufficient for the requested buy, reduce the buy to the largest affordable whole-contract quantity.
- If the requested sell exceeds holdings, cap the sell at holdings.
- On an expiry date, orders submitted at the previous close may fill at the expiry-day open; remaining holdings are then settled at intrinsic value. No new order is submitted at the expiry close.
- On the turnover date after expiry, the portfolio holds cash until the new contracts' first fill at the following open.

## 6. State, action, and reward

State dimension: **67**:

`[cash_t / V0, P_t(6), h_t / 480(6), indicators(9 x 6)]`

- `cash_t / V0`: cash divided by initial capital (scale-free).
- `P_t(6)`: option premiums at `t` close (CNY per ETF unit).
- `h_t / 480(6)`: holdings divided by the per-series position limit.
- Indicators (nine per contract): `exercise_price`, `base_p`, `diff_days`, `hv`, `iv`, `delta`, `gamma`, `vega`, `moneyness`, all as of `t` close.

Action: six-dimensional vector of net contract changes in `[-30, 30]`. The policy outputs values in `[-1, 1]`; multiply by 30 and round to the nearest integer.

Reward:

`r_t = (NAV_{t+1} - NAV_t) / V0`

This is the same normalized reward as the main experiment: the main experiment used `0.1 x Delta NAV` with `V0 = 60,000`, which equals `Delta NAV / 600,000 = Delta NAV / V0` for `V0 = 60,000`. Using `V0 = 600,000` in Appendix H therefore keeps the reward dimensionless without an extra 10x scaling.

NAV at `t` close:

`NAV_t = cash_t + sum_i h_{t,i} x close_{t,i} x 10,000`

At expiry, `close` is replaced by the intrinsic settlement value for the remaining contracts.

## 7. Bid-ask spread scenarios

The baseline uses the raw open price. Sensitivity scenarios apply a half-spread to the fill price:

- Scenario S0: baseline, no spread.
- Scenario S1: half-spread = 0.0001 CNY per unit (one tick).
- Scenario S2: half-spread = 0.5% of the open.
- Scenario S3: half-spread = 1.0% of the open.

Buy fill = `open + half-spread`; sell fill = `max(open - half-spread, 0)`. Each scenario is evaluated by re-executing the fixed trained policy in the same test window under the modified fill prices (closed-loop), without retraining. Settlement is not spread-adjusted. The same execution rules apply to the DRL algorithms and the reference benchmarks.

## 8. Training and evaluation

- Algorithms: A2C, DDPG, PPO, TD3, SAC.
- Seeds: 42, 123, 456.
- Training timesteps and hyperparameters: same as the main/extended experiments (`A2C 50k`, `DDPG 50k`, `PPO 200k`, `TD3 50k`, `SAC 70k`; PPO/TD3/SAC parameters from `config.py`).
- Training window: 2022-01-04 to 2023-03-31. Test window: 2023-04-03 to 2023-12-29. No validation split.
- Runs: 5 algorithms x 3 seeds = 45 runs.
- Reference benchmarks: the equal-weight option portfolio and buy-and-hold 510300 ETF, evaluated under the same Appendix H execution, whole-contract, fee, and timing rules; they are deterministic and are not counted in the 45 training runs.
- Reported metrics: terminal value multiple (TVM = final NAV / 600,000), annualized Sharpe ratio (daily mean / daily std x sqrt(252)), maximum drawdown, Calmar ratio, cumulative return, total fees, number of fills, average participation, and settlement count. Report mean and standard deviation across the three seeds.

## 9. Ledger schema

Trade-level ledger (`ledgers/appendix_C/<algo>/seed<seed>/trades.csv`):

`signal_date, trade_date, algo, seed, ts_code, tic, side, requested_contracts, filled_contracts, unfilled_contracts, price_type, price_unit, multiplier, price_contract, gross_amount, fee_rate, fee, cash_before, cash_after, holdings_before, holdings_after, nav_before, nav_after, volume, participation, note`

Daily ledger (`ledgers/appendix_C/<algo>/seed<seed>/daily.csv`):

`date, cash, holdings_value, nav, daily_return, cumulative_return, turbulence, num_positions, total_fees_cum`

Required identities:

- `cash_after = cash_before - side_sign x gross_amount - fee`
- `holdings_after = holdings_before + side_sign x filled_contracts`
- `nav = cash + sum(holdings x close x 10,000)` (or settlement value on expiry)
- `daily_return = nav_t / nav_{t-1} - 1`
- `sum(fees) = total_fees_cum` at the final date

## 10. Key-date checks

These are full-limit illustrations and ledger checks; actual quantities depend on the trained policy.

- **2023-04-03 signal, 2023-04-04 open fill:** the April contracts are `s1 = 10005212.SH` (K=3.90), `s2 = 10005213.SH` (K=4.00), `s3 = 10005214.SH` (K=4.10). The 4/4 opens are 0.0103, 0.0270, 0.0651 CNY per unit. If 30 contracts of each put are bought, gross amount = `30 x 10,000 x (0.0103 + 0.0270 + 0.0651) = 30,720 CNY` (5.12% of 600,000), fee at 0.01% = 3.07 CNY. Under the t+1-open rule the fill is at the 4/4 open; the 4/3 close valuation is not used for execution.
- **2023-04-26 expiry:** underlying close `S_T = 3.951`. Intrinsic values: `s1 = 0`, `s2 = 0.049`, `s3 = 0.149`; calls `b1 = 0.051`, `b2 = 0`, `b3 = 0`. If 480 contracts of each put remain at the expiry close (before any 4/26 open sale), the settlement value is `480 x 10,000 x (0 + 0.049 + 0.149) = 950,400 CNY`. No 4/26 close sale is assumed; remaining positions are settled.
- **2023-04-27 turnover, 2023-04-28 open fill:** May contracts are selected using 4/27 close traded value; the first eligible fill is 4/28 open.

## 11. Acceptance criteria

1. The protocol is fixed before implementation; any change requires an explicit protocol update.
2. The Appendix H environment implements all rules in Sections 3–6.
3. The 4/3 and 4/26 hand checks pass and are recorded in the key-date ledger.
4. All ledger identities in Section 9 hold for every run.
5. Main experiment results, tables 1–6, and main figures remain unchanged.
6. Appendix H reports the 15 training runs (45 baseline and spread replays) and the spread scenarios; no result is claimed beyond what the appendix tables show.
