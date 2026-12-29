# -*- coding: utf-8 -*-
"""Acceptance checks for the Appendix H realistic-market environment.

Run from the repository root:

    python verify_plan_c_env.py

Checks
------
A. 2023-04-03 signal -> 2023-04-04 open fill: 30 contracts of each put,
   gross amount and fee computed from the actual open prices.
B. 2023-04-26 expiry settlement: 480 contracts of each put settle at
   intrinsic value (protocol: 950,400 CNY).
C. Ledger identities on every trade row of a full-window run.
D. Daily ledger identities, no negative cash, position cap respected,
   182 daily return observations.
"""

import os
import sys

import numpy as np
import pandas as pd

from config import PLAN_C, INDICATORS, PLAN_C_TEST_END
from pipeline import load_full_data, slice_period
from env_c import StockTradingEnvPlanC, TICS

TEST_START = '2023-04-03'
SIGNAL_DATE = '2023-04-03'
FILL_DATE = '2023-04-04'
EXPIRY_DATE = '2023-04-26'

PASS, FAIL = 'PASS', 'FAIL'
results = []


def record(name, ok, detail=''):
    results.append((name, PASS if ok else FAIL, detail))
    print('[%s] %s %s' % (PASS if ok else FAIL, name, detail))


def build_env(df, expiry_dates, spread=(0.0, 0.0), algo='verify', record=True):
    return StockTradingEnvPlanC(
        df=df,
        stock_dim=6,
        multiplier=PLAN_C['multiplier'],
        initial_amount=PLAN_C['initial_amount'],
        hmax_contracts=PLAN_C['hmax_contracts'],
        max_position_contracts=PLAN_C['max_position_contracts'],
        buy_cost_pct=PLAN_C['buy_cost_pct'],
        sell_cost_pct=PLAN_C['sell_cost_pct'],
        reward_scaling=PLAN_C['reward_scaling'],
        state_space=PLAN_C['state_space'],
        action_space=6,
        tech_indicator_list=INDICATORS,
        expiry_dates=expiry_dates,
        spread_abs=spread[0],
        spread_pct=spread[1],
        algo=algo,
        record_ledger=record,
    )


def check_a(df, expiry_dates):
    """4/3 signal -> 4/4 open fill for 30 contracts of each put."""
    env = build_env(df, expiry_dates, algo='scenarioA')
    obs, _ = env.reset()
    day0 = env.day
    assert str(env.dates[day0]) == SIGNAL_DATE, str(env.dates[day0])

    action = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    env.step(action)

    trades = pd.DataFrame(env.trade_log)
    fills = trades[(trades['signal_date'] == SIGNAL_DATE) & (trades['side'] == 'buy')]
    record('A1 three buy fills on 4/4', len(fills) == 3, 'n=%d' % len(fills))
    record('A2 trade_date is 4/4', set(fills['trade_date']) == {FILL_DATE},
           str(sorted(set(fills['trade_date']))))
    record('A3 filled 30 each', list(fills['filled_contracts']) == [30, 30, 30],
           str(list(fills['filled_contracts'])))

    open_px = df[df['date'] == FILL_DATE].set_index('tic').loc[['s1', 's2', 's3'], 'open'].values.astype(float)
    used_px = fills['price_unit'].values.astype(float)
    record('A4 fill price equals 4/4 open', np.allclose(used_px, open_px, atol=1e-9),
           'used=%s open=%s' % (np.round(used_px, 4).tolist(), np.round(open_px, 4).tolist()))

    expect_gross = float(np.sum(open_px) * 30 * PLAN_C['multiplier'])
    got_gross = float(fills['gross_amount'].sum())
    record('A5 gross amount matches open x 30 x 10,000',
           abs(got_gross - expect_gross) < 1e-6,
           'got=%.2f expect=%.2f' % (got_gross, expect_gross))
    record('A6 gross equals protocol 30,720 CNY', abs(got_gross - 30720.0) < 1e-6,
           'got=%.2f' % got_gross)

    expect_fee = expect_gross * 0.0001
    record('A7 fee equals 0.01% of notional', abs(float(fills['fee'].sum()) - expect_fee) < 1e-9,
           'got=%.4f expect=%.4f' % (float(fills['fee'].sum()), expect_fee))

    expect_cash = PLAN_C['initial_amount'] - expect_gross - expect_fee
    record('A8 cash after fill', abs(env.cash - expect_cash) < 1e-6,
           'got=%.2f expect=%.2f' % (env.cash, expect_cash))
    record('A9 holdings 30 each', list(env.holdings) == [0, 0, 0, 30, 30, 30],
           str(env.holdings.tolist()))
    return env


def check_b(df, expiry_dates):
    """480 contracts of each put held into the 4/26 expiry settle at intrinsic."""
    env = build_env(df, expiry_dates, algo='scenarioB')
    env.reset()
    day_idx = int(np.where(env.dates == EXPIRY_DATE)[0][0])
    env.day = day_idx
    env.cash = 0.0
    env.holdings = np.array([0, 0, 0, 480, 480, 480], dtype=int)
    env.nav_history = [env._nav(day_idx)]
    env.trade_log = []

    rows = env._settle(day_idx)
    trades = pd.DataFrame(rows)
    got = float(trades['gross_amount'].sum())
    record('B1 expiry settlement total is 950,400 CNY', abs(got - 950400.0) < 1e-6,
           'got=%.2f' % got)

    by_tic = trades.set_index('tic')['price_unit'].astype(float).to_dict()
    expect = {'s1': 0.0, 's2': 0.049, 's3': 0.149}
    ok = all(abs(by_tic[t] - expect[t]) < 1e-9 for t in expect)
    record('B2 intrinsic values s1=0, s2=0.049, s3=0.149', ok, str(by_tic))

    record('B3 holdings zero after settlement', int(np.sum(env.holdings)) == 0,
           str(env.holdings.tolist()))


def check_cd(df, expiry_dates):
    """Full-window run: ledger identities and portfolio constraints."""
    env = build_env(df, expiry_dates, algo='scenarioCD')
    env.reset()

    rng = np.random.default_rng(7)
    steps = 0
    while True:
        a = rng.uniform(-0.35, 0.35, size=6)
        obs, reward, done, trunc, _ = env.step(a)
        steps += 1
        if done:
            break

    trades, daily = env.ledger_frames()
    record('C1 step count covers the window', steps == env.n_days - 1,
           'steps=%d n_days=%d' % (steps, env.n_days))

    # Trade identities. side_sign: +1 buy, -1 sell and -1 for expiry settlement
    # (settlement adds cash and reduces holdings, exactly like a sale).
    sign = trades['side'].map({'buy': 1, 'sell': -1, 'settle': -1}).astype(float)
    gross = trades['gross_amount'].astype(float)
    fee = trades['fee'].astype(float)
    cash_ok = np.allclose(
        trades['cash_after'].astype(float),
        trades['cash_before'].astype(float) - sign * gross - fee, atol=1e-6)
    h_ok = np.allclose(
        trades['holdings_after'].astype(int),
        trades['holdings_before'].astype(int) + sign * trades['filled_contracts'].astype(int))
    gross_ok = np.allclose(
        gross, trades['filled_contracts'].astype(float) * trades['price_unit'].astype(float) * 10000,
        atol=1e-6)
    fee_ok = np.allclose(fee, gross * trades['fee_rate'].astype(float), atol=1e-9)
    record('C2 cash identity on all trade rows', bool(cash_ok), 'n=%d' % len(trades))
    record('C3 holdings identity on all trade rows', bool(h_ok))
    record('C4 gross == filled x price x 10,000', bool(gross_ok))
    record('C5 fee == gross x rate', bool(fee_ok))

    # Daily identities
    nav_ok = np.allclose(
        daily['nav'].astype(float),
        daily['cash'].astype(float) + daily['holdings_value'].astype(float), atol=1e-6)
    nav = daily['nav'].astype(float).values
    ret_ok = np.allclose(daily['daily_return'].astype(float).values[1:],
                         nav[1:] / nav[:-1] - 1.0, atol=1e-12)
    cum_ok = np.allclose(daily['cumulative_return'].astype(float).values,
                         nav / PLAN_C['initial_amount'] - 1.0, atol=1e-12)
    record('C6 nav == cash + holdings value', bool(nav_ok))
    record('C7 daily return from nav', bool(ret_ok))
    record('C8 cumulative return from nav', bool(cum_ok))

    record('D1 cash never negative', float(daily['cash'].min()) >= -1e-6,
           'min=%.4f' % float(daily['cash'].min()))
    record('D2 position cap respected', int(trades['holdings_after'].max()) <= PLAN_C['max_position_contracts'],
           'max=%d' % int(trades['holdings_after'].max()))
    n_ret = len(daily) - 1
    record('D3 daily return observations == 182', n_ret == 182, 'n=%d' % n_ret)
    record('D4 final fees reconcile with ledger', abs(float(trades['fee'].sum()) - float(daily['total_fees_cum'].iloc[-1])) < 1e-6,
           'ledger=%.4f daily=%.4f' % (float(trades['fee'].sum()), float(daily['total_fees_cum'].iloc[-1])))
    return env, trades, daily


def check_state(env):
    obs = env._get_state()
    record('E1 state dimension is 67', len(obs) == 67, 'len=%d' % len(obs))
    record('E2 cash leg scaled by V0', abs(obs[0] - env.cash / env.initial_amount) < 1e-12)
    h = np.array(obs[1 + 6: 1 + 12])
    record('E3 holdings leg scaled by 480', np.allclose(h, env.holdings / 480.0))


def main():
    print('=' * 66)
    print('Appendix H environment acceptance checks')
    print('=' * 66)
    try:
        df_full, expire_dates, turnover_dates, base_df = load_full_data()
    except FileNotFoundError:
        root = os.path.dirname(os.path.abspath(__file__))
        df_full = pd.read_csv(os.path.join(root, 'data', 'selected_contracts_2022_2023.csv'),
                              encoding='utf-8-sig')
        df_full['date'] = pd.to_datetime(df_full['date']).dt.strftime('%Y-%m-%d')
        expire_dates = sorted(df_full['expire_date'].dropna().unique())
    df = slice_period(df_full, TEST_START, PLAN_C_TEST_END)
    print('test window: %s ~ %s, %d days' % (df['date'].min(), df['date'].max(), df['date'].nunique()))

    expiry_in_test = [d for d in expire_dates if TEST_START <= d < PLAN_C_TEST_END]
    print('expiry dates in window: %d' % len(expiry_in_test))

    env_a = check_a(df, expire_dates)
    check_b(df, expire_dates)
    env_cd, trades, daily = check_cd(df, expiry_dates=expiry_in_test)
    check_state(env_cd)

    print('-' * 66)
    n_fail = sum(1 for _, s, _ in results if s == FAIL)
    print('checks: %d, failed: %d' % (len(results), n_fail))
    out_dir = os.path.join('results_appendix_C', '_env_checks')
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(results, columns=['check', 'status', 'detail']).to_csv(
        os.path.join(out_dir, 'env_checks.csv'), index=False, encoding='utf-8-sig')
    trades.to_csv(os.path.join(out_dir, 'scenarioCD_trades.csv'), index=False, encoding='utf-8-sig')
    daily.to_csv(os.path.join(out_dir, 'scenarioCD_daily.csv'), index=False, encoding='utf-8-sig')
    print('artifacts: %s' % out_dir)
    if n_fail:
        print('RESULT: FAIL (%d)' % n_fail)
        return 1
    print('RESULT: PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())