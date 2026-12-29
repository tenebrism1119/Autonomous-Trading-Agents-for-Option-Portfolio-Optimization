# -*- coding: utf-8 -*-
"""Verify Appendix H ledgers and export key-date tables.

For every (algorithm, seed) run in ``results_appendix_C``:

* trade-level identities (cash, holdings, gross, fee);
* daily-level identities (NAV, return, fees);
* execution timing (fill strictly after signal; settlement on expiry);
* position cap, daily trade cap, non-negative cash/holdings;
* volume/participation sanity;
* independent replay of the trade ledger;
* 2023-04-03 (signal) and 2023-04-26 (expiry settlement) extracts.

Outputs
-------
``results_appendix_C/_ledger_checks/verify_ledger_report.csv``
``results_appendix_C/_ledger_checks/key_dates_ledger.csv``
``results_appendix_C/_ledger_checks/key_dates_summary.csv``
``results_appendix_C/_ledger_checks/unit_conversion.csv``
"""

import os

import numpy as np
import pandas as pd

from config import ALGORITHMS, SEEDS, PLAN_C
from pipeline import load_full_data, slice_period

TEST_START = '2023-04-03'
TEST_END = '2023-12-30'
KEY_SIGNAL = '2023-04-03'
KEY_EXPIRY = '2023-04-26'
RESULT_DIR = 'results_appendix_C'
OUT_DIR = os.path.join(RESULT_DIR, '_ledger_checks')
INITIAL = float(PLAN_C['initial_amount'])
MULT = int(PLAN_C['multiplier'])


def run_checks(algo, seed, exp_set):
    path = os.path.join(RESULT_DIR, '%s_seed%d' % (algo, seed))
    t = pd.read_csv(os.path.join(path, 'trades.csv'), dtype={'signal_date': str, 'trade_date': str})
    d = pd.read_csv(os.path.join(path, 'daily.csv'), dtype={'date': str})

    checks = {}
    checks['n_days'] = len(d) == 183
    checks['n_returns'] = len(d) - 1 == 182

    sign = t['side'].map({'buy': 1, 'sell': -1, 'settle': -1}).astype(float)
    gross = t['gross_amount'].astype(float)
    fee = t['fee'].astype(float)
    filled = t['filled_contracts'].astype(int)

    checks['cash_identity'] = bool(np.allclose(
        t['cash_after'].astype(float),
        t['cash_before'].astype(float) - sign * gross - fee, atol=1e-6))
    checks['holdings_identity'] = bool(np.allclose(
        t['holdings_after'].astype(int),
        t['holdings_before'].astype(int) + sign * filled))
    checks['gross_identity'] = bool(np.allclose(
        gross, filled * t['price_unit'].astype(float) * MULT, atol=1e-6))
    checks['fee_identity'] = bool(np.allclose(
        fee, gross * t['fee_rate'].astype(float), atol=1e-9))

    nav = d['nav'].astype(float)
    checks['nav_identity'] = bool(np.allclose(
        nav, d['cash'].astype(float) + d['holdings_value'].astype(float), atol=1e-6))
    checks['daily_return_identity'] = bool(np.allclose(
        d['daily_return'].astype(float).values[1:], nav.values[1:] / nav.values[:-1] - 1.0,
        atol=1e-12))
    checks['cum_return_identity'] = bool(np.allclose(
        d['cumulative_return'].astype(float).values, nav.values / INITIAL - 1.0, atol=1e-12))
    checks['fees_reconcile'] = bool(abs(float(t['fee'].sum()) - float(d['total_fees_cum'].iloc[-1])) < 1e-6)

    checks['cash_nonnegative'] = bool(float(d['cash'].min()) >= -1e-6)
    checks['holdings_nonnegative'] = bool(int(t['holdings_after'].min()) >= 0)
    checks['position_cap'] = bool(int(t['holdings_after'].max()) <= PLAN_C['max_position_contracts'])
    trade_rows = t[t['side'].isin(['buy', 'sell'])]
    checks['daily_trade_cap'] = bool(int(trade_rows['filled_contracts'].max()) <= PLAN_C['hmax_contracts']) \
        if len(trade_rows) else True

    bs = trade_rows
    checks['fill_after_signal'] = bool((bs['trade_date'] > bs['signal_date']).all()) if len(bs) else True
    settle = t[t['side'] == 'settle']
    checks['settle_on_expiry'] = bool(
        settle['trade_date'].isin(exp_set).all() and
        (settle['trade_date'] == settle['signal_date']).all()) if len(settle) else True
    checks['no_signal_on_expiry'] = bool(not bs['signal_date'].isin(exp_set).any()) if len(bs) else True
    checks['signal_dates_are_trading_days'] = bool(
        t['signal_date'].isin(set(d['date'])).all() and t['trade_date'].isin(set(d['date'])).all())

    filled_rows = t[(filled > 0) & t['side'].isin(['buy', 'sell'])]
    checks['participation_le_1'] = bool((filled_rows['participation'].astype(float) <= 1.0 + 1e-9).all()) \
        if len(filled_rows) else True
    checks['volume_positive'] = bool((filled_rows['volume'].astype(float) > 0).all()) \
        if len(filled_rows) else True

    # independent replay of the trade ledger
    cash = INITIAL
    hold = {tic: 0 for tic in ['b1', 'b2', 'b3', 's1', 's2', 's3']}
    for row in t.itertuples():
        s = {'buy': 1, 'sell': -1, 'settle': -1}[row.side]
        cash += -s * float(row.gross_amount) - float(row.fee)
        hold[row.tic] += s * int(row.filled_contracts)
    checks['replay_cash'] = bool(abs(cash - float(d['cash'].iloc[-1])) < 1e-6)
    checks['replay_holdings_nonneg'] = bool(all(v >= 0 for v in hold.values()))
    checks['replay_positions'] = bool(sum(1 for v in hold.values() if v > 0) == int(d['num_positions'].iloc[-1]))

    # key dates
    k43 = t[(t['signal_date'] == KEY_SIGNAL) | (t['trade_date'] == KEY_SIGNAL)].copy()
    k426 = t[(t['signal_date'] == KEY_EXPIRY) | (t['trade_date'] == KEY_EXPIRY)].copy()
    key = {
        'algo': algo, 'seed': seed,
        'apr3_rows': int(len(k43)),
        'apr3_signal_contracts': int(k43[k43['side'] == 'buy']['requested_contracts'].sum()) if len(k43) else 0,
        'apr3_fill_contracts': int(k43[k43['side'] == 'buy']['filled_contracts'].sum()) if len(k43) else 0,
        'apr3_gross': float(k43[k43['side'] == 'buy']['gross_amount'].sum()) if len(k43) else 0.0,
        'apr3_fee': float(k43[k43['side'] == 'buy']['fee'].sum()) if len(k43) else 0.0,
        'apr26_rows': int(len(k426)),
        'apr26_settle_contracts': int(k426[k426['side'] == 'settle']['filled_contracts'].sum()) if len(k426) else 0,
        'apr26_settle_gross': float(k426[k426['side'] == 'settle']['gross_amount'].sum()) if len(k426) else 0.0,
        'apr26_settle_fee': float(k426[k426['side'] == 'settle']['fee'].sum()) if len(k426) else 0.0,
    }
    return checks, key, k43, k426, t


def main():
    try:
        df, expire_dates, turnover_dates, _ = load_full_data()
    except FileNotFoundError:
        df = pd.read_csv(os.path.join('data', 'selected_contracts_2022_2023.csv'),
                         encoding='utf-8-sig')
        df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
        expire_dates = sorted(df['expire_date'].dropna().unique())
    exp_set = set(d for d in expire_dates if TEST_START <= d <= '2023-12-29')
    os.makedirs(OUT_DIR, exist_ok=True)

    reports, keys, k43_all, k426_all = [], [], [], []
    for algo in ALGORITHMS:
        for seed in SEEDS:
            checks, key, k43, k426, t = run_checks(algo, seed, exp_set)
            reports.append({'algo': algo, 'seed': seed, **checks})
            keys.append(key)
            k43_all.append(k43)
            k426_all.append(k426)

    rep = pd.DataFrame(reports)
    rep.to_csv(os.path.join(OUT_DIR, 'verify_ledger_report.csv'), index=False, encoding='utf-8-sig')
    key_sum = pd.DataFrame(keys)
    key_sum.to_csv(os.path.join(OUT_DIR, 'key_dates_summary.csv'), index=False, encoding='utf-8-sig')

    cols = ['algo', 'seed', 'signal_date', 'trade_date', 'ts_code', 'tic', 'side', 'requested_contracts',
            'filled_contracts', 'price_type', 'price_unit', 'multiplier', 'price_contract',
            'gross_amount', 'fee', 'cash_before', 'cash_after', 'holdings_before',
            'holdings_after', 'nav_before', 'nav_after', 'volume', 'participation', 'note']
    for frame, name in [(k43_all, 'key_dates_ledger_apr3.csv'), (k426_all, 'key_dates_ledger_apr26.csv')]:
        out = pd.concat(frame, ignore_index=True)
        out = out[[c for c in cols if c in out.columns]]
        out.to_csv(os.path.join(OUT_DIR, name), index=False, encoding='utf-8-sig')

    # unit conversion table for 4/4 open and 4/26 intrinsic
    te = slice_period(df, TEST_START, TEST_END)
    rows = []
    for date, label, side in [('2023-04-04', 'open', 'buy'), ('2023-04-26', 'intrinsic', 'settle')]:
        day = te[te['date'] == date].set_index('tic')
        s = float(day['base_p'].iloc[0])
        for tic in ['s1', 's2', 's3']:
            r = day.loc[tic]
            k = float(r['exercise_price'])
            is_call = r['contract_type'] == 'CO'
            px = float(r['open']) if label == 'open' else (max(s - k, 0) if is_call else max(k - s, 0))
            qty = 30 if label == 'open' else 480
            gross = qty * px * MULT
            rows.append({
                'date': date, 'tic': tic, 'ts_code': r['code'], 'price_type': label,
                'price_unit_cny': px, 'multiplier': MULT, 'price_contract_cny': px * MULT,
                'contracts': qty, 'units': qty * MULT, 'gross_cny': gross,
                'fee_rate': 0.0001, 'fee_cny': gross * 0.0001, 'side': side,
            })
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, 'unit_conversion.csv'), index=False, encoding='utf-8-sig')

    # summary
    check_cols = [c for c in rep.columns if c not in ('algo', 'seed')]
    n_fail = int((~rep[check_cols].astype(bool)).sum().sum())
    print('=' * 66)
    print('Appendix H ledger verification')
    print('=' * 66)
    print('runs: %d, checks per run: %d, failed checks: %d' % (len(rep), len(check_cols), n_fail))
    if n_fail:
        for c in check_cols:
            if not rep[c].astype(bool).all():
                print('  FAIL:', c, rep.loc[~rep[c].astype(bool), ['algo', 'seed']].to_dict('records'))
    print('\nkey dates summary:')
    print(key_sum.to_string(index=False))
    print('\nunit conversion:')
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print('\nartifacts: %s' % OUT_DIR)
    return 0 if n_fail == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())