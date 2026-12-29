# -*- coding: utf-8 -*-
"""Equal-weight option benchmark under the Appendix H realistic-market accounting.

Rules
-----
* 6 selected contracts per day, equal capital weight (1/6 each).
* Capital 600,000 CNY, multiplier 10,000, whole contracts, 0.01% fee.
* Rebalance signals: first test day and each turnover date (next trading day
  after expiry); orders fill at the next day's open, matching the C protocol.
* Positions still held on an expiry date are cash-settled at intrinsic value.
* No turbulence overlay.

Outputs ``results_appendix_C/_benchmarks/equal_weight/`` with ``trades.csv``,
``daily.csv``, ``nav.csv`` and ``metrics.csv``.
"""

import os

import numpy as np
import pandas as pd

from config import PLAN_C, PLAN_C_TEST_END
from pipeline import load_full_data, slice_period
from evaluate import max_drawdown, sharpe_ratio

TICS = ['b1', 'b2', 'b3', 's1', 's2', 's3']
TEST_START = '2023-04-03'
OUT_DIR = os.path.join('results_appendix_C', '_benchmarks', 'equal_weight')


def main():
    df, expire_dates, turnover_dates, _ = load_full_data()
    te = slice_period(df, TEST_START, PLAN_C_TEST_END).copy()
    dates = sorted(te['date'].unique().tolist())
    n = len(dates)
    exp_set = set(d for d in expire_dates if TEST_START <= d <= dates[-1])
    sig_set = set(d for d in turnover_dates if TEST_START <= d <= dates[-1])
    sig_set.add(dates[0])

    # matrices [day, tic]
    te['_day'] = te['date'].map({d: i for i, d in enumerate(dates)})
    te = te.sort_values(['_day', 'tic'])
    def mat(col):
        return te.pivot(index='_day', columns='tic', values=col).reindex(columns=TICS).values
    open_px = mat('open').astype(float)
    close_px = mat('close').astype(float)
    strike = mat('exercise_price').astype(float)
    is_call = (te.pivot(index='_day', columns='tic', values='contract_type')
               .reindex(columns=TICS).values == 'CO')
    codes = te.pivot(index='_day', columns='tic', values='code').reindex(columns=TICS).values
    base_p = te.groupby('_day')['base_p'].first().values.astype(float)

    mult = PLAN_C['multiplier']
    fee_rate = PLAN_C['buy_cost_pct'][0]
    cash = float(PLAN_C['initial_amount'])
    holdings = np.zeros(6, dtype=int)
    total_fees = 0.0
    trades, daily = [], []

    def intrinsic(day):
        s = base_p[day]
        put = np.maximum(strike[day] - s, 0.0)
        call = np.maximum(s - strike[day], 0.0)
        return np.where(is_call[day], call, put)

    def nav(day, settled=False):
        if settled:
            return cash
        px = intrinsic(day) if dates[day] in exp_set else close_px[day]
        return cash + float(np.dot(holdings, px) * mult)

    for i, date in enumerate(dates):
        # 1) expiry settlement at intrinsic
        if date in exp_set and holdings.sum() > 0:
            intr = intrinsic(i)
            for j, tic in enumerate(TICS):
                h = int(holdings[j])
                if h <= 0:
                    continue
                price = float(intr[j])
                gross = h * price * mult
                fee = gross * fee_rate
                cash_before = cash
                cash += gross - fee
                holdings[j] = 0
                total_fees += fee
                trades.append(dict(
                    signal_date=date, trade_date=date, ts_code=str(codes[i, j]),
                    tic=tic, side='settle', requested_contracts=h,
                    filled_contracts=h, unfilled_contracts=0, price_type='intrinsic',
                    price_unit=price, multiplier=mult, price_contract=price * mult,
                    gross_amount=gross, fee_rate=fee_rate, fee=fee,
                    cash_before=cash_before, cash_after=cash,
                    holdings_before=h, holdings_after=0,
                    nav_before=nav(i), nav_after=nav(i, settled=True),
                    volume=0.0, participation=0.0, note='expiry_settlement'))

        # 2) rebalance signal at close, fill at next open
        if date in sig_set and i + 1 < n:
            budget = cash / 6.0
            fill_day = i + 1
            for j, tic in enumerate(TICS):
                op = open_px[fill_day, j]
                if not np.isfinite(op) or op <= 0:
                    continue
                qty = int(budget // (op * mult * (1 + fee_rate)))
                if qty <= 0:
                    continue
                gross = qty * op * mult
                fee = gross * fee_rate
                cash_before = cash
                cash -= gross + fee
                holdings[j] += qty
                total_fees += fee
                trades.append(dict(
                    signal_date=date, trade_date=dates[fill_day],
                    ts_code=str(codes[fill_day, j]), tic=tic, side='buy',
                    requested_contracts=qty, filled_contracts=qty,
                    unfilled_contracts=0, price_type='open+raw',
                    price_unit=float(op), multiplier=mult,
                    price_contract=float(op) * mult, gross_amount=gross,
                    fee_rate=fee_rate, fee=fee,
                    cash_before=cash_before, cash_after=cash,
                    holdings_before=int(holdings[j] - qty),
                    holdings_after=int(holdings[j]),
                    nav_before=nav(fill_day), nav_after=nav(fill_day),
                    volume=0.0, participation=0.0, note='equal_weight'))

        # 3) daily NAV
        settled = date in exp_set
        px = intrinsic(i) if settled else close_px[i]
        hv = float(np.dot(holdings, px) * mult)
        cur_nav = cash + hv
        daily.append(dict(
            date=date, cash=cash, holdings_value=hv, nav=cur_nav,
            daily_return=np.nan, cumulative_return=cur_nav / PLAN_C['initial_amount'] - 1.0,
            num_positions=int(np.sum(holdings > 0)),
            total_fees_cum=total_fees))

    daily = pd.DataFrame(daily)
    daily['daily_return'] = daily['nav'].pct_change()
    nav = daily['nav'].astype(float)
    rets = nav.pct_change().dropna()
    tvm = float(nav.iloc[-1] / PLAN_C['initial_amount'])
    mdd = float(max_drawdown(rets))
    sr = float(sharpe_ratio(rets))
    calmar = float(tvm - 1.0) / abs(mdd) if mdd < 0 else np.nan

    trades = pd.DataFrame(trades)
    os.makedirs(OUT_DIR, exist_ok=True)
    trades.to_csv(os.path.join(OUT_DIR, 'trades.csv'), index=False, encoding='utf-8-sig')
    daily.to_csv(os.path.join(OUT_DIR, 'daily.csv'), index=False, encoding='utf-8-sig')
    daily[['date', 'nav']].to_csv(os.path.join(OUT_DIR, 'nav.csv'), index=False, encoding='utf-8-sig')
    metrics = pd.DataFrame([{
        'model': 'equal_weight',
        'tvm': tvm, 'mdd': mdd, 'sharpe': sr, 'calmar': calmar,
        'n_return_obs': int(len(rets)), 'final_nav': float(nav.iloc[-1]),
        'total_fees': float(total_fees),
        'n_trade_rows': int(len(trades)),
        'n_fills': int((trades['side'] == 'buy').sum()),
        'n_settlements': int((trades['side'] == 'settle').sum()),
        'max_holdings': int(trades['holdings_after'].max()) if len(trades) else 0,
        'n_days': int(len(daily)),
    }]).set_index('model')
    metrics.to_csv(os.path.join(OUT_DIR, 'metrics.csv'), encoding='utf-8-sig')
    print(metrics.round(4).to_string())
    print('final nav %.2f, fees %.2f, trades %d' % (nav.iloc[-1], total_fees, len(trades)))
    print('artifacts: %s' % OUT_DIR)


if __name__ == '__main__':
    main()