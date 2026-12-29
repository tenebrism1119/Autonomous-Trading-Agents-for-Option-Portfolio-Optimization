# -*- coding: utf-8 -*-
"""Rebuild the raw Tushare inputs used by the project.

Usage:
    set TUSHARE_TOKEN=your_token
    python data/fetch_tushare.py --start 20220101 --end 20231231

The script writes the same layout expected by config.DATA_ROOT:
    options/daily/<trade_date>.csv
    options/contracts/all_option_contracts.csv
    underlyings/etf/510300.SH.csv
"""
import argparse
import os
import time

import pandas as pd
import tushare as ts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', default='20220101')
    parser.add_argument('--end', default='20231231')
    parser.add_argument('--root', default=os.environ.get('DATA_ROOT', './data/data'))
    args = parser.parse_args()

    token = os.environ.get('TUSHARE_TOKEN')
    if not token:
        raise SystemExit('Set TUSHARE_TOKEN before running this script.')
    pro = ts.pro_api(token)

    daily_dir = os.path.join(args.root, 'options', 'daily')
    contract_dir = os.path.join(args.root, 'options', 'contracts')
    etf_dir = os.path.join(args.root, 'underlyings', 'etf')
    for d in (daily_dir, contract_dir, etf_dir):
        os.makedirs(d, exist_ok=True)

    cal = pro.trade_cal(exchange='SSE', start_date=args.start, end_date=args.end, is_open='1')
    dates = sorted(cal['cal_date'].astype(str).tolist())
    print('trading days:', len(dates))

    for i, d in enumerate(dates, 1):
        path = os.path.join(daily_dir, f'{d}.csv')
        if os.path.exists(path):
            continue
        df = pro.opt_daily(trade_date=d, exchange='SSE')
        df.to_csv(path, index=False, encoding='utf-8-sig')
        if i % 20 == 0:
            print('fetched', i, '/', len(dates), d)
        time.sleep(0.15)

    contracts = pro.opt_basic(exchange='SSE')
    contracts.to_csv(os.path.join(contract_dir, 'all_option_contracts.csv'),
                     index=False, encoding='utf-8-sig')

    etf = pro.fund_daily(ts_code='510300.SH', start_date=args.start, end_date=args.end)
    etf.to_csv(os.path.join(etf_dir, '510300.SH.csv'), index=False, encoding='utf-8-sig')
    print('done')


if __name__ == '__main__':
    main()
