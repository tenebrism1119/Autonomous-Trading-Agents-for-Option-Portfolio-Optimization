# -*- coding: utf-8 -*-
"""Aggregate the Appendix H runs into appendix tables.

Reads ``results_appendix_C/<algo>_seed<seed>/metrics.csv`` for every run and
writes:

* ``summary_by_run.csv``  - one row per (algo, seed)
* ``summary_by_algo.csv`` - mean and std across seeds, plus the ETF benchmark
"""

import glob
import os

import numpy as np
import pandas as pd

from config import ALGORITHMS, SEEDS

RESULT_DIR = 'results_appendix_C'
OUT_DIR = os.path.join(RESULT_DIR, '_summary')


def main():
    rows = []
    bench = None
    for algo in ALGORITHMS:
        for seed in SEEDS:
            path = os.path.join(RESULT_DIR, '%s_seed%d' % (algo, seed), 'metrics.csv')
            if not os.path.exists(path):
                print('[missing] %s seed=%d' % (algo, seed))
                continue
            m = pd.read_csv(path, index_col=0)
            if algo in m.index:
                r = m.loc[algo].to_dict()
                r['algo'] = algo
                r['seed'] = seed
                rows.append(r)
            if bench is None and 'buy_hold_etf' in m.index:
                bench = m.loc['buy_hold_etf'].to_dict()

    if not rows:
        print('no metrics found')
        return

    runs = pd.DataFrame(rows)
    cols = ['algo', 'seed', 'tvm', 'sharpe', 'mdd', 'calmar', 'final_nav', 'total_fees',
            'n_fills', 'n_settlements', 'avg_participation', 'max_participation',
            'max_holdings', 'n_return_obs']
    cols = [c for c in cols if c in runs.columns]
    runs = runs[cols].sort_values(['algo', 'seed']).reset_index(drop=True)

    agg = runs.groupby('algo').agg(
        tvm_mean=('tvm', 'mean'), tvm_std=('tvm', 'std'),
        sharpe_mean=('sharpe', 'mean'), sharpe_std=('sharpe', 'std'),
        mdd_mean=('mdd', 'mean'), mdd_std=('mdd', 'std'),
        calmar_mean=('calmar', 'mean'), calmar_std=('calmar', 'std'),
        fees_mean=('total_fees', 'mean'),
        fills_mean=('n_fills', 'mean'),
        participation_mean=('avg_participation', 'mean'),
    ).reset_index()

    if bench is not None:
        b = {'algo': 'buy_hold_etf', 'tvm_mean': bench.get('tvm'), 'tvm_std': np.nan,
             'sharpe_mean': bench.get('sharpe'), 'sharpe_std': np.nan,
             'mdd_mean': bench.get('mdd'), 'mdd_std': np.nan,
             'calmar_mean': bench.get('calmar'), 'calmar_std': np.nan,
             'fees_mean': 0.0, 'fills_mean': 0, 'participation_mean': np.nan}
        agg = pd.concat([agg, pd.DataFrame([b])], ignore_index=True)

    agg = agg.sort_values('tvm_mean', ascending=False).reset_index(drop=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    runs.to_csv(os.path.join(OUT_DIR, 'summary_by_run.csv'), index=False, encoding='utf-8-sig')
    agg.to_csv(os.path.join(OUT_DIR, 'summary_by_algo.csv'), index=False, encoding='utf-8-sig')

    pd.set_option('display.width', 200)
    print('\n=== by run ===')
    print(runs.round(4).to_string(index=False))
    print('\n=== by algo (mean over %d seeds) ===' % len(SEEDS))
    print(agg.round(4).to_string(index=False))
    print('\nartifacts: %s' % OUT_DIR)


if __name__ == '__main__':
    main()