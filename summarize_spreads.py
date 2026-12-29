# -*- coding: utf-8 -*-
"""Aggregate the Appendix H bid-ask spread scenarios.

S0_raw      : no spread (reported in the baseline table)
S1_tick     : half-spread = 1 tick (0.0001 CNY per ETF unit)
S2_050pct   : half-spread = 0.5% of the open price
S3_100pct   : half-spread = 1.0% of the open price

All spread runs are evaluation-only replays of the trained S0 models (no
retraining), so differences isolate the trading-cost effect.
"""

import os

import numpy as np
import pandas as pd

from config import ALGORITHMS, SEEDS

RESULT_DIR = 'results_appendix_C'
OUT_DIR = os.path.join(RESULT_DIR, '_spread_summary')
SPREADS = [
    ('S0_raw', 'No spread'),
    ('S1_tick', 'Half-spread 1 tick'),
    ('S2_050pct', 'Half-spread 0.5%'),
    ('S3_100pct', 'Half-spread 1.0%'),
]


def path_for(algo, seed, spread):
    suffix = '' if spread == 'S0_raw' else '_' + spread
    return os.path.join(RESULT_DIR, '%s_seed%d%s' % (algo, seed, suffix), 'metrics.csv')


def main():
    rows = []
    for spread, label in SPREADS:
        for algo in ALGORITHMS:
            for seed in SEEDS:
                p = path_for(algo, seed, spread)
                if not os.path.exists(p):
                    print('[missing]', p)
                    continue
                m = pd.read_csv(p, index_col=0).loc[algo]
                rows.append({
                    'spread': spread, 'spread_label': label,
                    'algo': algo, 'seed': seed,
                    'tvm': float(m['tvm']), 'sharpe': float(m['sharpe']),
                    'mdd': float(m['mdd']), 'calmar': float(m['calmar']),
                    'final_nav': float(m['final_nav']),
                    'total_fees': float(m['total_fees']),
                    'n_fills': int(m['n_fills']),
                    'n_settlements': int(m['n_settlements']),
                    'avg_participation': float(m['avg_participation']),
                    'max_participation': float(m['max_participation']),
                })
    runs = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    runs.to_csv(os.path.join(OUT_DIR, 'summary_by_run_spread.csv'), index=False, encoding='utf-8-sig')

    agg = runs.groupby(['spread', 'spread_label', 'algo']).agg(
        tvm_mean=('tvm', 'mean'), tvm_std=('tvm', 'std'),
        sharpe_mean=('sharpe', 'mean'), sharpe_std=('sharpe', 'std'),
        mdd_mean=('mdd', 'mean'), mdd_std=('mdd', 'std'),
        calmar_mean=('calmar', 'mean'),
        fees_mean=('total_fees', 'mean'),
    ).reset_index()

    # add change vs S0
    base = agg[agg['spread'] == 'S0_raw'].set_index('algo')
    agg['tvm_change_pct'] = agg.apply(
        lambda r: (r['tvm_mean'] / base.loc[r['algo'], 'tvm_mean'] - 1.0) * 100.0, axis=1)
    agg['sharpe_change'] = agg.apply(
        lambda r: r['sharpe_mean'] - base.loc[r['algo'], 'sharpe_mean'], axis=1)
    agg['mdd_change_pp'] = agg.apply(
        lambda r: (r['mdd_mean'] - base.loc[r['algo'], 'mdd_mean']) * 100.0, axis=1)
    agg.to_csv(os.path.join(OUT_DIR, 'summary_by_algo_spread.csv'), index=False, encoding='utf-8-sig')

    # rank within each spread
    agg['rank'] = agg.groupby('spread')['tvm_mean'].rank(ascending=False).astype(int)
    agg.to_csv(os.path.join(OUT_DIR, 'summary_by_algo_spread.csv'), index=False, encoding='utf-8-sig')

    pd.set_option('display.width', 220)
    print('\n=== by algo and spread ===')
    print(agg[['spread', 'algo', 'rank', 'tvm_mean', 'tvm_std', 'sharpe_mean', 'mdd_mean',
               'tvm_change_pct', 'sharpe_change', 'mdd_change_pp']].round(4).to_string(index=False))
    print('\n=== PPO vs SAC by spread ===')
    print(agg[agg['algo'].isin(['ppo', 'sac'])][['spread', 'algo', 'tvm_mean', 'sharpe_mean', 'mdd_mean']]
          .round(4).to_string(index=False))
    print('\nartifacts:', OUT_DIR)


if __name__ == '__main__':
    main()