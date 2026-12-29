# -*- coding: utf-8 -*-
"""Redraw the Appendix H three-seed mean NAV figure from archived results."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results_appendix_C')
ETF = os.path.join(ROOT, 'data', 'etf_510300_2022_2023.csv')
OUT = os.path.join(ROOT, 'figures', 'fig_appendix_C_nav.png')

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix',
    'font.size': 11,
    'axes.linewidth': 1.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'legend.frameon': False,
    'savefig.dpi': 300,
})

seeds = [42, 123, 456]
algos = ['a2c', 'ddpg', 'ppo', 'td3', 'sac']
series = {}
dates = None
for a in algos:
    arrs = []
    for s in seeds:
        df = pd.read_csv(os.path.join(RES, f'{a}_seed{s}', 'nav.csv'))
        if dates is None:
            dates = df['date'].tolist()
        arrs.append(df['nav'].values.astype(float))
    series[a] = np.mean(arrs, axis=0)

ew = pd.read_csv(os.path.join(RES, '_benchmarks', 'equal_weight', 'nav.csv'))
series['equal_weight'] = ew['nav'].values.astype(float)

etf = pd.read_csv(ETF, encoding='utf-8-sig')
etf['date'] = pd.to_datetime(etf['date'].astype(str)).dt.strftime('%Y-%m-%d')
etf = etf.sort_values('date')
etf = etf[(etf['date'] >= '2023-04-03') & (etf['date'] <= '2023-12-29')].reset_index(drop=True)
assert len(etf) == len(dates), (len(etf), len(dates))
series['base'] = 600000.0 * etf['close'].values.astype(float) / float(etf['close'].iloc[0])

order = ['base', 'equal_weight', 'a2c', 'ddpg', 'ppo', 'td3', 'sac']
style = {
    'base': dict(color='#7f7f7f', ls=(0, (4, 3)), lw=1.4, label='Buy-and-hold ETF'),
    'equal_weight': dict(color='#000000', ls=(0, (1, 1.6)), lw=1.6, label='Equal-weight option portfolio'),
    'a2c': dict(color='#1f77b4', ls='-', lw=1.3, label='A2C'),
    'ddpg': dict(color='#ff7f0e', ls='-', lw=1.3, label='DDPG'),
    'ppo': dict(color='#d62728', ls='-', lw=3.0, label='PPO'),
    'td3': dict(color='#2ca02c', ls='-', lw=1.3, label='TD3'),
    'sac': dict(color='#9467bd', ls='-', lw=1.3, label='SAC'),
}

fig, ax = plt.subplots(figsize=(10, 4.75))
for n in order:
    st = dict(style[n])
    lab = st.pop('label')
    ax.plot(series[n], label=lab, **st)
ax.set_ylabel('Portfolio value (CNY)')
ax.set_xlabel('Trading day')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=4,
          fontsize=10.5, handlelength=2.2, columnspacing=1.4)
fig.tight_layout()
fig.savefig(OUT, bbox_inches='tight')
plt.close(fig)
print('saved', OUT)
