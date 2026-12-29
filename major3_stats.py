# -*- coding: utf-8 -*-
"""Major 3 re-analysis: date-level averaging, block bootstrap, Holm correction."""
import os
import numpy as np
import pandas as pd
from scipy import stats

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("EXT_SRC", os.path.join(CODE_DIR, "results_ext_noval"))
OUT = os.environ.get("OUT_DIR", os.path.join(CODE_DIR, "results_major3"))
os.makedirs(OUT, exist_ok=True)

seeds = [42, 123, 456]
frames = []
for s in seeds:
    p = os.path.join(SRC, "run_seed%d" % s, "returns_test.csv")
    d = pd.read_csv(p, index_col=0, parse_dates=True)
    d = d.dropna(subset=["ppo_r"])
    frames.append(d[["ppo_r", "a2c_r", "ddpg_r", "td3_r", "sac_r", "equal_weight_r", "close_r"]])
print("dates per seed:", [len(f) for f in frames])
# align on dates
idx = frames[0].index
for f in frames[1:]:
    idx = idx.intersection(f.index)
idx = idx.sort_values()
frames = [f.loc[idx] for f in frames]
n = len(idx)
print("aligned dates:", n)

comp_names = [("equal_weight_r", "Equal-Weight"), ("close_r", "Buy-and-Hold (ETF)"),
              ("a2c_r", "A2C"), ("ddpg_r", "DDPG"), ("td3_r", "TD3"), ("sac_r", "SAC")]

# date-level mean diff across seeds
diffs = {}
for col, name in comp_names:
    per_seed = np.column_stack([f["ppo_r"].values - f[col].values for f in frames])  # n x 3
    diffs[name] = per_seed.mean(axis=1)

def block_bootstrap(x, block=5, B=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(x)
    nb = int(np.ceil(n / block))
    means = np.empty(B)
    for b in range(B):
        starts = rng.integers(0, n - block + 1, size=nb)
        sample = np.concatenate([x[s:s+block] for s in starts])[:n]
        means[b] = sample.mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    p = min(1.0, max(p, 1.0 / (B + 1)))
    return lo, hi, p

rows = []
for name in [c[1] for c in comp_names]:
    x = diffs[name]
    t, p = stats.ttest_1samp(x, 0.0)
    lo5, hi5, pb5 = block_bootstrap(x, block=5, B=10000, seed=42)
    lo10, hi10, pb10 = block_bootstrap(x, block=10, B=10000, seed=42)
    rows.append(dict(comparison=name, n=n, mean_diff=x.mean(), t_stat=t, p_value=p,
                     boot_lo5=lo5, boot_hi5=hi5, boot_p5=pb5,
                     boot_lo10=lo10, boot_hi10=hi10, boot_p10=pb10))

res = pd.DataFrame(rows)
# Holm adjustment on date-level t-test p
m = len(res)
order = np.argsort(res["p_value"].values)
adj = np.empty(m)
prev = 0.0
for rank, i in enumerate(order):
    val = min(1.0, (m - rank) * res["p_value"].values[i])
    prev = max(prev, val)
    adj[i] = prev
res["p_holm"] = adj
res["sig_holm"] = np.where(res["p_holm"] < 0.01, "***", np.where(res["p_holm"] < 0.05, "**", ""))
res.to_csv(os.path.join(OUT, "major3_date_level_stats.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 240)
print(res.round(6).to_string(index=False))
print("\nsaved", os.path.join(OUT, "major3_date_level_stats.csv"))
