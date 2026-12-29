# -*- coding: utf-8 -*-
"""Train and evaluate one Appendix H realistic-market run.

One invocation = one (algorithm, seed, spread scenario). Results are written to
``results_appendix_C/<algo>_seed<seed>/`` and the model to
``trained_models_appendix_C/<algo>_seed<seed>/``.

Usage::

    python run_appendix_c.py --algo ppo --seed 42
    python run_appendix_c.py --algo ppo --seed 42 --spread S2_050pct --eval-only
    python run_appendix_c.py --all

``--eval-only`` re-runs the evaluation on a saved model, which is how the
bid-ask spread scenarios are produced without retraining.
"""

import argparse
import os
import time

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from finrl.agents.stablebaselines3.models import DRLAgent

from config import PLAN_C, INDICATORS, PLAN_C_TEST_END, SEEDS, ALGORITHMS
from pipeline import load_full_data, slice_period, WF_TIMESTEPS, MODEL_CLS, MODEL_KWARGS
from env_c import StockTradingEnvPlanC
from evaluate import max_drawdown, sharpe_ratio

TRAIN_START = '2022-01-04'
TRAIN_END_EXCL = '2023-04-01'
TEST_START = '2023-04-03'

RESULT_DIR = 'results_appendix_C'
MODEL_DIR = 'trained_models_appendix_C'


def spread_of(name):
    for tag, abs_v, pct_v in PLAN_C['spreads']:
        if tag == name:
            return abs_v, pct_v
    raise ValueError('unknown spread scenario: %s' % name)


def make_env(df, expiry_dates, spread, algo, seed, record=True):
    abs_v, pct_v = spread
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
        spread_abs=abs_v,
        spread_pct=pct_v,
        algo=algo,
        seed=seed,
        record_ledger=record,
    )


def train(algo, seed, train_df, expiry_dates):
    env_wrap = make_env(train_df, expiry_dates, (0.0, 0.0), algo, seed, record=False)
    env_train, _ = env_wrap.get_sb_env()

    agent = DRLAgent(env=env_train)
    kw = MODEL_KWARGS[algo]
    model = agent.get_model(algo, model_kwargs=kw, seed=seed) if kw is not None \
        else agent.get_model(algo, seed=seed)

    t0 = time.time()
    model.learn(total_timesteps=WF_TIMESTEPS[algo],
                tb_log_name='C_%s_s%d' % (algo, seed))
    dt = time.time() - t0

    out = os.path.join(MODEL_DIR, '%s_seed%d' % (algo, seed))
    os.makedirs(out, exist_ok=True)
    model.save(os.path.join(out, 'agent_%s' % algo))
    print('[Train] %s seed=%d %d steps in %.1f min' % (algo.upper(), seed, WF_TIMESTEPS[algo], dt / 60.0))
    return model


def load_model(algo, seed):
    path = os.path.join(MODEL_DIR, '%s_seed%d' % (algo, seed), 'agent_%s.zip' % algo)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return MODEL_CLS[algo].load(path)


def rollout(model, algo, seed, test_df, expiry_dates, spread):
    env = make_env(test_df, expiry_dates, spread, algo, seed, record=True)
    obs, _ = env.reset()
    actions = []
    done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        actions.append(np.asarray(a, dtype=float).reshape(-1))
        obs, reward, done, trunc, _ = env.step(a)
    return env, np.array(actions)


def metrics_row(name, daily, initial_amount, trades=None):
    nav = daily['nav'].astype(float)
    rets = nav.pct_change().dropna()
    tvm = float(nav.iloc[-1] / initial_amount)
    mdd = float(max_drawdown(rets))
    sr = float(sharpe_ratio(rets))
    calmar = float(tvm - 1.0) / abs(mdd) if mdd < 0 else np.nan
    row = {
        'model': name,
        'tvm': tvm,
        'mdd': mdd,
        'sharpe': sr,
        'calmar': calmar,
        'n_return_obs': int(len(rets)),
        'final_nav': float(nav.iloc[-1]),
        'total_fees': float(daily['total_fees_cum'].iloc[-1]),
        'n_days': int(len(daily)),
    }
    if trades is not None and len(trades):
        filled = trades[trades['filled_contracts'] > 0]
        row.update({
            'n_trade_rows': int(len(trades)),
            'n_fills': int(len(filled)),
            'n_settlements': int((trades['side'] == 'settle').sum()),
            'avg_participation': float(filled['participation'].mean()) if len(filled) else 0.0,
            'max_participation': float(filled['participation'].max()) if len(filled) else 0.0,
            'max_holdings': int(trades['holdings_after'].max()) if len(trades) else 0,
            'total_fees_ledger': float(trades['fee'].sum()),
        })
    return row


def etf_benchmark(test_df, initial_amount):
    dates = sorted(test_df['date'].unique().tolist())
    px = test_df.groupby('date')['base_p'].first().reindex(dates).astype(float)
    nav = px / px.iloc[0] * initial_amount
    return pd.DataFrame({'date': dates, 'nav': nav.values})


def action_summary(actions, hmax):
    a = np.asarray(actions).reshape(len(actions), -1)
    scaled = np.round(np.clip(a, -1, 1) * hmax)
    flat = scaled.reshape(-1)
    return pd.DataFrame([{
        'steps': int(a.shape[0]),
        'zero_share': float(np.mean(flat == 0)),
        'cap_hit_share': float(np.mean(np.abs(flat) >= hmax)),
        'buy_share': float(np.mean(flat > 0)),
        'sell_share': float(np.mean(flat < 0)),
        'distinct_values': int(len(np.unique(flat))),
        'mean_abs_action': float(np.mean(np.abs(flat))),
        'max_abs_action': float(np.max(np.abs(flat))),
    }])


def run_one(algo, seed, spread_name, data, expiry_dates, eval_only=False):
    train_df, test_df = data
    abs_v, pct_v = spread_of(spread_name)
    print('\n' + '=' * 70)
    print('Appendix H run: algo=%s seed=%d spread=%s' % (algo, seed, spread_name))
    print('=' * 70)

    model = load_model(algo, seed) if eval_only else train(algo, seed, train_df, expiry_dates)

    env, actions = rollout(model, algo, seed, test_df, expiry_dates, (abs_v, pct_v))
    trades, daily = env.ledger_frames()

    suffix = '' if spread_name == 'S0_raw' else '_' + spread_name
    out = os.path.join(RESULT_DIR, '%s_seed%d%s' % (algo, seed, suffix))
    os.makedirs(out, exist_ok=True)
    trades.to_csv(os.path.join(out, 'trades.csv'), index=False, encoding='utf-8-sig')
    daily.to_csv(os.path.join(out, 'daily.csv'), index=False, encoding='utf-8-sig')
    daily[['date', 'nav']].to_csv(os.path.join(out, 'nav.csv'), index=False, encoding='utf-8-sig')

    rows = [metrics_row(algo, daily, PLAN_C['initial_amount'], trades)]
    bench = etf_benchmark(test_df, PLAN_C['initial_amount'])
    bench_daily = pd.DataFrame({'nav': bench['nav'].values,
                                'total_fees_cum': 0.0})
    rows.append(metrics_row('buy_hold_etf', bench_daily, PLAN_C['initial_amount']))
    metrics = pd.DataFrame(rows).set_index('model')
    metrics.to_csv(os.path.join(out, 'metrics.csv'), encoding='utf-8-sig')

    asum = action_summary(actions, PLAN_C['hmax_contracts'])
    asum.to_csv(os.path.join(out, 'action_summary.csv'), index=False, encoding='utf-8-sig')

    print(metrics.to_string())
    print(asum.to_string(index=False))
    print('artifacts: %s' % out)
    return metrics, asum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', default='ppo', choices=ALGORITHMS)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--spread', default='S0_raw')
    ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--skip-existing', action='store_true',
                    help='skip a run whose model and metrics already exist')
    args = ap.parse_args()

    df_full, expire_dates, turnover_dates, base_df = load_full_data()
    train_df = slice_period(df_full, TRAIN_START, TRAIN_END_EXCL)
    test_df = slice_period(df_full, TEST_START, PLAN_C_TEST_END)
    print('train %d days (%s ~ %s), test %d days (%s ~ %s)' % (
        train_df['date'].nunique(), train_df['date'].min(), train_df['date'].max(),
        test_df['date'].nunique(), test_df['date'].min(), test_df['date'].max()))

    if args.all:
        suffix = '' if args.spread == 'S0_raw' else '_' + args.spread
        for algo in ALGORITHMS:
            for seed in SEEDS:
                if args.skip_existing and os.path.exists(os.path.join(
                        RESULT_DIR, '%s_seed%d%s' % (algo, seed, suffix), 'metrics.csv')):
                    print('[Skip] %s seed=%d spread=%s (exists)' % (algo, seed, args.spread))
                    continue
                try:
                    run_one(algo, seed, args.spread, (train_df, test_df), expire_dates,
                            eval_only=args.eval_only)
                except Exception as exc:  # keep the batch alive, report at the end
                    print('[FAIL] %s seed=%d: %s' % (algo, seed, exc))
    else:
        run_one(args.algo, args.seed, args.spread, (train_df, test_df), expire_dates,
                eval_only=args.eval_only)


if __name__ == '__main__':
    main()