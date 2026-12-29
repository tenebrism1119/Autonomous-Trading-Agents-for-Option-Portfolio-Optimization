# -*- coding: utf-8 -*-
"""Environment for Appendix H (realistic-market supplement).

This module is separate from ``trading_env.py``. The main experiment keeps
using ``StockTradingEnv`` unchanged; Appendix H uses ``StockTradingEnvPlanC``.

Differences from the main environment (all deliberate, see
``docs/appendix_protocol.md``):

1. Contract multiplier 10,000. Premium is quoted per ETF unit; one contract is
   10,000 units, so contract value = premium x 10,000.
2. Initial capital 600,000 CNY, whole contracts only, position cap 480
   contracts per series, daily net trade in [-30, +30] contracts.
3. Execution lag: the policy observes the state at date ``t`` close and the
   order fills at date ``t+1`` open. The main environment fills at ``t`` close.
4. Expiry settlement: positions still held at the expiry close are cash
   settled at intrinsic value ``max(K - S_T, 0)`` for puts and
   ``max(S_T - K, 0)`` for calls. No order is submitted at the expiry close.
   The main environment instead forced a sale at the expiry close.
5. Scale-free state: cash is divided by the initial capital and holdings are
   divided by the position cap, so the observation scale does not change with
   capital. Reward is ``dNAV / V0``.
6. A trade-level and a daily ledger are recorded for every run.

State layout (67 dims)::

    [cash / V0, close(b1,b2,b3,s1,s2,s3), holdings / 480 (same order),
     indicator_1(b1..s3), ..., indicator_9(b1..s3)]
"""

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding
from stable_baselines3.common.vec_env import DummyVecEnv

TICS = ['b1', 'b2', 'b3', 's1', 's2', 's3']


class StockTradingEnvPlanC(gym.Env):
    """Option portfolio environment with realistic contract accounting."""

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        stock_dim: int = 6,
        multiplier: int = 10000,
        initial_amount: float = 600000,
        hmax_contracts: int = 30,
        max_position_contracts: int = 480,
        buy_cost_pct=None,
        sell_cost_pct=None,
        reward_scaling: float = 1.0,
        state_space: int = 67,
        action_space: int = 6,
        tech_indicator_list=None,
        expiry_dates=None,
        spread_abs: float = 0.0,
        spread_pct: float = 0.0,
        algo: str = '',
        seed: int = 0,
        day: int = 0,
        initial: bool = True,
        previous_state=None,
        record_ledger: bool = True,
    ):
        self.df = df
        self.stock_dim = stock_dim
        self.multiplier = int(multiplier)
        self.initial_amount = float(initial_amount)
        self.hmax_contracts = int(hmax_contracts)
        self.max_position_contracts = int(max_position_contracts)
        self.buy_cost_pct = buy_cost_pct if buy_cost_pct is not None else [0.0001] * stock_dim
        self.sell_cost_pct = sell_cost_pct if sell_cost_pct is not None else [0.0001] * stock_dim
        self.reward_scaling = float(reward_scaling)
        self.state_space = int(state_space)
        self.action_space_dim = int(action_space)
        self.tech_indicator_list = tech_indicator_list if tech_indicator_list is not None else []
        self.spread_abs = float(spread_abs)
        self.spread_pct = float(spread_pct)
        self.algo = algo
        self.seed_value = seed
        self.record_ledger = bool(record_ledger)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.action_space_dim,))
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_space,), dtype=np.float64
        )

        self._prepare_arrays()
        self.expiry_set = set(str(d) for d in (expiry_dates or []))

        self.day = int(day)
        self.initial = initial
        self.previous_state = previous_state
        self.terminal = False
        self.episode = 0

        if self.initial:
            self.cash = self.initial_amount
            self.holdings = np.zeros(self.stock_dim, dtype=int)
        else:
            self.cash = float(self.previous_state[0] * self.initial_amount)
            self.holdings = np.round(
                np.array(self.previous_state[1 + self.stock_dim: 1 + 2 * self.stock_dim]) * self.max_position_contracts
            ).astype(int)

        self.nav_history = [self._nav(self.day)]
        self.asset_memory = [self.nav_history[0]]
        self.rewards_memory = []
        self.actions_memory = []
        self.holdings_memory = []
        self.date_memory = [self.dates[self.day]]
        self.trade_log = []
        self.daily_log = []
        self.total_fees = 0.0
        self.total_settlements = 0
        self._record_daily(0.0)
        self._seed()

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------
    def _prepare_arrays(self):
        d = self.df.copy()
        d['_day'] = d.index
        d = d.sort_values(['_day', 'tic'])

        counts = d.groupby('_day').size()
        if not (counts == self.stock_dim).all():
            raise ValueError('every day must contain exactly %d rows' % self.stock_dim)

        self.dates = np.array(d.groupby('_day')['date'].first().tolist())
        self.n_days = len(self.dates)

        def _mat(col):
            m = d.pivot(index='_day', columns='tic', values=col).reindex(columns=TICS)
            return m.values.astype(float)

        self.open_px = _mat('open')
        self.close_px = _mat('close')
        self.volume = _mat('volume')
        self.money = _mat('money')
        self.base_p = _mat('base_p')[:, 0]
        self.strike = _mat('exercise_price')
        type_m = d.pivot(index='_day', columns='tic', values='contract_type').reindex(columns=TICS)
        self.is_call = (type_m.values == 'CO')
        code_m = d.pivot(index='_day', columns='tic', values='code').reindex(columns=TICS)
        self.codes = code_m.values
        if 'turbulence' in d.columns:
            self.turbulence = _mat('turbulence')[:, 0]
        else:
            self.turbulence = np.zeros(self.n_days)

        self.indicators = []
        for tech in self.tech_indicator_list:
            self.indicators.append(_mat(tech))
        if self.indicators:
            self.indicator_block = np.stack(self.indicators, axis=1)  # (n_days, n_tech, 6)
        else:
            self.indicator_block = np.zeros((self.n_days, 0, self.stock_dim))

    # ------------------------------------------------------------------
    # Valuation helpers
    # ------------------------------------------------------------------
    def _is_expiry(self, day):
        return str(self.dates[day]) in self.expiry_set

    def _intrinsic(self, day):
        s = float(self.base_p[day])
        k = self.strike[day]
        put = np.maximum(k - s, 0.0)
        call = np.maximum(s - k, 0.0)
        return np.where(self.is_call[day], call, put)

    def _mark_prices(self, day):
        if self._is_expiry(day):
            return self._intrinsic(day)
        return self.close_px[day]

    def _nav(self, day):
        px = self._mark_prices(day)
        return float(self.cash + np.dot(self.holdings, px) * self.multiplier)

    def _holdings_value(self, day):
        return float(np.dot(self.holdings, self._mark_prices(day)) * self.multiplier)

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    def _get_state(self):
        day = self.day
        ind = self.indicator_block[day].reshape(-1).tolist() if self.indicator_block.size else []
        return (
            [self.cash / self.initial_amount]
            + self.close_px[day].tolist()
            + (self.holdings / float(self.max_position_contracts)).tolist()
            + ind
        )

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def _fill_price(self, open_px, side):
        half = self.spread_abs + self.spread_pct * float(open_px)
        if side == 'buy':
            return float(open_px) + half
        return max(float(open_px) - half, 0.0)

    def _price_type(self, side):
        if self.spread_abs > 0 and self.spread_pct == 0:
            tag = 'tick'
        elif self.spread_pct > 0:
            tag = 'pct%.2f' % self.spread_pct
        else:
            tag = 'raw'
        return 'open+%s' % tag

    def _trade_row(self, **kw):
        row = {
            'signal_date': None, 'trade_date': None, 'algo': self.algo,
            'seed': self.seed_value, 'ts_code': None, 'tic': None, 'side': None,
            'requested_contracts': 0, 'filled_contracts': 0, 'unfilled_contracts': 0,
            'price_type': None, 'price_unit': 0.0, 'multiplier': self.multiplier,
            'price_contract': 0.0, 'gross_amount': 0.0, 'fee_rate': 0.0, 'fee': 0.0,
            'cash_before': 0.0, 'cash_after': 0.0,
            'holdings_before': 0, 'holdings_after': 0,
            'nav_before': 0.0, 'nav_after': 0.0,
            'volume': 0.0, 'participation': 0.0, 'note': '',
        }
        row.update(kw)
        return row

    def _execute(self, day, req):
        """Fill ``req`` at day+1 open. Sells first, then buys."""
        fill_day = day + 1
        rows = []
        sig_date = str(self.dates[day])
        trade_date = str(self.dates[fill_day])

        for side in ('sell', 'buy'):
            for i in range(self.stock_dim):
                q = int(req[i])
                if side == 'sell' and q >= 0:
                    continue
                if side == 'buy' and q <= 0:
                    continue
                requested = abs(q)
                op = self.open_px[fill_day, i]
                vol = self.volume[fill_day, i]
                before_cash = self.cash
                before_h = int(self.holdings[i])
                nav_before = self._nav(day)

                base = dict(
                    signal_date=sig_date, trade_date=trade_date,
                    ts_code=str(self.codes[fill_day, i]), tic=TICS[i], side=side,
                    requested_contracts=requested,
                    cash_before=before_cash, holdings_before=before_h,
                    nav_before=nav_before, volume=float(vol) if np.isfinite(vol) else 0.0,
                )

                if not np.isfinite(op) or op <= 0:
                    rows.append(self._trade_row(
                        **base, unfilled_contracts=requested,
                        price_type='unavailable', note='no_open_price',
                        cash_after=before_cash, holdings_after=before_h,
                        nav_after=nav_before))
                    continue
                if not np.isfinite(vol) or vol <= 0:
                    rows.append(self._trade_row(
                        **base, unfilled_contracts=requested,
                        price_type='unavailable', note='zero_volume',
                        cash_after=before_cash, holdings_after=before_h,
                        nav_after=nav_before))
                    continue

                price = self._fill_price(op, side)
                ptype = self._price_type(side)

                if side == 'sell':
                    filled = min(requested, before_h)
                    note = '' if filled == requested else 'capped_by_holdings'
                else:
                    denom = price * self.multiplier * (1 + self.buy_cost_pct[i])
                    afford = int(self.cash // denom) if denom > 0 else 0
                    room = self.max_position_contracts - before_h
                    filled = min(requested, afford, room)
                    if filled < requested:
                        note = 'capped_by_cash' if afford < min(requested, room) else 'capped_by_position_limit'
                    else:
                        note = ''

                if filled <= 0:
                    rows.append(self._trade_row(
                        **base, unfilled_contracts=requested, price_type=ptype,
                        price_unit=price, price_contract=price * self.multiplier,
                        note=note or 'zero_fill',
                        cash_after=before_cash, holdings_after=before_h,
                        nav_after=nav_before))
                    continue

                gross = filled * price * self.multiplier
                rate = self.sell_cost_pct[i] if side == 'sell' else self.buy_cost_pct[i]
                fee = gross * rate
                if side == 'sell':
                    self.cash += gross - fee
                    self.holdings[i] -= filled
                else:
                    self.cash -= gross + fee
                    self.holdings[i] += filled
                self.total_fees += fee

                rows.append(self._trade_row(
                    **base, filled_contracts=filled,
                    unfilled_contracts=requested - filled,
                    price_type=ptype, price_unit=price,
                    price_contract=price * self.multiplier,
                    gross_amount=gross, fee_rate=rate, fee=fee,
                    cash_after=self.cash, holdings_after=int(self.holdings[i]),
                    nav_after=self._nav(fill_day),
                    participation=(filled / float(vol)) if vol > 0 else 0.0,
                    note=note))
        return rows

    def _settle(self, day):
        """Cash-settle positions held at the expiry close at intrinsic value."""
        intr = self._intrinsic(day)
        date = str(self.dates[day])
        rows = []
        for i in range(self.stock_dim):
            h = int(self.holdings[i])
            if h <= 0:
                continue
            price = float(intr[i])
            gross = h * price * self.multiplier
            rate = self.sell_cost_pct[i]
            fee = gross * rate
            before_cash = self.cash
            nav_before = self._nav(day)
            self.cash += gross - fee
            self.holdings[i] = 0
            self.total_fees += fee
            self.total_settlements += 1
            rows.append(self._trade_row(
                signal_date=date, trade_date=date,
                ts_code=str(self.codes[day, i]), tic=TICS[i], side='settle',
                requested_contracts=h, filled_contracts=h, unfilled_contracts=0,
                price_type='intrinsic', price_unit=price,
                price_contract=price * self.multiplier, gross_amount=gross,
                fee_rate=rate, fee=fee,
                cash_before=before_cash, cash_after=self.cash,
                holdings_before=h, holdings_after=0,
                nav_before=nav_before, nav_after=self._nav(day),
                volume=0.0, participation=0.0,
                note='expiry_settlement S_T=%.4f' % float(self.base_p[day])))
        return rows

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def step(self, actions):
        if self.day >= self.n_days - 1:
            self.terminal = True
            return self._get_state(), 0.0, True, False, {}

        day = self.day
        nav_begin = self._nav(day)

        raw = np.asarray(actions, dtype=float).reshape(-1)[: self.stock_dim]
        req = np.round(np.clip(raw, -1.0, 1.0) * self.hmax_contracts).astype(int)
        req = np.clip(req, -self.hmax_contracts, self.hmax_contracts)

        if self._is_expiry(day):
            req = np.zeros(self.stock_dim, dtype=int)

        if not self._is_expiry(day):
            rows = self._execute(day, req)
            if self.record_ledger:
                self.trade_log.extend(rows)
        else:
            rows = self._settle(day)
            if self.record_ledger:
                self.trade_log.extend(rows)

        self.actions_memory.append(req.copy())
        self.holdings_memory.append(self.holdings.copy())

        self.day += 1
        nav_end = self._nav(self.day)
        reward = (nav_end - nav_begin) / self.initial_amount * self.reward_scaling

        self.nav_history.append(nav_end)
        self.asset_memory.append(nav_end)
        self.rewards_memory.append(reward)
        self.date_memory.append(self.dates[self.day])
        self._record_daily(reward)

        self.terminal = self.day >= self.n_days - 1
        return self._get_state(), float(reward), bool(self.terminal), False, {}

    def _record_daily(self, reward):
        if not self.record_ledger:
            return
        nav = self.nav_history[-1]
        prev = self.nav_history[-2] if len(self.nav_history) > 1 else nav
        daily_ret = (nav / prev - 1.0) if prev > 0 else 0.0
        self.daily_log.append({
            'date': str(self.dates[self.day]),
            'cash': float(self.cash),
            'holdings_value': self._holdings_value(self.day),
            'nav': float(nav),
            'daily_return': float(daily_ret),
            'cumulative_return': float(nav / self.initial_amount - 1.0),
            'turbulence': float(self.turbulence[self.day]),
            'num_positions': int(np.sum(self.holdings > 0)),
            'total_fees_cum': float(self.total_fees),
            'reward': float(reward),
        })

    def reset(self, *, seed=None, options=None):
        self.day = 0
        self.cash = self.initial_amount
        self.holdings = np.zeros(self.stock_dim, dtype=int)
        self.terminal = False
        self.total_fees = 0.0
        self.total_settlements = 0
        self.nav_history = [self.initial_amount]
        self.asset_memory = [self.initial_amount]
        self.rewards_memory = []
        self.actions_memory = []
        self.holdings_memory = []
        self.date_memory = [self.dates[0]]
        self.trade_log = []
        self.daily_log = []
        self.episode += 1
        self._record_daily(0.0)
        return self._get_state(), {}

    def render(self, mode='human', close=False):
        return self._get_state()

    # ------------------------------------------------------------------
    # Output helpers (kept compatible with the main pipeline)
    # ------------------------------------------------------------------
    def save_asset_memory(self):
        return pd.DataFrame({'date': self.date_memory, 'account_value': self.asset_memory})

    def save_action_memory(self):
        df = pd.DataFrame(self.actions_memory, columns=TICS)
        df.insert(0, 'date', list(self.date_memory[:-1]))
        return df.set_index('date')

    def save_holdings_memory(self):
        df = pd.DataFrame(self.holdings_memory, columns=TICS)
        df.insert(0, 'date', list(self.date_memory[1:]))
        return df.set_index('date')

    def ledger_frames(self):
        trades = pd.DataFrame(self.trade_log)
        daily = pd.DataFrame(self.daily_log)
        return trades, daily

    def _seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def get_sb_env(self):
        e = DummyVecEnv([lambda: self])
        obs = e.reset()
        return e, obs