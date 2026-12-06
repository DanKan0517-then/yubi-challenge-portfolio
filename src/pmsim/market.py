"""Synthetic market generator + CSV loader.

Prices come from a one-factor model with a hidden regime (bull / normal /
bear / crash) that switches as a Markov chain, fat tailed shocks, and some
injected events: rating downgrades/upgrades and trading halts. Everything is
driven by the seed, so a run is reproducible but every seed is a different
market.
"""
import csv
import json
from datetime import date, timedelta

import numpy as np

from .models import Asset, MarketData

TRADING_DAYS = 252

# annual drift / vol by asset rating
DRIFT = {1: 0.062, 2: 0.072, 3: 0.11, 4: 0.13, 5: 0.15}
VOL = {1: 0.008, 2: 0.045, 3: 0.16, 4: 0.24, 5: 0.36}

# market factor per regime: daily mean, daily vol
REGIMES = {
    "bull": (0.0009, 0.008),
    "normal": (0.0003, 0.010),
    "bear": (-0.0008, 0.016),
    "crash": (-0.0040, 0.032),
}
REGIME_NAMES = list(REGIMES)
TRANSITION = np.array([
    [0.990, 0.008, 0.002, 0.000],
    [0.006, 0.988, 0.005, 0.001],
    [0.003, 0.012, 0.980, 0.005],
    [0.000, 0.030, 0.050, 0.920],
])


def load_assets(path):
    with open(path) as f:
        raw = json.load(f)
    return [Asset(a["id"], a["name"], a["kind"], a["sector"], int(a["risk"]),
                  float(a["equity_frac"]), tuple(a.get("tags", []))) for a in raw]


def _dates(n, first=date(2023, 1, 2)):
    out, d = [], first
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def generate(assets, seed=7, sim_days=504, history_days=252, stress=False):
    rng = np.random.default_rng(seed)
    T, N = history_days + sim_days, len(assets)

    # regime path
    state = 1
    regime = np.empty(T, dtype=int)
    trans = TRANSITION.copy()
    if stress:
        # make bad regimes stickier and more likely
        trans = np.array([
            [0.970, 0.015, 0.012, 0.003],
            [0.006, 0.960, 0.026, 0.008],
            [0.002, 0.010, 0.975, 0.013],
            [0.000, 0.020, 0.040, 0.940],
        ])
    for t in range(T):
        regime[t] = state
        state = rng.choice(4, p=trans[state])
    mu_m = np.array([REGIMES[REGIME_NAMES[r]][0] for r in regime])
    sd_m = np.array([REGIMES[REGIME_NAMES[r]][1] for r in regime])
    mkt = mu_m + sd_m * rng.standard_t(5, T) / np.sqrt(5 / 3)

    rets = np.empty((T, N))
    base_sd = REGIMES["normal"][1]
    for j, a in enumerate(assets):
        sig = VOL[a.risk] / np.sqrt(TRADING_DAYS)
        mu = DRIFT[a.risk] / TRADING_DAYS
        if a.kind == "liquid":
            rets[:, j] = mu + sig * rng.standard_normal(T)
            continue
        if a.kind == "gold":
            beta = -0.15 * sig / base_sd
        elif a.kind == "bond":
            beta = -0.05 * sig / base_sd
        else:
            beta = 0.75 * a.equity_frac * sig / base_sd
        idio = sig * np.sqrt(max(0.1, 1 - (0.75 * a.equity_frac) ** 2))
        shock = rng.standard_t(5, T) / np.sqrt(5 / 3)
        # beta*mkt already carries the regime drift, so only add the asset's own premium on top
        rets[:, j] = mu - beta * REGIMES["normal"][0] + beta * mkt + idio * shock

    risk = np.tile(np.array([a.risk for a in assets]), (T, 1))
    halted = np.zeros((T, N), dtype=bool)
    events = []
    tradable = [j for j, a in enumerate(assets) if a.kind != "liquid"]
    stocks = [j for j, a in enumerate(assets) if a.kind == "stock"]

    # keep events away from the very start/end; works for short runs too
    pad = max(1, min(40, sim_days // 4))
    n_rating = 6 if stress else 4
    for j in rng.choice(tradable, size=n_rating, replace=False):
        t0 = int(rng.integers(history_days + pad, T - pad))
        old = int(risk[t0, j])
        new = int(np.clip(old + (1 if rng.random() < 0.75 else -1), 1, 5))
        if new == old:
            continue
        risk[t0:, j] = new
        events.append({"day": t0 - history_days, "type": "rating", "asset": assets[j].id,
                       "from": old, "to": new})
        if new > old:
            rets[t0, j] -= 0.06  # downgrades usually come with a gap down

    n_halt = 5 if stress else 3
    for j in rng.choice(stocks, size=min(n_halt, len(stocks)), replace=False):
        t0 = int(rng.integers(history_days + pad // 2, T - pad))
        length = int(rng.integers(3, 11))
        gap = rets[t0:t0 + length, j].sum()
        rets[t0:t0 + length, j] = 0.0
        halted[t0:t0 + length, j] = True
        rets[min(t0 + length, T - 1), j] += gap - 0.04
        events.append({"day": t0 - history_days, "type": "halt", "asset": assets[j].id,
                       "days": length})

    rets = np.clip(rets, -0.5, 0.5)
    prices = 100.0 * np.exp(np.cumsum(np.log1p(rets), axis=0))
    events.sort(key=lambda e: e["day"])
    return MarketData(_dates(T), assets, prices, halted, risk, history_days, events)


def load_prices_csv(path, assets, history_days=252):
    """CSV with a date column then one column per asset id. Rows before
    history_days are used as analyst history only."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    dates = [r["date"] for r in rows]
    prices = np.array([[float(r[a.id]) for a in assets] for r in rows])
    if np.any(~np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("prices must be finite and positive")
    T = len(rows)
    if T <= history_days + 21:
        raise ValueError("not enough rows for history + simulation")
    risk = np.tile(np.array([a.risk for a in assets]), (T, 1))
    halted = np.zeros((T, len(assets)), dtype=bool)
    return MarketData(dates, assets, prices, halted, risk, history_days, [])
