"""Market analyst agent.

Only ever gets the price history up to and including today (the engine
passes a slice), so there is no way for it to look ahead.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class MarketView:
    day: int
    regime: str            # risk_on / neutral / risk_off
    scores: np.ndarray     # momentum score per asset, roughly in [-3, 3]
    vols: np.ndarray       # annualised vol estimate per asset
    notes: dict


def _ann_vol(rets):
    if len(rets) < 5:
        return np.full(rets.shape[1], 0.2)
    return rets.std(axis=0, ddof=1) * np.sqrt(252)


def analyse(history: np.ndarray, uni, day: int) -> MarketView:
    """history: (t, N) prices up to today."""
    rets = history[1:] / history[:-1] - 1
    vol = np.maximum(_ann_vol(rets[-63:]), 0.01)

    lb = min(126, len(history) - 1)
    skip = min(21, lb // 4)
    if lb > skip + 5:
        mom = history[-1 - skip] / history[-1 - lb] - 1
        scores = np.clip(mom / (vol * np.sqrt(lb / 252)), -3, 3)
    else:
        scores = np.zeros(history.shape[1])

    # regime from an equal weight basket of everything that is mostly equity
    eqmask = uni.eq >= 0.99
    basket = (history[:, eqmask] / history[0, eqmask]).mean(axis=1)
    peak = basket[-126:].max()
    dd = basket[-1] / peak - 1
    brets = basket[1:] / basket[:-1] - 1
    short_vol = brets[-21:].std() * np.sqrt(252) if len(brets) >= 21 else 0.15
    long_vol = brets[-252:].std() * np.sqrt(252) if len(brets) >= 63 else short_vol
    trend = basket[-1] / basket[-min(63, len(basket))] - 1
    vr = short_vol / max(long_vol, 1e-6)

    if dd < -0.10 or vr > 1.6:
        regime = "risk_off"
    elif trend > 0.03 and vr < 1.15:
        regime = "risk_on"
    else:
        regime = "neutral"

    return MarketView(day, regime, scores, vol,
                      {"drawdown": round(float(dd), 4), "vol_ratio": round(float(vr), 3),
                       "trend_63d": round(float(trend), 4)})
