"""Portfolio limit measurement.

Every limit is turned into an "excess" number: how far over the limit the
portfolio is (0 = fine). The compliance gate compares excess before and after
a batch of trades, so a trade can never create or worsen a breach.
"""
import numpy as np

from .models import Universe, Mandate

EPS = 1e-9


def weights(units, cash, prices):
    vals = units * prices
    total = cash + vals.sum()
    if total <= 0:
        return np.zeros_like(vals), 0.0, total
    return vals / total, cash / total, total


def excess(units, cash, prices, uni: Universe, m: Mandate, risk_today):
    w, wc, total = weights(units, cash, prices)
    out = {}

    neg = float(np.clip(-units, 0, None) @ prices) + max(0.0, -cash)
    out["negative"] = neg / max(abs(total), 1.0)

    over = np.clip(w - uni.caps(m), 0, None)
    for i in np.nonzero(over > EPS)[0]:
        out[f"pos:{uni.ids[i]}"] = float(over[i])

    sw = uni.sector_matrix @ w
    for k in np.nonzero(sw > m.max_sector + EPS)[0]:
        out[f"sector:{uni.capped_sectors[k]}"] = float(sw[k] - m.max_sector)

    eq = float(w @ uni.eq)
    out["equity"] = max(0.0, eq - m.max_equity)
    out["cash"] = max(0.0, m.min_cash - wc)

    banned = uni.banned(m, risk_today)
    out["unsuitable"] = float(np.clip(w[banned], 0, None).sum())
    return out


def breaches(ex, tol=1e-7):
    return {k: v for k, v in ex.items() if v > tol}
