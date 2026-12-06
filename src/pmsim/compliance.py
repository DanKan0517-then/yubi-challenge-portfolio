"""Deterministic compliance gate.

Nothing an agent proposes reaches the executor without passing review().
Rules are checked in two layers:

1. order level  - no trading halted assets, no buying banned assets,
                  no selling more than held, no overdraft, finite numbers only
2. portfolio    - the post-trade portfolio must not create a new limit breach
                  or make an existing one worse (existing ones come from
                  market drift, rating changes or frozen positions)
"""
from dataclasses import dataclass, field

import numpy as np

from .limits import excess, EPS
from .models import Holdings, Universe, Mandate


@dataclass
class Decision:
    approved: bool
    reasons: list = field(default_factory=list)
    post: Holdings = None
    cost: float = 0.0


def trade_cost(orders, prices, cost_bps):
    return float(np.abs(orders * prices).sum() * cost_bps / 1e4)


def review(h: Holdings, orders, prices, halted, risk_today, uni: Universe, m: Mandate,
           cost_bps: float) -> Decision:
    orders = np.asarray(orders, dtype=float)
    reasons = []

    if orders.shape != h.units.shape:
        return Decision(False, ["order vector has wrong shape"])
    if not np.all(np.isfinite(orders)):
        return Decision(False, ["non-finite order quantity"])

    traded = np.abs(orders) > 0
    if np.any(traded & halted):
        bad = [uni.ids[i] for i in np.nonzero(traded & halted)[0]]
        reasons.append(f"trade in halted asset {bad}")

    buys = orders > 0
    banned = uni.banned(m, risk_today)
    if np.any(buys & banned):
        bad = [uni.ids[i] for i in np.nonzero(buys & banned)[0]]
        reasons.append(f"buy of unsuitable/excluded asset {bad}")

    post_units = h.units + orders
    if np.any(post_units < -EPS):
        bad = [uni.ids[i] for i in np.nonzero(post_units < -EPS)[0]]
        reasons.append(f"sell more than held (short) {bad}")
    post_units = np.where(np.abs(post_units) < EPS, 0.0, post_units)

    cost = trade_cost(orders, prices, cost_bps)
    post_cash = h.cash - float(orders @ prices) - cost
    if post_cash < min(0.0, h.cash) - 1e-6:
        reasons.append(f"cash would go to {post_cash:.2f}")

    if reasons:
        return Decision(False, reasons)

    pre_ex = excess(h.units, h.cash, prices, uni, m, risk_today)
    post_ex = excess(post_units, post_cash, prices, uni, m, risk_today)
    for k, v in post_ex.items():
        before = pre_ex.get(k, 0.0)
        if v > before + 1e-7:
            reasons.append(f"{k} goes from {before:.4f} to {v:.4f}")

    if reasons:
        return Decision(False, reasons)
    return Decision(True, [], Holdings(post_units, post_cash), cost)
