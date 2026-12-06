"""Turns a (possibly bad) target weight dict into an order vector.

This is the "make it feasible" step. It only ever scales weights down and
pushes the leftover into cash, which is always allowed, so the result fits
the mandate (with some headroom) unless frozen positions make that
impossible. The gate still re-checks everything afterwards; this step just
keeps the rejection rate low.
"""
import numpy as np

from .limits import weights

HEADROOM = 0.95      # aim for 95% of each cap so price moves don't immediately breach
CASH_BUFFER = 0.01   # extra cash above the minimum to pay costs
MIN_TRADE = 0.0025   # skip tiny trades (fraction of portfolio) unless they fix something


def sanitize(target, uni):
    t = np.zeros(len(uni.ids))
    if not isinstance(target, dict):
        return t
    for k, v in target.items():
        i = uni.idx.get(k)
        if i is None:
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and v > 0:
            t[i] = v
    return t


def feasible_weights(target, h, prices, halted, risk_today, uni, m):
    w_cur, _, total = weights(h.units, h.cash, prices)
    t = sanitize(target, uni)
    t[uni.banned(m, risk_today)] = 0.0

    frozen = halted.copy()
    t[frozen] = w_cur[frozen]   # can't trade a halted asset, so it stays where it is
    free = ~frozen

    caps = uni.caps(m) * HEADROOM
    t[free] = np.minimum(t[free], caps[free])

    budget = 1 - m.min_cash - CASH_BUFFER - t[frozen].sum()
    s = t[free].sum()
    if s > max(budget, 0):
        t[free] *= max(budget, 0) / s

    for sec in uni.capped_sectors:
        mask = uni.sector == sec
        limit = m.max_sector * HEADROOM - t[mask & frozen].sum()
        s = t[mask & free].sum()
        if s > max(limit, 0):
            t[mask & free] *= max(limit, 0) / s

    eq_limit = m.max_equity * HEADROOM - t[frozen] @ uni.eq[frozen]
    eq_free = t[free] @ uni.eq[free]
    if eq_free > max(eq_limit, 0):
        scale = max(eq_limit, 0) / eq_free
        mask = free & (uni.eq > 0)
        t[mask] *= scale

    return t, frozen, total


def build_orders(target, h, prices, halted, risk_today, uni, m, cost_bps):
    t, frozen, total = feasible_weights(target, h, prices, halted, risk_today, uni, m)
    if total <= 0:
        return np.zeros_like(h.units)

    w_cur = h.units * prices / total
    goal_units = np.where(frozen, h.units, t * total / prices)
    d = goal_units - h.units
    d[frozen] = 0.0

    # dropping tiny trades saves cost, but never drop a sell that fixes a problem
    banned = uni.banned(m, risk_today)
    over = w_cur > uni.caps(m)
    fixing = (d < 0) & (banned | over)
    small = np.abs(d * prices) < MIN_TRADE * total
    d[small & ~fixing] = 0.0
    d[(goal_units == 0) & (h.units > 0) & ~frozen] = -h.units[(goal_units == 0) & (h.units > 0) & ~frozen]

    # make sure buys are funded after sells and costs, keeping the cash floor
    c = cost_bps / 1e4
    sells = d < 0
    buys = d > 0
    proceeds = float(-(d[sells] * prices[sells]).sum()) * (1 - c)
    spend = float((d[buys] * prices[buys]).sum()) * (1 + c)
    sell_cost = float(-(d[sells] * prices[sells]).sum()) * c
    post_total = total - sell_cost - spend * c / (1 + c)
    floor = m.min_cash * post_total + CASH_BUFFER * 0.25 * total
    available = h.cash + proceeds - floor
    if spend > 0 and available < spend:
        scale = max(available, 0) / spend
        d[buys] *= scale
    return d
