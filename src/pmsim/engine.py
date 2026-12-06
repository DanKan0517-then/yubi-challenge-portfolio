"""Orchestrator: steps through the simulated days and runs the agent loop

    analyst -> PM agent -> sizing -> compliance gate -> executor

for every client that needs a rebalance that day.
"""
from dataclasses import dataclass, field

import numpy as np

from . import sizing
from .analyst import analyse
from .compliance import review
from .limits import excess, breaches
from .models import Holdings, Universe

REBALANCE_EVERY = 21
MAX_WITHDRAWAL = 0.25   # of portfolio value in one go


@dataclass
class RunResult:
    clients: list
    md: object
    values: np.ndarray          # (days, clients) end of day value
    flows: np.ndarray           # (days, clients) external cash flow applied that day
    final: list                 # Holdings per client
    ledger: list = field(default_factory=list)
    rejections: list = field(default_factory=list)
    exceptions: list = field(default_factory=list)   # passive (market-driven) limit excess at end of day
    regimes: list = field(default_factory=list)
    pm_name: str = ""


class Engine:
    def __init__(self, md, clients, pm, cost_bps=15.0):
        self.md = md
        self.clients = clients
        self.pm = pm
        self.uni = pm.uni if hasattr(pm, "uni") else Universe(md.assets)
        self.cost_bps = cost_bps
        self.raw = hasattr(pm, "raw_orders")

    def _execute(self, day, ci, h, orders, prices, halted, risk, why, res):
        c = self.clients[ci]
        dec = review(h, orders, prices, halted, risk, self.uni, c.mandate, self.cost_bps)
        if not dec.approved:
            res.rejections.append({"day": day, "client": c.id, "reason": why,
                                   "violations": dec.reasons})
            return h, False
        batch = len(res.ledger)
        for i in np.nonzero(orders)[0]:
            notional = float(orders[i] * prices[i])
            res.ledger.append({
                "type": "trade", "batch": batch, "day": day, "client": c.id,
                "asset": self.uni.ids[i], "side": "BUY" if orders[i] > 0 else "SELL",
                "units": float(orders[i]), "price": float(prices[i]), "notional": notional,
                "cost": abs(notional) * self.cost_bps / 1e4, "why": why,
            })
        return dec.post, True

    def _rebalance(self, day, ci, h, view, prices, halted, risk, why, res):
        c = self.clients[ci]
        if self.raw:
            # adversarial mode: PM orders go straight to the gate, no sizing
            orders = self.pm.raw_orders(c, h, prices, halted, risk)
        else:
            target = self.pm.targets(c, view, risk, halted)
            orders = sizing.build_orders(target, h, prices, halted, risk, self.uni, c.mandate,
                                         self.cost_bps)
        if not np.any(orders):
            return h
        new_h, ok = self._execute(day, ci, h, orders, prices, halted, risk, why, res)
        if ok:
            return new_h
        # PM proposal failed review: fall back to fixing the current book only
        w_now = {self.uni.ids[i]: v for i, v in enumerate(h.units * prices / max(h.value(prices), 1e-9))}
        orders = sizing.build_orders(w_now, h, prices, halted, risk, self.uni, c.mandate,
                                     self.cost_bps)
        if np.any(orders):
            new_h, ok = self._execute(day, ci, h, orders, prices, halted, risk,
                                      why + "+fallback", res)
            if ok:
                return new_h
        return h

    def run(self, progress=False):
        md, uni = self.md, self.uni
        days = md.T - md.start
        nC = len(self.clients)
        books = [Holdings(np.zeros(md.N), c.initial_cash) for c in self.clients]
        flows_by = [dict() for _ in self.clients]
        for ci, c in enumerate(self.clients):
            for d, a in c.cashflows:
                if 0 <= d < days:
                    flows_by[ci][d] = flows_by[ci].get(d, 0.0) + a

        res = RunResult(self.clients, md, np.zeros((days, nC)), np.zeros((days, nC)), books,
                        pm_name=getattr(self.pm, "name", ""))
        flagged = set()           # clients with passive exceptions from yesterday
        events_by_day = {}
        for e in md.events:
            events_by_day.setdefault(e["day"], []).append(e)

        for d in range(days):
            t = md.start + d
            prices, halted, risk = md.prices[t], md.halted[t], md.risk[t]
            view = None
            rating_change = any(e["type"] == "rating" for e in events_by_day.get(d, []))
            halt_ended = d > 0 and np.any(md.halted[t - 1] & ~halted)

            for ci, c in enumerate(self.clients):
                h = books[ci]
                flow = flows_by[ci].get(d, 0.0)
                why = []
                if d % REBALANCE_EVERY == 0:
                    why.append("scheduled")
                if ci in flagged:
                    why.append("limit_drift")
                if rating_change:
                    why.append("rating_change")
                if halt_ended:
                    why.append("halt_ended")
                if flow > 0:
                    h = Holdings(h.units, h.cash + flow)
                    res.ledger.append({"type": "cashflow", "day": d, "client": c.id,
                                       "amount": flow})
                    res.flows[d, ci] = flow
                    why.append("contribution")

                if flow < 0:
                    want = min(-flow, MAX_WITHDRAWAL * h.value(prices))
                    # raise cash as if the money is already gone, then pay out
                    reserved = Holdings(h.units, h.cash - want)
                    res.ledger.append({"type": "reserve", "day": d, "client": c.id,
                                       "amount": want})
                    if view is None:
                        view = analyse(md.prices[:t + 1], uni, d)
                    reserved = self._rebalance(d, ci, reserved, view, prices, halted, risk,
                                               "withdrawal", res)
                    h = Holdings(reserved.units, reserved.cash + want)
                    paid = min(want, max(h.cash, 0.0))
                    h = Holdings(h.units, h.cash - paid)
                    res.ledger.append({"type": "cashflow", "day": d, "client": c.id,
                                       "amount": -paid, "requested": flow, "released": want})
                    res.flows[d, ci] = -paid
                elif why:
                    if view is None:
                        view = analyse(md.prices[:t + 1], uni, d)
                    h = self._rebalance(d, ci, h, view, prices, halted, risk, "+".join(why), res)
                books[ci] = h

            if view is not None:
                res.regimes.append((d, view.regime))

            flagged = set()
            for ci, c in enumerate(self.clients):
                h = books[ci]
                res.values[d, ci] = h.value(prices)
                b = breaches(excess(h.units, h.cash, prices, uni, c.mandate, risk))
                if b:
                    flagged.add(ci)
                    res.exceptions.append({"day": d, "client": c.id, "limits": b})
            if progress and d % 100 == 0:
                print(f"  day {d}/{days}")

        res.final = books
        return res
