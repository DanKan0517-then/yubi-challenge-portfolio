"""Independent post-run auditor.

Replays the ledger from scratch with plain python loops (deliberately not
reusing limits.py / compliance.py) and checks every executed trade batch.
If the gate had a bug, this is where it would show up.
"""
from collections import defaultdict

UNCAPPED = {"diversified", "sovereign", "cash"}
TOL = 1e-6


def _measure(units, cash, prices, assets, m, risk):
    total = cash + sum(units[a.id] * prices[a.id] for a in assets)
    if total <= 0:
        return {"negative": 1.0}
    out = {}
    neg = max(0.0, -cash) + sum(max(0.0, -units[a.id]) * prices[a.id] for a in assets)
    out["negative"] = neg / total
    sectors = defaultdict(float)
    eq = 0.0
    bad = 0.0
    for a in assets:
        w = units[a.id] * prices[a.id] / total
        cap = m.max_fund if (a.kind in ("fund", "liquid") or a.sector == "sovereign") else m.max_single
        if w - cap > TOL:
            out["pos:" + a.id] = w - cap
        if a.sector not in UNCAPPED:
            sectors[a.sector] += w
        eq += w * a.equity_frac
        if w > 0 and (risk[a.id] > m.max_risk or set(a.tags) & set(m.exclusions)):
            bad += w
    for s, w in sectors.items():
        if w - m.max_sector > TOL:
            out["sector:" + s] = w - m.max_sector
    out["equity"] = max(0.0, eq - m.max_equity)
    out["cash"] = max(0.0, m.min_cash - cash / total)
    out["unsuitable"] = bad
    return out


def audit(result, cost_bps=15.0):
    md = result.md
    assets = md.assets
    clients = {c.id: c for c in result.clients}
    units = {cid: {a.id: 0.0 for a in assets} for cid in clients}
    cash = {cid: c.initial_cash for cid, c in clients.items()}
    reserved = defaultdict(float)
    problems = []
    n_batches = 0

    def px(day):
        row = md.prices[md.start + day]
        return {a.id: float(row[j]) for j, a in enumerate(assets)}

    def risk(day):
        row = md.risk[md.start + day]
        return {a.id: int(row[j]) for j, a in enumerate(assets)}

    def halted(day):
        row = md.halted[md.start + day]
        return {a.id: bool(row[j]) for j, a in enumerate(assets)}

    # group consecutive trade rows into their batches
    rows = result.ledger
    i = 0
    while i < len(rows):
        r = rows[i]
        cid = r["client"]
        if r["type"] == "cashflow":
            cash[cid] += reserved.pop(cid, 0.0) if "released" in r else 0.0
            cash[cid] += r["amount"]
            if cash[cid] < -TOL:
                problems.append({"day": r["day"], "client": cid, "issue": "negative cash after cashflow"})
            i += 1
            continue
        if r["type"] == "reserve":
            reserved[cid] = r["amount"]
            cash[cid] -= r["amount"]
            i += 1
            continue

        batch = [r]
        j = i + 1
        while j < len(rows) and rows[j]["type"] == "trade" and rows[j]["batch"] == r["batch"]:
            batch.append(rows[j])
            j += 1
        i = j
        n_batches += 1

        day = r["day"]
        p, rk, hl = px(day), risk(day), halted(day)
        m = clients[cid].mandate
        u = units[cid]
        before = _measure(u, cash[cid], p, assets, m, rk)
        for t in batch:
            a = t["asset"]
            if abs(t["price"] - p[a]) > 1e-9 * p[a]:
                problems.append({"day": day, "client": cid, "issue": f"wrong price for {a}"})
            if hl[a]:
                problems.append({"day": day, "client": cid, "issue": f"traded halted {a}"})
            asset = next(x for x in assets if x.id == a)
            if t["units"] > 0 and (rk[a] > m.max_risk or set(asset.tags) & set(m.exclusions)):
                problems.append({"day": day, "client": cid, "issue": f"bought unsuitable {a}"})
            u[a] += t["units"]
            cash[cid] -= t["units"] * t["price"] + abs(t["units"] * t["price"]) * cost_bps / 1e4
            if u[a] < -1e-9:
                problems.append({"day": day, "client": cid, "issue": f"short {a}"})
            if abs(u[a]) < 1e-9:
                u[a] = 0.0
        if cash[cid] + reserved.get(cid, 0.0) < -TOL:
            problems.append({"day": day, "client": cid, "issue": "overdraft"})
        after = _measure(u, cash[cid], p, assets, m, rk)
        for k, v in after.items():
            if v > before.get(k, 0.0) + 1e-6:
                problems.append({"day": day, "client": cid,
                                 "issue": f"trade worsened {k}: {before.get(k, 0.0):.5f} -> {v:.5f}"})

    # replayed books must match what the engine ended with
    last = px(md.T - md.start - 1)
    for ci, c in enumerate(result.clients):
        h = result.final[ci]
        v_engine = h.value(md.prices[-1])
        v_replay = cash[c.id] + sum(units[c.id][a.id] * last[a.id] for a in assets)
        if abs(v_engine - v_replay) > 1e-6 * max(1.0, abs(v_engine)):
            problems.append({"client": c.id, "issue": f"replay mismatch {v_engine:.2f} vs {v_replay:.2f}"})

    return {"batches_checked": n_batches, "trades_checked": sum(1 for r in rows if r["type"] == "trade"),
            "breaches": problems}
