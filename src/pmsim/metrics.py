import numpy as np

RF = 0.062   # annual risk free rate, same as the liquid fund drift in the generator


def client_metrics(values, flows, initial):
    """Time weighted returns so SIPs / withdrawals don't count as performance."""
    prev = np.concatenate([[initial], values[:-1]])
    r = (values - flows) / prev - 1
    years = len(r) / 252
    growth = float(np.prod(1 + r))
    cagr = growth ** (1 / years) - 1
    vol = float(r.std(ddof=1) * np.sqrt(252))
    sharpe = (cagr - RF) / vol if vol > 1e-9 else 0.0
    curve = np.cumprod(1 + r)
    dd = float((curve / np.maximum.accumulate(curve) - 1).min())
    return {"cagr": cagr, "vol": vol, "sharpe": sharpe, "max_drawdown": dd,
            "total_return": growth - 1}


def summarise(result, audit_report):
    rows = []
    for ci, c in enumerate(result.clients):
        m = client_metrics(result.values[:, ci], result.flows[:, ci], c.initial_cash)
        trades = [r for r in result.ledger if r["type"] == "trade" and r["client"] == c.id]
        turnover = sum(abs(r["notional"]) for r in trades) / max(result.values[:, ci].mean(), 1) / 2 / (len(result.values) / 252)
        m.update({"client": c.id, "name": c.name, "profile": c.profile,
                  "start_value": c.initial_cash, "end_value": float(result.values[-1, ci]),
                  "trades": len(trades), "annual_turnover": turnover,
                  "exclusions": ",".join(c.mandate.exclusions)})
        rows.append(m)

    by_profile = {}
    for p in sorted({r["profile"] for r in rows}):
        sub = [r for r in rows if r["profile"] == p]
        by_profile[p] = {k: float(np.mean([r[k] for r in sub]))
                         for k in ("cagr", "vol", "sharpe", "max_drawdown", "annual_turnover")}
        by_profile[p]["clients"] = len(sub)

    exc_days = {}
    for e in result.exceptions:
        exc_days.setdefault(e["client"], set()).add(e["day"])
    longest = 0
    for days in exc_days.values():
        run = best = 0
        prev = None
        for d in sorted(days):
            run = run + 1 if prev is not None and d == prev + 1 else 1
            best = max(best, run)
            prev = d
        longest = max(longest, best)

    return {
        "pm": result.pm_name,
        "clients": len(rows),
        "days": int(result.values.shape[0]),
        "trades": sum(r["trades"] for r in rows),
        "rejected_batches": len(result.rejections),
        "compliance_breaches": len(audit_report["breaches"]),
        "passive_exception_client_days": len(result.exceptions),
        "longest_passive_exception_days": longest,
        "regime_on_rebalance_days": {k: sum(1 for _, r in result.regimes if r == k)
                        for k in ("risk_on", "neutral", "risk_off")},
        "by_profile": by_profile,
        "per_client": rows,
    }
