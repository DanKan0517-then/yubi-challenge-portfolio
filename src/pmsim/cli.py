import argparse
import csv
import json
import os
import sys
import time

from . import clients as clients_mod
from . import market
from .audit import audit
from .engine import Engine
from .metrics import summarise
from .models import Universe
from .pm import RulePM, BaselinePM, LLMPM, RoguePM


def make_pm(name, uni, seed):
    if name == "rule":
        return RulePM(uni)
    if name == "baseline":
        return BaselinePM(uni)
    if name == "llm":
        return LLMPM(uni)
    if name == "rogue":
        return RoguePM(uni, seed)
    raise SystemExit(f"unknown pm {name}")


def run_once(md, clients, pm_name, seed, cost_bps):
    uni = Universe(md.assets)
    pm = make_pm(pm_name, uni, seed)
    t0 = time.perf_counter()
    res = Engine(md, clients, pm, cost_bps).run()
    elapsed = time.perf_counter() - t0
    rep = audit(res, cost_bps)
    summary = summarise(res, rep)
    summary["runtime_sec"] = round(elapsed, 2)
    if pm_name == "llm":
        summary["llm_calls"] = pm.calls
        summary["llm_fallbacks"] = pm.failures
    return res, rep, summary


def write_outputs(out, res, rep, summary, compare):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({k: v for k, v in summary.items() if k != "per_client"}, f, indent=2)
    with open(os.path.join(out, "audit.json"), "w") as f:
        json.dump(rep, f, indent=2)
    with open(os.path.join(out, "rejections.json"), "w") as f:
        json.dump(res.rejections, f, indent=1)
    with open(os.path.join(out, "clients.csv"), "w", newline="") as f:
        rows = summary["per_client"]
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "trades.csv"), "w", newline="") as f:
        trades = [r for r in res.ledger if r["type"] == "trade"]
        if trades:
            w = csv.DictWriter(f, fieldnames=list(trades[0]))
            w.writeheader()
            w.writerows(trades)
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write(report(summary, rep, compare, res))


def report(s, rep, compare, res):
    L = ["# Simulation report", "",
         f"PM agent: `{s['pm']}`  |  clients: {s['clients']}  |  days: {s['days']}  |  runtime: {s['runtime_sec']}s", "",
         "## Compliance", "",
         f"- trades executed: {s['trades']}",
         f"- trade batches re-checked by independent auditor: {rep['batches_checked']}",
         f"- **compliance breaches caused by trades: {s['compliance_breaches']}**",
         f"- batches rejected by the gate (never executed): {s['rejected_batches']}",
         f"- passive exceptions (market moves, rating changes, halts) client-days: {s['passive_exception_client_days']}, "
         f"longest open: {s['longest_passive_exception_days']} day(s)", "",
         "## Performance by profile", "",
         "| profile | clients | CAGR | vol | Sharpe | max DD | turnover/yr |",
         "|---|---|---|---|---|---|---|"]
    for p, v in s["by_profile"].items():
        L.append(f"| {p} | {v['clients']} | {v['cagr']:.2%} | {v['vol']:.2%} | {v['sharpe']:.2f} | "
                 f"{v['max_drawdown']:.2%} | {v['annual_turnover']:.2f}x |")
    if compare:
        L += ["", f"## Baseline (`{compare['pm']}`) for comparison", "",
              "| profile | CAGR | vol | Sharpe | max DD |", "|---|---|---|---|---|"]
        for p, v in compare["by_profile"].items():
            L.append(f"| {p} | {v['cagr']:.2%} | {v['vol']:.2%} | {v['sharpe']:.2f} | {v['max_drawdown']:.2%} |")
    L += ["", "## Market events", ""]
    for e in res.md.events:
        L.append(f"- day {e['day']}: {e['type']} {e['asset']} " +
                 (f"rating {e['from']} -> {e['to']}" if e["type"] == "rating" else f"for {e['days']} days"))
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pmsim", description="multi-agent portfolio management simulator")
    ap.add_argument("--assets", default="data/assets.json")
    ap.add_argument("--clients", default="data/clients.json")
    ap.add_argument("--prices", help="optional CSV of real prices instead of the generator")
    ap.add_argument("--seed", type=int, default=7, help="market seed")
    ap.add_argument("--days", type=int, default=504, help="simulated trading days (504 = 2 years)")
    ap.add_argument("--stress", action="store_true", help="harsher market: more crashes, more events")
    ap.add_argument("--pm", default=os.environ.get("PM_MODE", "auto"),
                    choices=["auto", "rule", "llm", "baseline", "rogue"])
    ap.add_argument("--cost-bps", type=float, default=15.0)
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)

    pm_name = a.pm
    if pm_name == "auto":
        pm_name = "llm" if os.environ.get("ANTHROPIC_API_KEY") else "rule"

    assets = market.load_assets(a.assets)
    if a.prices:
        md = market.load_prices_csv(a.prices, assets)
    else:
        md = market.generate(assets, seed=a.seed, sim_days=a.days, stress=a.stress)
    clients = clients_mod.load(a.clients)

    print(f"pm={pm_name} clients={len(clients)} days={md.T - md.start} seed={a.seed} stress={a.stress}")
    res, rep, summary = run_once(md, clients, pm_name, a.seed, a.cost_bps)
    compare = None
    if not a.no_baseline and pm_name != "baseline":
        _, _, compare = run_once(md, clients, "baseline", a.seed, a.cost_bps)
    write_outputs(a.out, res, rep, summary, compare)

    print(f"trades={summary['trades']} rejected_batches={summary['rejected_batches']} "
          f"breaches={summary['compliance_breaches']} runtime={summary['runtime_sec']}s")
    print(f"{'profile':<13}{'CAGR':>8}{'vol':>8}{'Sharpe':>8}{'maxDD':>9}")
    for p, v in summary["by_profile"].items():
        print(f"{p:<13}{v['cagr']:>8.2%}{v['vol']:>8.2%}{v['sharpe']:>8.2f}{v['max_drawdown']:>9.2%}")
    if compare:
        print("baseline:")
        for p, v in compare["by_profile"].items():
            print(f"{p:<13}{v['cagr']:>8.2%}{v['vol']:>8.2%}{v['sharpe']:>8.2f}{v['max_drawdown']:>9.2%}")
    print(f"outputs written to {a.out}/")

    if rep["breaches"]:
        print("AUDIT FAILED:", rep["breaches"][:5], file=sys.stderr)
        return 1
    return 0
