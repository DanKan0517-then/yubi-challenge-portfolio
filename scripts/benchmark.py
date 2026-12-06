"""Runs the agent PM and the baseline over several market seeds (normal + stress)
and prints averages by profile, plus timing. Numbers in SUBMISSION.md come from here.

    PYTHONPATH=src python scripts/benchmark.py
"""
import sys
import time

import numpy as np

sys.path.insert(0, "src")
from pmsim import market, clients  # noqa: E402
from pmsim.cli import run_once  # noqa: E402

SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
assets = market.load_assets("data/assets.json")
cl = clients.load("data/clients.json")

for stress in (False, True):
    agg = {}
    runtimes, breaches, trades, rejected = [], 0, 0, 0
    for s in SEEDS:
        md = market.generate(assets, seed=s, stress=stress)
        for pm in ("rule", "baseline"):
            _, rep, summ = run_once(md, cl, pm, s, 15.0)
            breaches += len(rep["breaches"])
            if pm == "rule":
                runtimes.append(summ["runtime_sec"])
                trades += summ["trades"]
                rejected += summ["rejected_batches"]
            for prof, v in summ["by_profile"].items():
                agg.setdefault((pm, prof), []).append(v)
    print(f"\n=== {'STRESS' if stress else 'NORMAL'} markets, {len(SEEDS)} seeds x 50 clients x 504 days ===")
    print(f"total breaches (agent + baseline runs): {breaches}   agent trades: {trades}   "
          f"gate rejections: {rejected}")
    print(f"agent run time per 2y sim: median {np.median(runtimes):.2f}s, max {max(runtimes):.2f}s")
    print(f"{'pm':<9}{'profile':<13}{'CAGR':>8}{'vol':>8}{'Sharpe':>8}{'maxDD':>9}{'worstDD':>9}")
    for (pm, prof), vals in sorted(agg.items(), key=lambda x: (x[0][1], x[0][0] != "rule")):
        f = lambda k: np.mean([v[k] for v in vals])  # noqa: E731
        worst = min(v["max_drawdown"] for v in vals)
        print(f"{pm:<9}{prof:<13}{f('cagr'):>8.2%}{f('vol'):>8.2%}{f('sharpe'):>8.2f}"
              f"{f('max_drawdown'):>9.2%}{worst:>9.2%}")
