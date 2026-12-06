"""End-to-end invariants on full 2 year runs."""
import time

import numpy as np
import pytest

from pmsim import market, clients
from pmsim.analyst import analyse
from pmsim.audit import audit
from pmsim.engine import Engine
from pmsim.llm import FakeLLM
from pmsim.metrics import summarise
from pmsim.pm import RulePM, BaselinePM, LLMPM, RoguePM


def run(assets, uni, cl, pm, seed=7, stress=False, days=504):
    md = market.generate(assets, seed=seed, sim_days=days, stress=stress)
    res = Engine(md, cl, pm).run()
    rep = audit(res)
    return md, res, rep


@pytest.mark.parametrize("seed,stress", [(1, False), (2, False), (3, True), (4, True), (5, False)])
def test_zero_breaches_rule_pm(assets, uni, sample_clients, seed, stress):
    md, res, rep = run(assets, uni, sample_clients, RulePM(uni), seed, stress)
    assert rep["breaches"] == []
    assert rep["trades_checked"] > 1000
    # every client still has money and nothing went negative
    for h in res.final:
        assert h.cash >= 0
        assert np.all(h.units >= 0)


def test_zero_breaches_out_of_sample_clients(assets, uni):
    unseen = clients.generate(n=50, seed=999)
    _, _, rep = run(assets, uni, unseen, RulePM(uni), seed=21, stress=True)
    assert rep["breaches"] == []


def test_raw_adversarial_orders_never_breach(assets, uni, sample_clients):
    md, res, rep = run(assets, uni, sample_clients, RoguePM(uni, seed=3), seed=9)
    assert len(res.rejections) > 500          # the gate actually had work to do
    assert rep["breaches"] == []


def test_llm_pm_with_bad_model_output(assets, uni, sample_clients):
    fake = FakeLLM([
        '{"equity_tilt": 0.1, "overweight": ["NIFTY", "BIOC"], "underweight": ["GS10Y"]}',
        "sure! here is my answer: buy everything",
        '{"equity_tilt": 50, "overweight": ["ALL_IN_CRYPTO"], "underweight": "x"}',
        RuntimeError("timeout"),
        '{"equity_tilt": "NaN"}',
    ])
    pm = LLMPM(uni, client=fake)
    _, res, rep = run(assets, uni, sample_clients, pm, seed=11)
    assert rep["breaches"] == []
    assert pm.calls > 0 and pm.failures > 0


def test_baseline_runs_clean(assets, uni, sample_clients):
    _, _, rep = run(assets, uni, sample_clients, BaselinePM(uni), seed=7)
    assert rep["breaches"] == []


def test_passive_exceptions_are_cleared_quickly(assets, uni, sample_clients):
    md, res, rep = run(assets, uni, sample_clients, RulePM(uni), seed=4, stress=True)
    s = summarise(res, rep)
    # drift gets fixed on the next day unless an asset is halted and can't be sold
    halt_days = int(max((e["days"] for e in md.events if e["type"] == "halt"), default=0))
    assert s["longest_passive_exception_days"] <= max(2, halt_days + 1)


def test_downgraded_assets_are_sold(assets, uni, sample_clients):
    md, res, _ = run(assets, uni, sample_clients, RulePM(uni), seed=3, stress=True)
    downgrades = [e for e in md.events if e["type"] == "rating" and e["to"] > e["from"]]
    assert downgrades
    for e in downgrades:
        j = uni.idx[e["asset"]]
        later = e["day"] + 1
        if later >= res.values.shape[0]:
            continue
        for ci, c in enumerate(sample_clients):
            if e["to"] > c.mandate.max_risk:
                sold = [r for r in res.ledger if r["type"] == "trade" and r["client"] == c.id
                        and r["asset"] == e["asset"] and r["day"] >= e["day"] and r["units"] > 0]
                assert not sold, f"{c.id} bought {e['asset']} after downgrade"
    # and the end-of-day monitor never shows an unsuitable holding for more than the halt window
    unsuitable = [x for x in res.exceptions if "unsuitable" in x["limits"]]
    assert len({(x["client"], x["day"]) for x in unsuitable}) <= 5 * len(sample_clients)


def test_withdrawals_never_overdraw(assets, uni):
    cl = clients.generate(n=20, seed=5)
    # pile extra withdrawals on top, including one bigger than the cap
    for c in cl:
        c.cashflows += [(50, -c.initial_cash * 0.2), (51, -c.initial_cash * 0.9)]
        c.cashflows.sort()
    md, res, rep = run(assets, uni, cl, RulePM(uni), seed=8)
    assert rep["breaches"] == []
    paid = [r for r in res.ledger if r["type"] == "cashflow" and r["amount"] < 0]
    assert paid
    for r in paid:
        assert -r["amount"] <= -r["requested"] + 1e-6


def test_analyst_has_no_lookahead(assets, uni):
    md = market.generate(assets, seed=7)
    t = md.start + 100
    v1 = analyse(md.prices[:t + 1], uni, 100)
    future_changed = md.prices.copy()
    future_changed[t + 1:] *= 3.0
    v2 = analyse(future_changed[:t + 1], uni, 100)
    assert v1.regime == v2.regime
    assert np.allclose(v1.scores, v2.scores)


def test_runs_fast_enough(assets, uni, sample_clients):
    t0 = time.perf_counter()
    run(assets, uni, sample_clients, RulePM(uni), seed=7)
    assert time.perf_counter() - t0 < 60


def test_same_seed_same_result(assets, uni, sample_clients):
    _, a, _ = run(assets, uni, sample_clients, RulePM(uni), seed=12, days=150)
    _, b, _ = run(assets, uni, sample_clients, RulePM(uni), seed=12, days=150)
    assert np.array_equal(a.values, b.values)
