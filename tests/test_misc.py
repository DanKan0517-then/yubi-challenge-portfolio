import copy

import numpy as np

from pmsim import market
from pmsim.audit import audit
from pmsim.engine import Engine
from pmsim.llm import parse_tilt
from pmsim.metrics import client_metrics
from pmsim.pm import RulePM

IDS = ["NIFTY", "GS10Y", "BIOC"]


def test_parse_tilt_good():
    t = parse_tilt('blah {"equity_tilt": 0.1, "overweight": ["NIFTY"], "underweight": []} blah', IDS)
    assert t["equity_tilt"] == 0.1 and t["overweight"] == ["NIFTY"]


def test_parse_tilt_clamps_and_filters():
    t = parse_tilt('{"equity_tilt": 9, "overweight": ["NIFTY", "FAKE", 3], "underweight": "GS10Y"}', IDS)
    assert t["equity_tilt"] == 0.2
    assert t["overweight"] == ["NIFTY"]
    assert t["underweight"] == []


def test_parse_tilt_rejects_junk():
    for bad in [None, "", "no json here", "{not json}", '["list"]', '{"equity_tilt": "abc"}',
                '{"equity_tilt": NaN}']:
        assert parse_tilt(bad, IDS) is None


def test_market_is_deterministic_and_sane(assets):
    a = market.generate(assets, seed=3)
    b = market.generate(assets, seed=3)
    c = market.generate(assets, seed=4)
    assert np.array_equal(a.prices, b.prices)
    assert not np.array_equal(a.prices, c.prices)
    assert np.all(a.prices > 0) and np.all(np.isfinite(a.prices))
    # halted days have flat prices
    t, j = np.nonzero(a.halted)
    for tt, jj in zip(t, j):
        assert a.prices[tt, jj] == a.prices[tt - 1, jj]


def test_csv_loader_roundtrip(tmp_path, assets):
    md = market.generate(assets, seed=5, sim_days=60)
    path = tmp_path / "p.csv"
    with open(path, "w") as f:
        f.write("date," + ",".join(a.id for a in assets) + "\n")
        for d, row in zip(md.dates, md.prices):
            f.write(d + "," + ",".join(f"{x:.6f}" for x in row) + "\n")
    md2 = market.load_prices_csv(path, assets)
    assert np.allclose(md.prices, md2.prices, rtol=1e-6)


def test_metrics_ignore_cashflows():
    values = np.array([100.0, 200.0, 200.0])     # 100 deposited on day 1, no market move
    flows = np.array([0.0, 100.0, 0.0])
    m = client_metrics(values, flows, 100.0)
    assert abs(m["total_return"]) < 1e-12


def test_auditor_catches_tampered_ledger(assets, uni, sample_clients):
    md = market.generate(assets, seed=7, sim_days=100)
    res = Engine(md, sample_clients[:5], RulePM(uni)).run()
    assert audit(res)["breaches"] == []

    bad = copy.deepcopy(res)
    trade = next(r for r in bad.ledger if r["type"] == "trade" and r["side"] == "BUY")
    trade["units"] *= 50          # someone "fat fingers" a buy after the gate approved it
    issues = audit(bad)["breaches"]
    assert issues

    bad2 = copy.deepcopy(res)
    c = next(c for c in sample_clients[:5] if c.mandate.max_risk < 5)
    first = next(r for r in bad2.ledger if r["type"] == "trade" and r["client"] == c.id)
    bad2.ledger.insert(bad2.ledger.index(first) + 1, dict(first, asset="BIOC", units=1.0,
                                                          price=float(md.prices[md.start + first["day"], uni.idx["BIOC"]])))
    assert any("unsuitable" in x["issue"] for x in audit(bad2)["breaches"])
