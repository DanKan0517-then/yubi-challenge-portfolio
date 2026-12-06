import numpy as np

from pmsim import sizing
from pmsim.clients import make_mandate
from pmsim.compliance import review
from pmsim.limits import excess, breaches
from pmsim.models import Holdings


def garbage_target(uni, rng):
    t = {}
    for aid in uni.ids:
        if rng.random() < 0.7:
            t[aid] = rng.choice([rng.uniform(0, 2), -1.0, np.nan, np.inf, 1e12, "abc", None])
    t["FAKE"] = 3
    return t


def test_sanitize_drops_bad_values(uni):
    t = sizing.sanitize({"NIFTY": "x", "GS10Y": -1, "GS03Y": np.nan, "LIQFD": 0.3, "ZZZ": 1}, uni)
    assert t[uni.idx["LIQFD"]] == 0.3
    assert t.sum() == 0.3
    assert len(sizing.sanitize(None, uni)) == len(uni.ids)


def test_garbage_targets_become_compliant_orders(uni):
    rng = np.random.default_rng(7)
    for k in range(600):
        prof = ["conservative", "moderate", "aggressive"][k % 3]
        excl = ("fossil",) if k % 4 == 0 else ()
        m = make_mandate(prof, exclusions=excl)
        p = rng.uniform(20, 500, len(uni.ids))
        r = np.array([a.risk for a in uni.assets])
        hl = np.zeros(len(uni.ids), dtype=bool)
        h = Holdings(np.zeros(len(uni.ids)), float(rng.uniform(1e5, 5e7)))
        d = sizing.build_orders(garbage_target(uni, rng), h, p, hl, r, uni, m, 15.0)
        dec = review(h, d, p, hl, r, uni, m, 15.0)
        assert dec.approved, dec.reasons
        assert not breaches(excess(dec.post.units, dec.post.cash, p, uni, m, r))


def test_sizing_respects_frozen_halted_positions(uni):
    m = make_mandate("aggressive")
    p = np.full(len(uni.ids), 100.0)
    r = np.array([a.risk for a in uni.assets])
    units = np.zeros(len(uni.ids))
    units[uni.idx["HDFCX"]] = 1000
    h = Holdings(units, 900_000)
    hl = np.zeros(len(uni.ids), dtype=bool)
    hl[uni.idx["HDFCX"]] = True
    d = sizing.build_orders({"HDFCX": 0.0, "NIFTY": 0.3}, h, p, hl, r, uni, m, 15.0)
    assert d[uni.idx["HDFCX"]] == 0
    assert review(h, d, p, hl, r, uni, m, 15.0).approved


def test_sizing_sells_unsuitable_after_downgrade(uni):
    m = make_mandate("moderate")
    p = np.full(len(uni.ids), 100.0)
    r = np.array([a.risk for a in uni.assets])
    units = np.zeros(len(uni.ids))
    units[uni.idx["SUNP"]] = 3      # tiny position, below MIN_TRADE, still has to go
    h = Holdings(units, 1_000_000)
    r[uni.idx["SUNP"]] = 5
    hl = np.zeros(len(uni.ids), dtype=bool)
    d = sizing.build_orders({"SUNP": 0.05, "NIFTY": 0.3}, h, p, hl, r, uni, m, 15.0)
    assert d[uni.idx["SUNP"]] == -3


def test_waterfill_respects_caps_and_budget():
    from pmsim.pm import waterfill
    raw = np.array([0.7, 0.2, 0.1])
    caps = np.array([0.3, 0.5, 0.5])
    w = waterfill(raw, caps, 0.9)
    assert np.all(w <= caps + 1e-12)
    assert w.sum() == np.float64(0.9) or abs(w.sum() - 0.9) < 1e-12
    w = waterfill(raw, np.array([0.1, 0.1, 0.1]), 0.9)   # can't place it all
    assert abs(w.sum() - 0.3) < 1e-12
