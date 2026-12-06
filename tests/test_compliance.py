import numpy as np
import pytest

from pmsim.audit import _measure
from pmsim.clients import make_mandate
from pmsim.compliance import review
from pmsim.limits import excess, breaches
from pmsim.models import Holdings

from helpers import random_compliant_book

COST = 15.0


def setup(uni, profile="moderate", exclusions=()):
    n = len(uni.ids)
    prices = np.full(n, 100.0)
    risk = np.array([a.risk for a in uni.assets])
    halted = np.zeros(n, dtype=bool)
    return make_mandate(profile, exclusions=exclusions), prices, risk, halted


def buy(uni, aid, units):
    d = np.zeros(len(uni.ids))
    d[uni.idx[aid]] = units
    return d


def test_simple_buy_is_approved(uni):
    m, p, r, hl = setup(uni)
    h = Holdings(np.zeros(len(p)), 100_000)
    dec = review(h, buy(uni, "NIFTY", 100), p, hl, r, uni, m, COST)
    assert dec.approved, dec.reasons
    assert dec.post.cash == pytest.approx(100_000 - 10_000 - 15)


def test_short_sell_rejected(uni):
    m, p, r, hl = setup(uni)
    h = Holdings(np.zeros(len(p)), 100_000)
    dec = review(h, buy(uni, "GS10Y", -5), p, hl, r, uni, m, COST)
    assert not dec.approved
    assert any("short" in x for x in dec.reasons)


def test_overdraft_rejected(uni):
    m, p, r, hl = setup(uni, "aggressive")
    h = Holdings(np.zeros(len(p)), 1_000)
    dec = review(h, buy(uni, "NIFTY", 50), p, hl, r, uni, m, COST)
    assert not dec.approved
    assert any("cash" in x for x in dec.reasons)


def test_risk_rating_above_mandate_rejected(uni):
    m, p, r, hl = setup(uni, "conservative")
    h = Holdings(np.zeros(len(p)), 1_000_000)
    dec = review(h, buy(uni, "BIOC", 10), p, hl, r, uni, m, COST)   # risk 5 stock
    assert not dec.approved
    assert any("unsuitable" in x for x in dec.reasons)


def test_excluded_tag_rejected(uni):
    m, p, r, hl = setup(uni, "aggressive", exclusions=("tobacco",))
    h = Holdings(np.zeros(len(p)), 1_000_000)
    dec = review(h, buy(uni, "ITCX", 10), p, hl, r, uni, m, COST)
    assert not dec.approved


def test_halted_asset_cannot_be_traded(uni):
    m, p, r, hl = setup(uni, "aggressive")
    hl = hl.copy()
    hl[uni.idx["HDFCX"]] = True
    h = Holdings(np.zeros(len(p)), 1_000_000)
    dec = review(h, buy(uni, "HDFCX", 10), p, hl, r, uni, m, COST)
    assert not dec.approved
    assert any("halted" in x for x in dec.reasons)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_rejected(uni, bad):
    m, p, r, hl = setup(uni)
    h = Holdings(np.zeros(len(p)), 1_000_000)
    dec = review(h, buy(uni, "NIFTY", bad), p, hl, r, uni, m, COST)
    assert not dec.approved


def test_wrong_shape_rejected(uni):
    m, p, r, hl = setup(uni)
    h = Holdings(np.zeros(len(p)), 1_000_000)
    assert not review(h, np.zeros(3), p, hl, r, uni, m, COST).approved


def test_single_position_cap(uni):
    m, p, r, hl = setup(uni, "aggressive")       # max_single 12%
    h = Holdings(np.zeros(len(p)), 1_000_000)
    assert review(h, buy(uni, "HDFCX", 1100), p, hl, r, uni, m, COST).approved    # 11%
    dec = review(h, buy(uni, "HDFCX", 1300), p, hl, r, uni, m, COST)              # 13%
    assert not dec.approved
    assert any("pos:HDFCX" in x for x in dec.reasons)


def test_sector_cap(uni):
    m, p, r, hl = setup(uni, "aggressive")       # sector 35%
    h = Holdings(np.zeros(len(p)), 1_000_000)
    d = buy(uni, "HDFCX", 1150) + buy(uni, "ICBK", 1150) + buy(uni, "PSUB", 1150)   # 34.5%
    assert review(h, d, p, hl, r, uni, m, COST).approved
    d[uni.idx["PSUB"]] = 1300
    dec = review(h, d, p, hl, r, uni, m, COST)
    assert not dec.approved
    assert any("sector:banking" in x for x in dec.reasons)


def test_equity_cap(uni):
    m, p, r, hl = setup(uni, "moderate")         # max equity 65%
    h = Holdings(np.zeros(len(p)), 1_000_000)
    d = buy(uni, "NIFTY", 3900) + buy(uni, "BALAD", 3800)    # 39% + 0.6*38% = 61.8% equity
    assert review(h, d, p, hl, r, uni, m, COST).approved
    d = d + buy(uni, "SUNP", 500)
    assert not review(h, d, p, hl, r, uni, m, COST).approved


def test_cash_floor(uni):
    m, p, r, hl = setup(uni, "conservative")     # min cash 5%
    h = Holdings(np.zeros(len(p)), 1_000_000)
    d = buy(uni, "GS10Y", 4000) + buy(uni, "GS03Y", 4000) + buy(uni, "LIQFD", 1600)  # 96%
    assert not review(h, d, p, hl, r, uni, m, COST).approved


def test_existing_breach_can_be_reduced_but_not_increased(uni):
    m, p, r, hl = setup(uni, "aggressive")
    units = np.zeros(len(p))
    units[uni.idx["HDFCX"]] = 1500                # 15% after a rally, cap is 12%
    h = Holdings(units, 850_000)
    assert breaches(excess(h.units, h.cash, p, uni, m, r))
    assert review(h, buy(uni, "HDFCX", -400), p, hl, r, uni, m, COST).approved
    assert review(h, buy(uni, "HDFCX", -100), p, hl, r, uni, m, COST).approved
    assert not review(h, buy(uni, "HDFCX", 10), p, hl, r, uni, m, COST).approved


def test_downgraded_holding_can_only_be_sold(uni):
    m, p, r, hl = setup(uni, "moderate")
    units = np.zeros(len(p))
    units[uni.idx["SUNP"]] = 500
    h = Holdings(units, 950_000)
    r = r.copy()
    r[uni.idx["SUNP"]] = 4                        # downgraded above moderate's limit of 3
    assert not review(h, buy(uni, "SUNP", 1), p, hl, r, uni, m, COST).approved
    assert review(h, buy(uni, "SUNP", -500), p, hl, r, uni, m, COST).approved


def test_fuzz_approved_batches_never_breach(uni):
    """Throw thousands of random order vectors at the gate. Whatever it
    approves is re-measured with the auditor's separate implementation."""
    rng = np.random.default_rng(42)
    profiles = ["conservative", "moderate", "aggressive"]
    approved = rejected = 0
    for k in range(3000):
        prof = profiles[k % 3]
        excl = tuple(rng.choice(["tobacco", "fossil", "alcohol"], size=int(rng.integers(0, 2)), replace=False))
        m = make_mandate(prof, exclusions=excl)
        p = rng.uniform(20, 500, len(uni.ids))
        r = np.array([a.risk for a in uni.assets]) + rng.integers(-1, 2, len(uni.ids)) * (rng.random(len(uni.ids)) < 0.1)
        r = np.clip(r, 1, 5)
        hl = rng.random(len(uni.ids)) < 0.05
        h = random_compliant_book(uni, m, p, r, rng, value=float(rng.uniform(1e5, 1e7)))
        # random drift so some books start in breach
        p2 = p * np.exp(rng.normal(0, 0.05, len(p)))
        total = h.value(p2)
        d = np.zeros(len(p))
        for i in rng.choice(len(p), size=int(rng.integers(1, 5)), replace=False):
            if rng.random() < 0.5 and h.units[i] > 0:
                d[i] = -h.units[i] * rng.uniform(0, 1.3)     # sometimes oversells
            else:
                d[i] = rng.normal(0, 0.03) * total / p2[i]
        dec = review(h, d, p2, hl, r, uni, m, COST)
        if not dec.approved:
            rejected += 1
            continue
        approved += 1
        units_before = {a: h.units[i] for i, a in enumerate(uni.ids)}
        units_after = {a: dec.post.units[i] for i, a in enumerate(uni.ids)}
        pd = {a: p2[i] for i, a in enumerate(uni.ids)}
        rd = {a: int(r[i]) for i, a in enumerate(uni.ids)}
        before = _measure(units_before, h.cash, pd, uni.assets, m, rd)
        after = _measure(units_after, dec.post.cash, pd, uni.assets, m, rd)
        assert dec.post.cash >= -1e-6
        assert min(units_after.values()) >= -1e-9
        for key, v in after.items():
            assert v <= before.get(key, 0.0) + 1e-6, (key, before.get(key), v)
        for i in np.nonzero(d)[0]:
            assert not hl[i]
            if d[i] > 0:
                assert r[i] <= m.max_risk
    assert approved > 300 and rejected > 300   # the fuzz actually exercises both paths
