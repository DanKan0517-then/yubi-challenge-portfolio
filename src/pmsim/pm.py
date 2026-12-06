"""Portfolio manager agents.

All of them return a dict {asset_id: target_weight}. None of them are
trusted: the output goes through sizing.build_orders and then the
compliance gate, so a PM can propose anything and still never cause a breach.

  RulePM      - strategic mix per profile + momentum / regime tilts
  BaselinePM  - static strategic mix, equal weights, no analyst (benchmark)
  LLMPM       - RulePM, but an LLM picks the tilts (falls back to RulePM on any error)
  RoguePM     - deliberately bad proposals, used to attack the gate in tests
"""
import numpy as np

from .llm import LLMClient, parse_tilt

BASE_EQUITY = {"conservative": 0.25, "moderate": 0.55, "aggressive": 0.85}
REGIME_MULT = {"risk_on": 1.05, "neutral": 1.0, "risk_off": 0.6}
TOP_K = 10
HEADROOM = 0.95


def waterfill(raw, caps, budget):
    """Scale raw weights to sum to budget without any going over its cap.
    Whatever a capped asset can't take is handed to the others in proportion.
    If everything is capped the remainder is left unallocated (ends up in cash)."""
    w = np.zeros_like(raw)
    free = raw > 0
    left = budget
    for _ in range(len(raw) + 1):
        if left <= 1e-12 or not free.any():
            break
        share = raw * free
        share = share / share.sum() * left
        hit = free & (w + share >= caps)
        if not hit.any():
            w += share
            break
        left -= (caps[hit] - w[hit]).sum()
        w[hit] = caps[hit]
        free &= ~hit
    return w


class RulePM:
    name = "rule"

    def __init__(self, uni):
        self.uni = uni

    def eligible(self, client, risk_today, halted):
        return ~self.uni.banned(client.mandate, risk_today) & ~halted

    def targets(self, client, view, risk_today, halted, tilt=None):
        m, uni = client.mandate, self.uni
        ok = self.eligible(client, risk_today, halted)
        scores = view.scores.copy()
        eq_mult = REGIME_MULT[view.regime]
        if tilt:
            eq_mult *= 1 + tilt["equity_tilt"]
            for aid in tilt["overweight"]:
                if aid in uni.idx:
                    scores[uni.idx[aid]] += 0.75
            for aid in tilt["underweight"]:
                if aid in uni.idx:
                    scores[uni.idx[aid]] -= 0.75

        eq_target = min(BASE_EQUITY[client.profile] * eq_mult, m.max_equity * 0.92)
        caps = uni.caps(m) * HEADROOM
        investable = 1 - m.min_cash - 0.01

        # equity sleeve: best scoring eligible equity-ish assets, inverse vol weighted
        cand = np.nonzero(ok & (uni.eq >= 0.3))[0]
        w = np.zeros(uni.eq.shape[0])
        eq_cap_w = 0.0
        if len(cand) and eq_target > 0:
            cand = cand[np.argsort(-scores[cand])][:TOP_K]
            raw = np.clip(1 + 0.5 * scores[cand], 0.1, None) / view.vols[cand]
            raw /= raw.sum()
            exposure = float(raw @ uni.eq[cand])
            budget = min(eq_target / exposure, investable)
            w[cand] = waterfill(raw, caps[cand], budget)
            eq_cap_w = float(w[cand].sum())

        # defensive sleeve: bonds, gold, liquid
        rest = investable - eq_cap_w
        dcand = np.nonzero(ok & (uni.eq < 0.3))[0]
        if len(dcand) and rest > 0:
            vol = np.maximum(view.vols[dcand], 0.03)
            raw = 1 / vol
            gold = uni.kind[dcand] == "gold"
            if view.regime == "risk_off":
                raw[gold] *= 1.5
            w[dcand] = waterfill(raw / raw.sum(), caps[dcand], rest)

        return {uni.ids[i]: float(w[i]) for i in np.nonzero(w > 0)[0]}


class BaselinePM(RulePM):
    name = "baseline"

    def targets(self, client, view, risk_today, halted, tilt=None):
        uni, m = self.uni, client.mandate
        ok = self.eligible(client, risk_today, halted)
        investable = 1 - m.min_cash - 0.01
        w = np.zeros(uni.eq.shape[0])
        # broad funds only for equity, plain bonds for the rest
        eqc = np.nonzero(ok & (uni.kind == "fund") & (uni.eq >= 0.3))[0]
        eq_w = 0.0
        if len(eqc):
            exposure = uni.eq[eqc].mean()
            eq_w = min(BASE_EQUITY[client.profile] / exposure, investable)
            w[eqc] = eq_w / len(eqc)
        dc = np.nonzero(ok & (uni.kind == "bond"))[0]
        if len(dc):
            w[dc] = (investable - eq_w) / len(dc)
        return {uni.ids[i]: float(w[i]) for i in np.nonzero(w > 0)[0]}


class LLMPM(RulePM):
    """The LLM sees the analyst view and the client profile and returns a small
    JSON tilt. One call per (day, profile, exclusions) so 50 clients don't mean
    50 calls. If anything goes wrong we just use the rule-based targets."""
    name = "llm"

    def __init__(self, uni, client: LLMClient = None):
        super().__init__(uni)
        self.llm = client or LLMClient()
        self.cache = {}
        self.calls = 0
        self.failures = 0

    def _prompt(self, client, view, ok):
        top = np.argsort(-view.scores)
        lines = [f"{self.uni.ids[i]}: score={view.scores[i]:+.2f} vol={view.vols[i]:.2f}"
                 for i in top if ok[i]][:15]
        return (
            "You are the portfolio manager for a client with a "
            f"{client.profile} risk profile. Market regime: {view.regime} {view.notes}.\n"
            "Eligible assets (momentum score, annual vol):\n" + "\n".join(lines) + "\n"
            "Reply with JSON only: {\"equity_tilt\": number between -0.2 and 0.2, "
            "\"overweight\": [up to 3 asset ids], \"underweight\": [up to 3 asset ids], "
            "\"rationale\": short string}"
        )

    def targets(self, client, view, risk_today, halted, tilt=None):
        ok = self.eligible(client, risk_today, halted)
        key = (view.day, client.profile, client.mandate.exclusions)
        if key not in self.cache:
            tilt = None
            try:
                self.calls += 1
                text = self.llm.complete(self._prompt(client, view, ok))
                tilt = parse_tilt(text, self.uni.ids)
            except Exception:
                tilt = None
            if tilt is None:
                self.failures += 1
            self.cache[key] = tilt
        return super().targets(client, view, risk_today, halted, tilt=self.cache[key])


class RoguePM(RulePM):
    """Proposes garbage on purpose: banned assets, huge weights, negatives,
    NaN, unknown tickers. Used to show the gate holds."""
    name = "rogue"

    def __init__(self, uni, seed=0):
        super().__init__(uni)
        self.rng = np.random.default_rng(seed)

    def targets(self, client, view, risk_today, halted, tilt=None):
        r = self.rng
        ids = self.uni.ids
        out = {}
        for i in r.choice(len(ids), size=int(r.integers(1, len(ids))), replace=False):
            out[ids[i]] = float(r.choice([r.uniform(0, 1.5), -r.uniform(0, 1), 0.9,
                                          np.nan, np.inf, 1e9]))
        out["NOT_A_TICKER"] = 0.5
        return out

    def raw_orders(self, client, h, prices, halted, risk_today):
        """Skips sizing entirely and fires random unit orders straight at the
        gate: shorts, overdrafts, banned buys, halted trades, NaN."""
        r = self.rng
        n = len(prices)
        total = h.value(prices)
        d = np.zeros(n)
        for i in r.choice(n, size=int(r.integers(1, 6)), replace=False):
            kind = r.integers(0, 5)
            if kind == 0:     # sell more than we have
                d[i] = -(h.units[i] + r.uniform(1, 100))
            elif kind == 1:   # buy something big
                d[i] = r.uniform(0.05, 0.6) * total / prices[i]
            elif kind == 2:   # small buy, often fine
                d[i] = r.uniform(0.001, 0.03) * total / prices[i]
            elif kind == 3:   # trim a position
                d[i] = -h.units[i] * r.uniform(0, 1)
            else:
                d[i] = np.nan if r.random() < 0.3 else r.normal(0, 0.1) * total / prices[i]
        return d
