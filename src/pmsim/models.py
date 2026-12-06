from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Asset:
    id: str
    name: str
    kind: str          # stock, fund, bond, gold, liquid
    sector: str
    risk: int          # starting rating, 1 = lowest risk, 5 = highest
    equity_frac: float  # how much of the asset counts as equity exposure
    tags: tuple = ()


@dataclass(frozen=True)
class Mandate:
    max_risk: int
    max_equity: float
    min_cash: float
    max_single: float   # single stock / corporate bond / gold
    max_fund: float     # diversified funds and government bonds
    max_sector: float
    exclusions: tuple = ()


@dataclass
class Client:
    id: str
    name: str
    profile: str
    initial_cash: float
    mandate: Mandate
    cashflows: list = field(default_factory=list)   # list of (sim_day, amount), negative = withdrawal


@dataclass
class MarketData:
    dates: list
    assets: list
    prices: np.ndarray    # (T, N)
    halted: np.ndarray    # (T, N) bool
    risk: np.ndarray      # (T, N) rating in force on each day
    start: int            # first simulated day; everything before is history for the analyst
    events: list = field(default_factory=list)

    @property
    def T(self):
        return self.prices.shape[0]

    @property
    def N(self):
        return len(self.assets)


@dataclass
class Holdings:
    units: np.ndarray
    cash: float

    def value(self, prices):
        return float(self.cash + self.units @ prices)

    def copy(self):
        return Holdings(self.units.copy(), float(self.cash))


class Universe:
    """Static per-asset arrays used by the limit checks so we don't loop in hot paths."""

    def __init__(self, assets):
        self.assets = assets
        self.ids = [a.id for a in assets]
        self.idx = {a.id: i for i, a in enumerate(assets)}
        self.kind = np.array([a.kind for a in assets])
        self.sector = np.array([a.sector for a in assets])
        self.eq = np.array([a.equity_frac for a in assets], dtype=float)
        self.tags = [set(a.tags) for a in assets]
        self.is_fund = np.isin(self.kind, ["fund", "liquid"])
        # diversified funds and government bonds get the bigger fund limit, everything
        # else (single stocks, corporate bonds, gold) gets the single-issuer limit
        self.big_cap = self.is_fund | (self.sector == "sovereign")
        self.capped_sectors = sorted({a.sector for a in assets} - UNCAPPED_SECTORS)
        # (sectors x assets) 0/1 matrix so sector weights are one matmul
        self.sector_matrix = np.array([(self.sector == s).astype(float) for s in self.capped_sectors]
                                      ).reshape(len(self.capped_sectors), len(assets))
        self._excl_cache = {}

    def caps(self, m: Mandate):
        return np.where(self.big_cap, m.max_fund, m.max_single)

    def excluded(self, m: Mandate):
        key = tuple(sorted(m.exclusions))
        if key not in self._excl_cache:
            ex = set(key)
            self._excl_cache[key] = np.array([bool(t & ex) for t in self.tags])
        return self._excl_cache[key]

    def banned(self, m: Mandate, risk_today):
        """Assets the client is not allowed to own today."""
        return (risk_today > m.max_risk) | self.excluded(m)


# diversified funds and government paper are not subject to the sector cap
UNCAPPED_SECTORS = {"diversified", "sovereign", "cash"}
