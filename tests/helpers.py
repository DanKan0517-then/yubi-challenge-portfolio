import numpy as np

from pmsim.models import Holdings
from pmsim import sizing


def random_compliant_book(uni, mandate, prices, risk, rng, value=1e6):
    """Build a book by pushing random targets through sizing, so it starts compliant."""
    target = {uni.ids[i]: rng.random() for i in range(len(uni.ids)) if rng.random() < 0.6}
    h = Holdings(np.zeros(len(uni.ids)), value)
    halted = np.zeros(len(uni.ids), dtype=bool)
    d = sizing.build_orders(target, h, prices, halted, risk, uni, mandate, 15.0)
    cost = float(np.abs(d * prices).sum() * 15e-4)
    return Holdings(h.units + d, h.cash - float(d @ prices) - cost)
