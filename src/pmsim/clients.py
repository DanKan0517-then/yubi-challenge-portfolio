import json

import numpy as np

from .models import Client, Mandate

PROFILES = {
    #               max_risk max_eq min_cash single fund  sector
    "conservative": (2,      0.35,  0.05,    0.08,  0.40, 0.25),
    "moderate":     (3,      0.65,  0.03,    0.10,  0.40, 0.30),
    "aggressive":   (5,      0.95,  0.02,    0.12,  0.40, 0.35),
}
EXCLUSION_TAGS = ["tobacco", "alcohol", "gambling", "fossil", "weapons"]
FIRST = ["Arjun", "Priya", "Karthik", "Meena", "Rahul", "Divya", "Suresh", "Anitha", "Vikram",
         "Lakshmi", "Rohit", "Kavya", "Ganesh", "Swathi", "Naveen", "Pooja", "Hari", "Deepa"]
LAST = ["Iyer", "Sharma", "Reddy", "Nair", "Menon", "Gupta", "Rao", "Pillai", "Joshi", "Kumar"]


def make_mandate(profile, rng=None, exclusions=()):
    r, eq, cash, single, fund, sector = PROFILES[profile]
    if rng is not None:
        # small per-client differences so nothing is tuned to exact numbers
        eq = round(eq - rng.choice([0, 0, 0.05]), 2)
        cash = round(cash + rng.choice([0, 0, 0.02]), 2)
    return Mandate(r, eq, cash, single, fund, sector, tuple(exclusions))


def generate(n=50, seed=11, sim_days=504):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        profile = rng.choice(list(PROFILES), p=[0.35, 0.40, 0.25])
        excl = []
        if rng.random() < 0.4:
            excl = list(rng.choice(EXCLUSION_TAGS, size=int(rng.integers(1, 3)), replace=False))
        capital = float(np.round(np.exp(rng.uniform(np.log(5e5), np.log(2e7))), -3))

        flows = []
        if rng.random() < 0.5:   # monthly SIP
            sip = float(np.round(capital * rng.uniform(0.005, 0.015), -2))
            flows += [(d, sip) for d in range(21, sim_days, 21)]
        for _ in range(int(rng.integers(0, 3))):   # occasional withdrawals
            flows.append((int(rng.integers(30, sim_days - 5)),
                          -float(np.round(capital * rng.uniform(0.03, 0.15), -2))))
        flows.sort()

        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        out.append(Client(f"C{i + 1:03d}", name, str(profile), capital,
                          make_mandate(str(profile), rng, excl), flows))
    return out


def save(clients, path):
    data = []
    for c in clients:
        m = c.mandate
        data.append({
            "id": c.id, "name": c.name, "profile": c.profile, "initial_cash": c.initial_cash,
            "mandate": {"max_risk": m.max_risk, "max_equity": m.max_equity, "min_cash": m.min_cash,
                        "max_single": m.max_single, "max_fund": m.max_fund,
                        "max_sector": m.max_sector, "exclusions": list(m.exclusions)},
            "cashflows": [[d, a] for d, a in c.cashflows],
        })
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


def load(path):
    with open(path) as f:
        data = json.load(f)
    out = []
    for c in data:
        m = c["mandate"]
        mandate = Mandate(int(m["max_risk"]), float(m["max_equity"]), float(m["min_cash"]),
                          float(m["max_single"]), float(m["max_fund"]), float(m["max_sector"]),
                          tuple(m.get("exclusions", [])))
        flows = [(int(d), float(a)) for d, a in c.get("cashflows", [])]
        out.append(Client(c["id"], c["name"], c["profile"], float(c["initial_cash"]), mandate, flows))
    return out
