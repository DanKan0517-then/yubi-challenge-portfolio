"""Regenerate data/clients.json (or a different client set for out-of-sample runs).

    python scripts/make_clients.py --seed 11 --n 50 --out data/clients.json
"""
import argparse
import sys

sys.path.insert(0, "src")
from pmsim import clients  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--out", default="data/clients.json")
a = ap.parse_args()
clients.save(clients.generate(a.n, a.seed), a.out)
print(f"wrote {a.n} clients to {a.out}")
