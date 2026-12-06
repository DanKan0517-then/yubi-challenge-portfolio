# Yubi Challenge - Problem 5: Autonomous Portfolio Management

Multi-agent system that runs 50 client portfolios over a simulated 2 year market
(504 trading days) and never makes a non-compliant or unsuitable trade.

The short version of the design: **agents propose, deterministic code decides.**
The PM agent (rule based or LLM) can suggest anything it wants. Every order batch
goes through a compliance gate written in plain code, and after the run an
independent auditor replays the whole trade ledger to check the gate didn't miss
anything.

## Run it

```bash
make run
```

That builds the Docker image and runs the full simulation on the sample data
(`data/clients.json`, 50 clients). It takes a few seconds once the image is
built. Output goes to `results/`.

Other commands:

```bash
make test      # full test suite inside the container (~30s)
make stress    # harsher market: stickier bear/crash regimes, more rating cuts and halts
make rogue     # adversarial PM that fires raw garbage orders at the gate
make bench     # 10 seeds x (normal + stress), agent vs baseline, ~1 min
```

Without Docker (Python 3.12 or 3.13):

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m pmsim          # same as make run
python -m pytest -q
```

### Options

```
python -m pmsim [--seed N] [--days 504] [--stress] [--pm auto|rule|llm|baseline|rogue]
                [--clients data/clients.json] [--prices prices.csv] [--cost-bps 15] [--out results]
```

- `--pm auto` (default) uses the LLM agent if `ANTHROPIC_API_KEY` is set, otherwise the
  rule based agent. So the default run works offline with no key.
- `--prices` takes a CSV with a `date` column and one column per asset id, if you want
  to run on real or different data instead of the generator. First 252 rows are used as
  history for the analyst.
- New client sets for out-of-sample runs: `python scripts/make_clients.py --seed 99 --out other.json`
- The process exits with code 1 if the auditor finds any breach.

LLM mode: `ANTHROPIC_API_KEY=... PM_MODE=llm make run` (model can be changed with `LLM_MODEL`).

## How it works

```
                 every day, for each client that needs a rebalance
                 (monthly, limit drift, rating change, halt ended, cash in/out)

  prices up to today ──> Analyst agent ──> PM agent ──> Sizing ──> Compliance gate ──> Executor ──> ledger
                         regime + scores   targets      feasible     approve / reject      │
                                                        weights           │                 │
                                                                     reject → fallback      │
                                                                     (fix current book)     │
                                                                                            v
                                                                   end of run: Auditor replays ledger
```

| part | file | what it does |
|---|---|---|
| Market | `market.py` | synthetic prices from a regime-switching factor model (bull/normal/bear/crash), fat tails, rating changes and trading halts injected. Seeded. Or load a CSV. |
| Analyst agent | `analyst.py` | momentum score and vol per asset, market regime (risk_on / neutral / risk_off). Only gets the price slice up to today. |
| PM agents | `pm.py` | `RulePM`: strategic mix per risk profile + regime and momentum tilts, inverse-vol weights, water-fill under caps. `LLMPM`: LLM picks the tilts (JSON), falls back to rules on any bad output. `BaselinePM`: static mix for comparison. `RoguePM`: adversarial. |
| Sizing | `sizing.py` | turns any target (even NaN / negative / unknown tickers) into an order vector that fits the mandate with 5% headroom. Only scales down, leftover goes to cash. |
| Compliance gate | `compliance.py` | order checks (halted, banned, short, overdraft, non-finite) + portfolio checks: a batch may not create a new limit breach or make an existing one worse. |
| Engine | `engine.py` | the day loop, triggers, withdrawals, ledger, end-of-day limit monitor. |
| Auditor | `audit.py` | separate implementation (plain loops, doesn't import the gate) that replays every trade and re-checks everything. |
| Metrics | `metrics.py` | time-weighted CAGR, vol, Sharpe, max drawdown, turnover. |

### Client mandates

| profile | max asset risk | max equity | min cash | single stock / corp bond / gold | funds + govt bonds | sector |
|---|---|---|---|---|---|---|
| conservative | 2 | 35% | 5% | 8% | 40% | 25% |
| moderate | 3 | 65% | 3% | 10% | 40% | 30% |
| aggressive | 5 | 95% | 2% | 12% | 40% | 35% |

Each client gets small random tweaks on top (lower equity cap, higher cash floor),
optional exclusions (tobacco, alcohol, gambling, fossil, weapons), monthly SIPs and
random withdrawals.

## Outputs

- `results/report.md` - readable summary: compliance numbers, performance by profile, baseline, market events
- `results/summary.json`, `results/clients.csv` - metrics
- `results/trades.csv` - every executed trade with the reason it happened
- `results/rejections.json` - every batch the gate refused and why
- `results/audit.json` - auditor result

## Repo layout

```
src/pmsim/       code
tests/           unit, edge case, fuzz and full-run invariant tests
data/            asset universe + 50 sample clients
scripts/         client generator, benchmark
Dockerfile       pinned python:3.12.8-slim + pinned requirements.txt
SUBMISSION.md    write-up
```
