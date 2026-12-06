Submission Header: Problem 5 – Autonomous Portfolio Management System
Candidate Name: G B Danush Kanth
Institution & Roll Identifier: VIT Chennai | 23BRS1190
GitHub Repository Link: https://github.com/DanKan0517-then/yubi-challenge-portfolio
Target Commit Hash: 13d9d613eead66a9be782fd444ad79f579d4b154

## 1. Problem Definition

Run 50 client accounts (different risk profiles, exclusions, SIPs, withdrawals) for two simulated years with agents and zero breaches or unsuitable trades. The hard part is guaranteeing the rules hold whatever the agents do, through crashes, downgrades, halts and withdrawals.

## 2. Solution Approach

1. Each client has a mandate: risk ceiling, equity cap, cash floor, position/sector limits, exclusions.
2. Daily, the engine picks who needs a rebalance (monthly, drift, downgrade, halt ended, cash flows).
3. The analyst reads the market, and the PM proposes target weights.
4. Sizing makes them feasible, and the gate approves or rejects. Only approved orders execute.
5. An auditor replays every trade, and the run fails on any breach.

Main trade-off: **agents propose, deterministic code decides.** An LLM can't be proven correct, a gate can. The LLM only picks small tilts, its JSON is treated as untrusted, and bad output falls back to the rule agent. No API key is needed by default.

## 3. User Interface

A CLI (`make run`) that writes `report.md`, CSVs, gate rejections with reasons, and `audit.json`.

## 4. System Architecture & Technical Approach

- **Market:** one-factor model, 4-state Markov regime, Student-t shocks, injected downgrades and halts. Seeded; `--prices` accepts real data.
- **Analyst:** vol-scaled 126-day momentum plus a regime read from drawdown, vol ratio and trend. It only receives `prices[:today+1]`.
- **PM:** profile equity × regime multiplier, top-10 names, inverse-vol weights, and a water-fill under caps.
- **Gate:** each limit becomes an "excess" scalar. A batch passes only if no excess increases, plus hard order rules. One rule covers new breaches, drift, downgrades and frozen halted positions.

## 5. Invariants, Concurrency & Edge Conditions

Enforced by the gate and re-checked by the auditor:
- no shorts, no negative cash, no non-finite quantities
- no buys above the client's risk rating or matching an exclusion
- no trades in halted assets
- no batch that creates or worsens a position, sector, equity, cash-floor or unsuitable-holding breach

Market drift isn't a trade breach. It's flagged at end of day and fixed the next day.

44 tests include a 3,000-case order fuzz re-checked by the auditor's separate code, garbage targets, a rogue agent (1,347 batches rejected, 0 breaches), junk LLM output, downgrades, oversized withdrawals, no-lookahead, unseen clients, stress markets and a tampered ledger.

## 6. Empirical Benchmarks

Ten seeds × 50 clients × 504 days, 15 bps costs, risk-free rate 6.2%. Run on Python 3.13, numpy 2.2.6, 2 vCPU Xeon 2.3 GHz (`scripts/benchmark.py`).

CAGR / vol / max drawdown, agent vs static baseline:
- normal, aggressive: 11.8% / 11.5% / -13.4% vs 14.1% / 15.5% / -19.2%
- normal, moderate: 8.8% / 6.0% / -6.3% vs 9.7% / 8.2% / -9.7%
- normal, conservative: 6.6% / 1.9% / -1.2% vs 4.5% / 1.8% / -1.4%
- stress, aggressive: 0.2% / 14.6% / -22.5% vs -3.5% / 22.3% / -36.3%
- stress, moderate: 3.4% / 7.4% / -10.1% vs 1.7% / 11.0% / -16.9%

Breaches across all 40 runs: **0**. Gate rejected 6 of ~30k agent batches. Runtime: about 1s per run (max 1.35s).

In normal markets the agent trades some return for ~30% lower vol and drawdown at similar Sharpe, and it clearly wins under stress. The synthetic market has no real momentum, so the value is risk control, not alpha.

## 7. Trade-Off Analysis & Scalability Limits

- Rejecting whole batches is safer than partial fixes, at the cost of a weaker fallback that only repairs the current book.
- Non-worsening is strict: while a halted position sits over a limit, even tiny costs block other trades. I accepted that delay.
- Aggressive turnover is about 3x/yr. Drift bands would cut it.
- Measured at 10× clients (500): 9.3s engine, 0.8s audit, 0 breaches. The bottleneck is the end-of-day limit monitor (one check per client per day). Fix: a clients×assets matrix for it, and sharding independent clients across processes. LLM calls are cached per mandate type, not per client.

## 8. AI Assistance Audit Log

Tools: Claude.

- **Flawed logic:** the first PM capped government bonds at the 8% single-issuer limit and dumped the overflow into cash. Tests passed with zero breaches, but per-client weights showed conservative clients sitting on up to ~20% idle cash and earning 4.6%, below the risk-free rate. **Fix:** sovereign bonds get the 40% limit, and the PM water-fills under caps. Conservative CAGR went from 4.6% to 6.6% at about the same vol.
- **Bug:** fixed 40-day event margins crashed runs shorter than about 80 days. A test caught it, and the margins now scale with run length.
