# Polymarket Autoresearch

Autonomous strategy research for Polymarket prediction markets.

## Setup

1. Read all files: `prepare.py`, `strategy.py`, this `program.md`
2. Create branch: `git checkout -b autoresearch/<tag>`
3. Initialize `results.tsv` with header row
4. Run baseline: `uv run prepare.py` to establish baseline ROI
5. Log baseline to results.tsv

## Experimentation

Each experiment: modify `strategy.py` → run `uv run prepare.py` → evaluate.

**What you CAN do:**
- Modify `strategy.py` — the only file you edit
- Change anything: entry/exit logic, filters, position sizing, timing,
  market selection, use of price history patterns, volume analysis, etc.

**What you CANNOT do:**
- Modify `prepare.py` (read-only: data, backtest engine, constants)
- Install new packages
- Modify the backtest engine or evaluation

**The goal: maximize roi_pct.** Higher is better.

**Simplicity criterion:** All else equal, simpler is better.
A tiny ROI improvement with ugly complexity is not worth it.

## Output format

The script prints:
```
---
roi_pct: 15.3
final_value: 1153.0
num_trades: 47
win_rate: 0.62
max_drawdown_pct: 8.1
sharpe: 1.45
markets_traded: 23
```

Extract: `grep "^roi_pct:" run.log`

## Logging results

Log to `results.tsv` (tab-separated). Header:

```
commit	roi_pct	num_trades	status	description
```

Example:
```
a1b2c3d	-12.3	15	keep	baseline - buy YES under 0.15
b2c3d4e	5.2	42	keep	momentum strategy with volume filter
c3d4e5f	-45.0	3	discard	all-in on single market
```

## Experiment loop

LOOP FOREVER:

1. Check git state
2. Modify `strategy.py` with an idea
3. `git commit`
4. Run: `uv run prepare.py > run.log 2>&1`
5. Read results: `grep "^roi_pct:\|^win_rate:\|^sharpe:" run.log`
6. If empty → crash. `tail -n 50 run.log` to debug.
7. Log to results.tsv
8. If roi_pct improved → keep (advance branch)
9. If roi_pct same or worse → discard (git reset)

**NEVER STOP.** The human may be away. Run indefinitely.

## Strategy ideas to explore

- Price momentum (trending markets)
- Mean reversion (overreaction corrections)
- Volume spikes as entry signals
- Multi-market correlation
- Time-to-resolution as a factor
- Category/event-type filters
- Position sizing based on confidence
- Dynamic exit (sell before resolution if price moves enough)
- Combining YES and NO positions across markets
