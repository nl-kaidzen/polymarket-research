# Polymarket Autoresearch

Autonomous strategy research system for [Polymarket](https://polymarket.com/) prediction markets. Inspired by Karpathy's [autoresearch](https://github.com/karpathy/autoresearch) approach — an AI agent iteratively modifies a trading strategy, backtests it against historical data, and keeps only improvements.

## How it works

The system has a strict separation of concerns across three files:

```
polymarket-research/
  prepare.py      # Data pipeline + backtest engine (READ-ONLY)
  strategy.py     # Trading strategy (ONLY file the agent modifies)
  program.md      # Agent instructions for autonomous experimentation
```

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        prepare.py                           │
│                                                             │
│  download_and_prepare()          backtest(strategy_module)  │
│  ┌───────────────────┐           ┌───────────────────────┐  │
│  │ HuggingFace       │           │ Load markets + candles│  │
│  │ → markets.parquet │           │ Simulate hourly steps │  │
│  │ → quant.parquet   │           │ Call strategy each hr │  │
│  │                   │           │ Execute BUY/SELL      │  │
│  │ Filter Q1 2026    │           │ Resolve at end_date   │  │
│  │ Build 1h OHLCV    │           │ Compute metrics       │  │
│  └───────────────────┘           └───────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                                          ▲
                                          │ imports
                                   ┌──────┴──────┐
                                   │ strategy.py  │
                                   │              │
                                   │ generate_    │
                                   │ signals(ctx) │
                                   │ → signals[]  │
                                   └──────────────┘
```

### Data pipeline (`prepare.py download`)

1. Downloads `markets.parquet` (~85 MB) from HuggingFace dataset [SII-WANGZJ/Polymarket_data](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data)
2. Filters to **closed binary markets** in Q1 2026 (Jan 1 — Mar 20) with >$10k volume
3. Derives resolved outcome (YES/NO) from `outcome_prices`
4. Downloads `quant.parquet` (~30 GB remote, streamed with predicate pushdown) — individual trades
5. Filters trades to Q1 markets, builds **1-hour OHLCV candles**
6. Saves locally:
   - `data/markets_q1.parquet` (~1.9 MB) — market metadata + outcomes
   - `data/candles_q1.parquet` (~24 MB) — hourly price candles

### Backtest engine (`prepare.py`)

Simulates trading from `2026-01-01` to `2026-03-20` in 1-hour steps:

- **Each hour**: builds context (active markets, candle history, portfolio, cash) → calls `strategy.generate_signals(context)` → executes returned signals
- **Execution**: BUY signals purchase YES or NO shares at current close price + 2% fee; SELL signals liquidate positions
- **Position limits**: max $200 per market (20% of $1,000 bankroll)
- **Resolution**: when a market reaches its `end_date`, positions pay out $1/share if correct, $0 if wrong
- **Metrics**: ROI%, final portfolio value, number of trades, win rate, max drawdown, Sharpe ratio, markets traded

### Strategy (`strategy.py`)

The only file modified during experimentation. Exports a single function:

```python
def generate_signals(context) -> list[dict]:
    """
    context keys:
      - markets: polars DataFrame of active (unresolved) markets
      - candles: dict of market_id -> list of {"t","o","h","l","c","v","n"}
      - portfolio: dict of market_id -> {"side","qty","avg_price"}
      - cash: float, available USD
      - current_time: int, unix timestamp

    Returns: list of signal dicts:
      - BUY:  {"market_id": str, "side": "YES"/"NO", "amount_usd": float}
      - SELL: {"market_id": str, "action": "SELL"}
    """
```

### Backtest constants

| Parameter | Value | Description |
|---|---|---|
| `BANKROLL` | $1,000 | Starting capital |
| `TRADE_FEE` | 2% | Fee per trade (Polymarket standard) |
| `MAX_POSITION_USD` | $200 | Max position per market (20% of bankroll) |
| `Q1_START` | 2026-01-01 | Simulation start |
| `Q1_END` | 2026-03-20 | Simulation end |
| `MIN_VOLUME` | $10,000 | Minimum market volume filter |

## Setup

### Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) package manager

### Install dependencies

```bash
uv sync
```

### Download data

```bash
uv run prepare.py download
```

This streams ~30 GB of trade data from HuggingFace (with predicate pushdown — only matching rows are transferred). The download takes **15–30 minutes** depending on connection speed. Output files:

```
data/markets_q1.parquet    ~1.9 MB   (market metadata)
data/candles_q1.parquet    ~24 MB    (hourly OHLCV candles)
```

### Run backtest

```bash
uv run prepare.py
```

Runs the current `strategy.py` against Q1 2026 data. Output:

```
---
roi_pct: 96.7842
final_value: 1967.8419
num_trades: 2984
win_rate: 0.1095
max_drawdown_pct: 75.0758
sharpe: 2.4985
markets_traded: 970
```

## Experiment history

9 experiments conducted, from naive baselines to the current best strategy:

| # | Commit | ROI% | Trades | Status | Strategy |
|---|--------|------|--------|--------|----------|
| 1 | `33783e1` | -99.09 | 38 | keep | Baseline — buy YES under $0.15 |
| 2 | `b7652a0` | -23.65 | 157 | keep | Buy NO on cheap YES markets (price < 0.20) |
| 3 | `973d32e` | -31.42 | 154 | discard | Buy YES on high-prob markets (price > 0.85) |
| 4 | `b6227b7` | -46.70 | 282 | discard | Momentum on mid-range (0.25–0.75) |
| 5 | `b675d0c` | -69.52 | 273 | discard | Buy NO near expiry (<7d, price < 0.15) |
| 6 | `b28fa6c` | -22.94 | 267 | keep | Stable low-price NO (48h stable, 0.10–0.25, $25) |
| 7 | `8d705ae` | -42.97 | 1,108 | discard | Mid-range NO (0.30–0.55) + early sells |
| 8 | `7087e5c` | **+79.26** | 1,887 | keep | Mean reversion swing (72h MA, 8% deviation, sell on revert) |
| 9 | `d8f6325` | **+96.78** | 2,984 | keep | Mean reversion tighter (10% deviation, sell at MA-2%) |

### Key finding: mean reversion works

The breakthrough came in experiment 8: instead of trying to predict outcomes, bet on **price overreactions** reverting to the moving average. Buy when price deviates significantly from the 72-hour MA, sell when it reverts. This turned a -99% baseline into +97% ROI.

### Current best strategy (experiment 9)

Mean reversion swing trading:
- **Lookback**: 72-hour moving average (currently testing 48h)
- **Entry**: buy YES when price drops >10% below MA, buy NO when price rises >10% above MA
- **Exit**: sell when price reverts to within 2% of MA
- **Filter**: only trade markets with price in 0.15–0.85 range
- **Position size**: $25 per trade

## Autonomous experimentation (for AI agents)

The `program.md` file contains instructions for AI agents to run experiments autonomously:

```bash
# Agent workflow (loop forever):
# 1. Modify strategy.py with a new idea
# 2. git commit
# 3. uv run prepare.py > run.log 2>&1
# 4. Check results
# 5. If ROI improved → keep; else → git reset
# 6. Log to results.tsv
# 7. Repeat
```

Create a branch and start experimenting:

```bash
git checkout -b autoresearch/<experiment-name>
```

## Performance notes

The backtest iterates ~1,900 hourly steps, each evaluating all active markets (~1,000+). On a MacBook, this takes **~30–60 seconds**. The bottleneck is the Python strategy loop — each hour calls `generate_signals()` which iterates over all active markets and their candle history.

Potential speedups on a machine with more RAM/GPU:
- **Polars GPU acceleration** (`polars[gpu]`) — can offload DataFrame operations to CUDA
- **Vectorize strategy logic** — move signal generation from Python loops into Polars expressions
- **Pre-compute moving averages** — build MA columns during data preparation instead of computing them each hour in the strategy
- **Numba/Cython** — JIT-compile the hot loop in `generate_signals()`

## Data source

All data comes from [SII-WANGZJ/Polymarket_data](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data) on HuggingFace:

- `markets.parquet` — market metadata (question, outcomes, volume, dates)
- `quant.parquet` — individual trades (price, amount, timestamp)

## License

Research project. Not financial advice. Use at your own risk.
