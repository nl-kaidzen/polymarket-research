"""
Data pipeline + backtest engine for Polymarket Q1 2026 research.

This file is READ-ONLY during experiments. The AI agent only modifies strategy.py.

Usage:
    uv run prepare.py download   # Download and prepare data
    uv run prepare.py            # Run backtest with strategy.py
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl
from huggingface_hub import hf_hub_url

# ---------------------------------------------------------------------------
# Constants (DO NOT MODIFY during experiments)
# ---------------------------------------------------------------------------
BANKROLL = 1000.0          # Starting capital in USD
Q1_START = 1767225600      # 2026-01-01 00:00:00 UTC
Q1_END   = 1773964800      # 2026-03-20 00:00:00 UTC
MIN_VOLUME = 10_000        # Minimum market volume in USD
TRADE_FEE = 0.02           # 2% fee per trade (Polymarket standard)
MAX_POSITION_PCT = 0.20    # Maximum 20% of initial bankroll per market
MAX_POSITION_USD = BANKROLL * MAX_POSITION_PCT  # $200

HOUR_SECS = 3600
DATA_DIR = Path(__file__).parent / "data"

HF_REPO = "SII-WANGZJ/Polymarket_data"

# Datetime boundaries for filtering markets.parquet (which uses Datetime cols)
# Derived from the Unix timestamp constants above to stay consistent.
Q1_START_DT = datetime.fromtimestamp(Q1_START, tz=timezone.utc)
Q1_END_DT   = datetime.fromtimestamp(Q1_END, tz=timezone.utc)


# ===================================================================
# Part 1: Data download and filtering
# ===================================================================

def _parse_outcome(outcome_prices: str, answer1: str, answer2: str) -> str:
    """
    Determine resolved outcome from outcome_prices JSON.

    outcome_prices is a JSON array like '["1", "0"]' or '["0", "1"]'.
    The first element corresponds to answer1, the second to answer2.
    If the first price is "1" (or close to 1), the outcome is answer1; else answer2.
    For binary YES/NO markets, we normalize to "YES" or "NO".
    """
    try:
        # outcome_prices can be JSON '["0","1"]' or Python literal "['0','1']"
        try:
            prices = json.loads(outcome_prices)
        except json.JSONDecodeError:
            import ast
            prices = ast.literal_eval(outcome_prices)
        first_price = float(prices[0])
    except (ValueError, IndexError, TypeError, SyntaxError):
        return "UNKNOWN"

    # Determine which answer won
    winning_answer = answer1 if first_price > 0.5 else answer2

    # Normalize to YES/NO for standard binary markets
    normalized = winning_answer.strip().upper()
    if normalized in ("YES", "NO"):
        return normalized
    # For markets where answers are e.g. "Trump" / "Biden", still map based on position
    # First position winning → YES, second → NO
    if first_price > 0.5:
        return "YES"
    else:
        return "NO"


def download_and_prepare() -> None:
    """Download markets and trades from HuggingFace, filter to Q1 2026, and save."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 1 & 2: Download and filter markets
    # ------------------------------------------------------------------
    print("=" * 60)
    print("Step 1: Downloading and filtering markets.parquet ...")
    print("=" * 60)

    markets_url = hf_hub_url(HF_REPO, "markets.parquet", repo_type="dataset")
    print(f"  URL: {markets_url}")

    markets_lf = pl.scan_parquet(markets_url)

    # Filter: closed, Q1 date range, sufficient volume
    markets_filtered = (
        markets_lf
        .filter(
            (pl.col("closed") == 1)
            & (pl.col("end_date") >= Q1_START_DT)
            & (pl.col("end_date") <= Q1_END_DT)
            & (pl.col("volume") > MIN_VOLUME)
        )
        .collect()
    )

    print(f"  Markets after closed + date + volume filter: {len(markets_filtered)}")

    # Filter to binary markets (answer1/answer2 should be Yes/No or similar)
    # Keep markets where both answer1 and answer2 are non-null
    markets_filtered = markets_filtered.filter(
        pl.col("answer1").is_not_null() & pl.col("answer2").is_not_null()
    )

    # Filter to truly binary markets: 2 outcomes
    # answer1 and answer2 both present means binary
    # Additionally filter out markets with empty answers
    markets_filtered = markets_filtered.filter(
        (pl.col("answer1").str.len_chars() > 0)
        & (pl.col("answer2").str.len_chars() > 0)
    )

    print(f"  Binary markets with valid answers: {len(markets_filtered)}")

    # ------------------------------------------------------------------
    # Step 3: Derive outcome column
    # ------------------------------------------------------------------
    print("  Deriving outcome column from outcome_prices ...")

    outcomes = [
        _parse_outcome(
            row["outcome_prices"],
            row["answer1"],
            row["answer2"],
        )
        for row in markets_filtered.iter_rows(named=True)
    ]

    markets_filtered = markets_filtered.with_columns(
        pl.Series("outcome", outcomes, dtype=pl.Utf8)
    )

    # Drop markets where outcome could not be determined
    markets_filtered = markets_filtered.filter(pl.col("outcome") != "UNKNOWN")
    print(f"  Markets with resolved outcome: {len(markets_filtered)}")

    # Build final markets output
    markets_out = markets_filtered.select([
        pl.col("id").alias("market_id"),
        pl.col("question"),
        pl.col("event_title"),
        pl.col("outcome"),
        pl.col("end_date"),
        pl.col("volume"),
    ])

    markets_out.write_parquet(DATA_DIR / "markets_q1.parquet")
    print(f"  Saved {len(markets_out)} markets to data/markets_q1.parquet")

    # Summary stats
    print(f"\n  Summary:")
    print(f"    Total markets: {len(markets_out)}")
    print(f"    YES outcomes:  {markets_out.filter(pl.col('outcome') == 'YES').height}")
    print(f"    NO outcomes:   {markets_out.filter(pl.col('outcome') == 'NO').height}")
    print(f"    Total volume:  ${markets_out['volume'].sum():,.0f}")
    print(f"    Avg volume:    ${markets_out['volume'].mean():,.0f}")

    # ------------------------------------------------------------------
    # Step 4 & 5: Stream quant.parquet, filter, build candles
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Step 2: Streaming and filtering quant.parquet (trades) ...")
    print("=" * 60)

    market_ids = set(markets_out["market_id"].to_list())
    print(f"  Filtering trades for {len(market_ids)} markets in Q1 2026 ...")

    quant_url = hf_hub_url(HF_REPO, "quant.parquet", repo_type="dataset")
    print(f"  URL: {quant_url}")

    # Use predicate pushdown to filter the 30GB file remotely
    trades = (
        pl.scan_parquet(quant_url)
        .filter(
            (pl.col("timestamp") >= Q1_START)
            & (pl.col("timestamp") <= Q1_END)
            & (pl.col("market_id").is_in(list(market_ids)))
        )
        .select(["market_id", "timestamp", "price", "usd_amount"])
        .collect()
    )

    print(f"  Downloaded {len(trades):,} trades")
    print(f"  Unique markets with trades: {trades['market_id'].n_unique()}")

    # ------------------------------------------------------------------
    # Step 5: Build OHLCV candles at 1-hour resolution
    # ------------------------------------------------------------------
    print("\n  Building 1-hour OHLCV candles ...")

    # Sort trades by timestamp for correct OHLC (first/last depend on row order)
    trades = trades.sort("timestamp")

    # Floor timestamp to hour boundary
    trades_with_hour = trades.with_columns(
        (pl.col("timestamp") // HOUR_SECS * HOUR_SECS).alias("hour_ts")
    )

    # Build candles using groupby (maintain_order preserves sorted row order
    # so that first()/last() give correct open/close)
    candles = (
        trades_with_hour
        .group_by(["market_id", "hour_ts"], maintain_order=True)
        .agg([
            pl.col("price").first().alias("open"),
            pl.col("price").max().alias("high"),
            pl.col("price").min().alias("low"),
            pl.col("price").last().alias("close"),
            pl.col("usd_amount").sum().alias("volume"),
            pl.len().cast(pl.UInt32).alias("num_trades"),
        ])
        .rename({"hour_ts": "timestamp"})
        .sort(["market_id", "timestamp"])
    )

    # Ensure correct dtypes
    candles = candles.cast({
        "market_id": pl.Utf8,
        "timestamp": pl.UInt64,
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
        "volume": pl.Float64,
        "num_trades": pl.UInt32,
    })

    candles.write_parquet(DATA_DIR / "candles_q1.parquet")
    print(f"  Saved {len(candles):,} candles to data/candles_q1.parquet")
    print(f"  Markets covered: {candles['market_id'].n_unique()}")

    # Markets without any trades
    markets_without_trades = len(market_ids) - candles["market_id"].n_unique()
    if markets_without_trades > 0:
        print(f"  Markets with no trades in period: {markets_without_trades}")

    print("\n" + "=" * 60)
    print("Data preparation complete!")
    print("=" * 60)


# ===================================================================
# Part 2: Backtest engine
# ===================================================================

def backtest(strategy_module: Any) -> dict:
    """
    Run strategy against historical Q1 2026 data.

    Loads candles_q1.parquet and markets_q1.parquet.
    Iterates through time in 1-hour steps from Q1_START to Q1_END.
    Calls strategy_module.generate_signals(context) at each step.

    Returns metrics dict with roi_pct, final_value, num_trades, win_rate,
    max_drawdown_pct, sharpe, markets_traded.
    """
    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    markets_df = pl.read_parquet(DATA_DIR / "markets_q1.parquet")
    candles_df = pl.read_parquet(DATA_DIR / "candles_q1.parquet")

    # Build lookup structures
    # markets: market_id -> {question, event_title, outcome, end_date_ts, volume}
    markets_info: dict[str, dict] = {}
    for row in markets_df.iter_rows(named=True):
        end_ts = int(row["end_date"].timestamp())
        markets_info[row["market_id"]] = {
            "market_id": row["market_id"],
            "question": row["question"],
            "event_title": row["event_title"],
            "outcome": row["outcome"],
            "end_date_ts": end_ts,
            "volume": row["volume"],
        }

    # candles: market_id -> list of candle dicts sorted by timestamp
    candles_by_market: dict[str, list[dict]] = {}
    for row in candles_df.sort("timestamp").iter_rows(named=True):
        mid = row["market_id"]
        candle = {
            "t": int(row["timestamp"]),
            "o": float(row["open"]),
            "h": float(row["high"]),
            "l": float(row["low"]),
            "c": float(row["close"]),
            "v": float(row["volume"]),
            "n": int(row["num_trades"]),
        }
        if mid not in candles_by_market:
            candles_by_market[mid] = []
        candles_by_market[mid].append(candle)

    # Pre-build candle index for efficient slicing:
    # For each market, create a dict of timestamp -> index for binary search
    candle_timestamps: dict[str, list[int]] = {}
    for mid, candle_list in candles_by_market.items():
        candle_timestamps[mid] = [c["t"] for c in candle_list]

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    cash: float = BANKROLL
    # positions: {market_id: {"side": "YES"/"NO", "qty": float, "avg_price": float}}
    positions: dict[str, dict] = {}
    trade_log: list[dict] = []  # records of all trades
    portfolio_values: list[float] = []  # portfolio value at each hour step

    # Track resolved positions for win rate
    resolved_positions: list[dict] = []  # {"market_id", "side", "qty", "avg_price", "payout"}

    num_trades = 0
    markets_traded_set: set[str] = set()

    # Helper: get last known close price for a market at or before current_time
    def _get_close_price(market_id: str, current_time: int) -> float | None:
        if market_id not in candles_by_market:
            return None
        ts_list = candle_timestamps[market_id]
        # Binary search for latest candle <= current_time
        lo, hi = 0, len(ts_list) - 1
        result_idx = -1
        while lo <= hi:
            mid_idx = (lo + hi) // 2
            if ts_list[mid_idx] <= current_time:
                result_idx = mid_idx
                lo = mid_idx + 1
            else:
                hi = mid_idx - 1
        if result_idx < 0:
            return None
        return candles_by_market[market_id][result_idx]["c"]

    # Helper: compute portfolio value at a given time
    def _portfolio_value(current_time: int) -> float:
        value = cash
        for mid, pos in positions.items():
            price = _get_close_price(mid, current_time)
            if price is None:
                # No price data; use avg_price as fallback
                price = pos["avg_price"]
            if pos["side"] == "YES":
                value += pos["qty"] * price
            else:
                value += pos["qty"] * (1.0 - price)
        return value

    # Helper: get candles up to current_time for a market
    def _get_candles_up_to(market_id: str, current_time: int) -> list[dict]:
        if market_id not in candles_by_market:
            return []
        ts_list = candle_timestamps[market_id]
        # Binary search for latest candle <= current_time
        lo, hi = 0, len(ts_list) - 1
        result_idx = -1
        while lo <= hi:
            mid_idx = (lo + hi) // 2
            if ts_list[mid_idx] <= current_time:
                result_idx = mid_idx
                lo = mid_idx + 1
            else:
                hi = mid_idx - 1
        if result_idx < 0:
            return []
        return candles_by_market[market_id][: result_idx + 1]

    # ------------------------------------------------------------------
    # Main simulation loop
    # ------------------------------------------------------------------
    current_time = Q1_START

    while current_time <= Q1_END:
        # ---- Check for market resolutions at this timestep ----
        resolved_mids = []
        for mid, pos in list(positions.items()):
            info = markets_info.get(mid)
            if info is None:
                continue
            if info["end_date_ts"] <= current_time:
                # Market has resolved
                outcome = info["outcome"]
                payout = 0.0
                if outcome == "YES" and pos["side"] == "YES":
                    payout = pos["qty"] * 1.0  # YES shares pay $1
                elif outcome == "NO" and pos["side"] == "NO":
                    payout = pos["qty"] * 1.0  # NO shares pay $1
                # else: shares are worthless
                cash += payout
                resolved_positions.append({
                    "market_id": mid,
                    "side": pos["side"],
                    "qty": pos["qty"],
                    "avg_price": pos["avg_price"],
                    "payout": payout,
                })
                resolved_mids.append(mid)

        for mid in resolved_mids:
            del positions[mid]

        # ---- Build context for strategy ----
        # Active markets: those whose end_date is still in the future
        active_market_rows = []
        for mid, info in markets_info.items():
            if info["end_date_ts"] > current_time:
                active_market_rows.append({
                    "market_id": info["market_id"],
                    "question": info["question"],
                    "event_title": info["event_title"],
                    "outcome": info["outcome"],
                    "end_date": info["end_date_ts"],
                    "volume": info["volume"],
                })

        active_markets_df = pl.DataFrame(active_market_rows) if active_market_rows else pl.DataFrame(
            schema={
                "market_id": pl.Utf8,
                "question": pl.Utf8,
                "event_title": pl.Utf8,
                "outcome": pl.Utf8,
                "end_date": pl.Int64,
                "volume": pl.Float64,
            }
        )

        # Build candles dict for active markets
        candles_context: dict[str, list[dict]] = {}
        for mid in [r["market_id"] for r in active_market_rows]:
            candles_for_market = _get_candles_up_to(mid, current_time)
            if candles_for_market:
                candles_context[mid] = candles_for_market

        # Portfolio snapshot (deep copy)
        portfolio_snapshot = {
            mid: {
                "side": pos["side"],
                "qty": pos["qty"],
                "avg_price": pos["avg_price"],
            }
            for mid, pos in positions.items()
        }

        context = {
            "markets": active_markets_df,
            "candles": candles_context,
            "portfolio": portfolio_snapshot,
            "cash": cash,
            "current_time": current_time,
        }

        # ---- Get signals from strategy ----
        try:
            signals = strategy_module.generate_signals(context)
        except Exception as e:
            print(f"  [WARN] Strategy error at t={current_time}: {e}")
            signals = []

        if signals is None:
            signals = []

        # ---- Execute signals ----
        for signal in signals:
            mid = signal.get("market_id")
            if mid is None:
                continue

            info = markets_info.get(mid)
            if info is None:
                continue

            # Cannot trade resolved or about-to-resolve markets
            if info["end_date_ts"] <= current_time:
                continue

            # Cannot buy within 1 hour of market end
            time_to_end = info["end_date_ts"] - current_time
            action = signal.get("action", "BUY")

            if action == "SELL":
                # Sell existing position
                if mid not in positions:
                    continue
                pos = positions[mid]
                price = _get_close_price(mid, current_time)
                if price is None:
                    continue

                if pos["side"] == "YES":
                    proceeds = pos["qty"] * (price - TRADE_FEE)
                else:
                    proceeds = pos["qty"] * ((1.0 - price) - TRADE_FEE)

                proceeds = max(0.0, proceeds)  # Can't get negative proceeds
                cash += proceeds
                trade_log.append({
                    "time": current_time,
                    "market_id": mid,
                    "action": "SELL",
                    "side": pos["side"],
                    "qty": pos["qty"],
                    "price": price,
                    "proceeds": proceeds,
                })
                num_trades += 1
                del positions[mid]
                continue

            # BUY signal
            if time_to_end <= HOUR_SECS:
                continue  # Too close to resolution

            side = signal.get("side")
            amount_usd = signal.get("amount_usd", 0.0)

            if side not in ("YES", "NO") or amount_usd <= 0:
                continue

            # Check cash
            if amount_usd > cash:
                continue  # Not enough cash; skip signal

            # Check max position
            current_position_value = 0.0
            if mid in positions:
                pos = positions[mid]
                if pos["side"] != side:
                    continue  # Cannot hold both sides simultaneously
                current_position_value = pos["qty"] * pos["avg_price"]

            if current_position_value + amount_usd > MAX_POSITION_USD:
                # Cap to max
                amount_usd = MAX_POSITION_USD - current_position_value
                if amount_usd <= 0:
                    continue

            # Get current price
            price = _get_close_price(mid, current_time)
            if price is None:
                continue
            if price <= 0 or price >= 1:
                continue  # Invalid price for trading

            # Execute trade
            if side == "YES":
                effective_price = price + TRADE_FEE
                if effective_price <= 0 or effective_price > 1.0:
                    continue
                shares = amount_usd / effective_price
            else:  # NO
                effective_price = (1.0 - price) + TRADE_FEE
                if effective_price <= 0 or effective_price > 1.0:
                    continue
                shares = amount_usd / effective_price

            cost = amount_usd
            cash -= cost

            # Update position
            if mid in positions:
                pos = positions[mid]
                total_qty = pos["qty"] + shares
                total_cost = pos["qty"] * pos["avg_price"] + cost
                pos["qty"] = total_qty
                pos["avg_price"] = total_cost / total_qty if total_qty > 0 else 0
            else:
                positions[mid] = {
                    "side": side,
                    "qty": shares,
                    "avg_price": cost / shares if shares > 0 else 0,
                }

            markets_traded_set.add(mid)
            num_trades += 1
            trade_log.append({
                "time": current_time,
                "market_id": mid,
                "action": "BUY",
                "side": side,
                "qty": shares,
                "price": price,
                "cost": cost,
            })

        # ---- Record portfolio value ----
        pv = _portfolio_value(current_time)
        portfolio_values.append(pv)

        # ---- Advance time ----
        current_time += HOUR_SECS

    # ------------------------------------------------------------------
    # Final resolution: resolve any remaining positions
    # ------------------------------------------------------------------
    for mid, pos in list(positions.items()):
        info = markets_info.get(mid)
        if info is None:
            continue
        outcome = info["outcome"]
        payout = 0.0
        if outcome == "YES" and pos["side"] == "YES":
            payout = pos["qty"] * 1.0
        elif outcome == "NO" and pos["side"] == "NO":
            payout = pos["qty"] * 1.0
        cash += payout
        resolved_positions.append({
            "market_id": mid,
            "side": pos["side"],
            "qty": pos["qty"],
            "avg_price": pos["avg_price"],
            "payout": payout,
        })
    positions.clear()

    # Final portfolio value (all cash now)
    final_value = cash

    # ------------------------------------------------------------------
    # Compute metrics
    # ------------------------------------------------------------------

    # ROI
    roi_pct = (final_value - BANKROLL) / BANKROLL * 100.0

    # Win rate: fraction of resolved positions that were profitable
    if resolved_positions:
        wins = 0
        for rp in resolved_positions:
            cost_basis = rp["qty"] * rp["avg_price"]
            if rp["payout"] > cost_basis:
                wins += 1
        win_rate = wins / len(resolved_positions)
    else:
        win_rate = 0.0

    # Max drawdown
    if portfolio_values:
        peak = portfolio_values[0]
        max_dd = 0.0
        for pv in portfolio_values:
            if pv > peak:
                peak = pv
            dd = (peak - pv) / peak if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
        max_drawdown_pct = max_dd * 100.0
    else:
        max_drawdown_pct = 0.0

    # Sharpe ratio (annualized from hourly returns)
    if len(portfolio_values) > 1:
        returns = []
        for i in range(1, len(portfolio_values)):
            prev = portfolio_values[i - 1]
            if prev > 0:
                r = (portfolio_values[i] - prev) / prev
            else:
                r = 0.0
            returns.append(r)

        if returns:
            mean_r = sum(returns) / len(returns)
            var_r = sum((r - mean_r) ** 2 for r in returns) / len(returns)
            std_r = math.sqrt(var_r)
            if std_r > 0:
                # Annualize: there are ~8760 hours in a year
                sharpe = (mean_r / std_r) * math.sqrt(8760)
            else:
                sharpe = 0.0
        else:
            sharpe = 0.0
    else:
        sharpe = 0.0

    return {
        "roi_pct": roi_pct,
        "final_value": final_value,
        "num_trades": num_trades,
        "win_rate": win_rate,
        "max_drawdown_pct": max_drawdown_pct,
        "sharpe": sharpe,
        "markets_traded": len(markets_traded_set),
    }


# ===================================================================
# Part 3: Main block
# ===================================================================

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        download_and_prepare()
    else:
        import strategy
        results = backtest(strategy)
        print("---")
        for k, v in results.items():
            if isinstance(v, float):
                print(f"{k}: {v:.4f}")
            else:
                print(f"{k}: {v}")
