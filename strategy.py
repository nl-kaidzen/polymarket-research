"""
Polymarket trading strategy.
This is the ONLY file the agent modifies.
"""


def generate_signals(context):
    """
    Called each hour with market data. Returns list of trade signals.

    context keys:
      - markets: polars DataFrame of active (unresolved) markets
      - candles: dict of market_id -> list of {"t","o","h","l","c","v","n"} dicts
      - portfolio: dict of market_id -> {"side","qty","avg_price"}
      - cash: float, available USD
      - current_time: int, unix timestamp

    Returns: list of {"market_id": str, "side": "YES"/"NO", "amount_usd": float}
    """
    signals = []
    lookback = 48  # Try shorter lookback

    # Phase 1: Sell existing positions that have reverted toward mean
    for mid, pos in context["portfolio"].items():
        candles = context["candles"].get(mid, [])
        if len(candles) < lookback:
            continue
        price = candles[-1]["c"]
        ma = sum(c["c"] for c in candles[-lookback:]) / lookback

        if pos["side"] == "YES":
            if price >= ma - 0.02:
                signals.append({"market_id": mid, "action": "SELL"})
        elif pos["side"] == "NO":
            if price <= ma + 0.02:
                signals.append({"market_id": mid, "action": "SELL"})

    # Phase 2: Enter new positions on deviations
    for market in context["markets"].iter_rows(named=True):
        mid = market["market_id"]

        if mid in context["portfolio"]:
            continue

        candles = context["candles"].get(mid, [])
        if len(candles) < lookback:
            continue

        price = candles[-1]["c"]
        ma = sum(c["c"] for c in candles[-lookback:]) / lookback

        if context["cash"] < 25:
            break

        if price < 0.15 or price > 0.85:
            continue

        deviation = price - ma

        if deviation < -0.10:
            signals.append({
                "market_id": mid,
                "side": "YES",
                "amount_usd": 25.0,
            })
        elif deviation > 0.10:
            signals.append({
                "market_id": mid,
                "side": "NO",
                "amount_usd": 25.0,
            })

    return signals
