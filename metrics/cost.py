"""Cost measures: the dollar cost of each episode from its recorded token counts, with cached and
uncached input tokens priced separately. Prices come from configs/prices.json and are never
hard-coded, so the price table can be frozen by simply not editing it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PRICES = Path(__file__).resolve().parents[1] / "configs" / "prices.json"


def load_prices(path: Path = PRICES) -> dict[str, Any]:
    return json.loads(path.read_text())


def episode_cost(record: dict[str, Any], prices: dict[str, Any]) -> "float | None":
    """USD for one run record, or None if the price table has no numbers for the model."""
    p = prices["models"].get(record["model"], {})
    if any(p.get(k) is None for k in ("input", "cached_input", "output")):
        return None
    return (
        record["input_tokens"] * p["input"]
        + record["cached_input_tokens"] * p["cached_input"]
        + record["output_tokens"] * p["output"]
    ) / 1_000_000


def cost_per_success(records: list[dict[str, Any]], prices: dict[str, Any]) -> "float | None":
    """Total cost of all episodes in a group (failures included) divided by its number of
    successes. Returns None ("undefined") when there are no successes or a price is missing."""
    costs = [episode_cost(r, prices) for r in records]
    wins = sum(bool(r["success"]) for r in records)
    return None if wins == 0 or None in costs else sum(costs) / wins