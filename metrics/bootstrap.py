# AI generated docstring
"""The replanning advantage and its bootstrap confidence interval.

Delta = success rate of adaptive replanning minus success rate of ReAct, paired by scenario,
for one cell (one task length and disruption count). To get the 95% interval, the scenarios are
resampled with replacement 10,000 times. Resampling whole scenarios, not individual episodes,
keeps each scenario's paired runs together (including runs from different models), which is what
makes the comparison paired.
"""
 
import random
from collections import defaultdict
from typing import Any, Iterable
 
N_BOOT = 10_000
 
 
def paired_delta(
    records: Iterable[dict[str, Any]], a: str = "adaptive", b: str = "react",
    n_boot: int = N_BOOT, seed: int = 0,
) -> dict[str, Any]:
    """Records are run records (the JSONL lines) from ONE cell. Infrastructure failures are
    excluded; a scenario missing either strategy is dropped, so the comparison stays paired."""
    per: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if not r.get("infrastructure_failure"):
            per[r["scenario_id"]][r["strategy"]].append(int(r["success"]))
    diffs = [
        sum(s[a]) / len(s[a]) - sum(s[b]) / len(s[b])
        for s in per.values() if s.get(a) and s.get(b)
    ]
    if not diffs:
        return {"n": 0, "delta": None, "ci95": None}
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"n": n, "delta": sum(diffs) / n, "ci95": (means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1])}