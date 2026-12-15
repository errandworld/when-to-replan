"""The frozen analysis script: tests H1-H4 and prints every table in FP2 4.5-4.6.

    python -m metrics.analysis results/* --set test
    python -m metrics.analysis results/* --set test --json analysis.json
    python -m metrics.analysis results/gemini-flash-lite --set pilot --n-boot 1000

Infrastructure failures are excluded and counted. Records are split by their caps, not the run
number: main (capped, run 1), repeat (capped, later runs) and uncapped. With no capped run, as
in the pilot, the uncapped records are used as the main run.

Choices where FP2 leaves room:
  - Delta is paired per scenario within each model, then averaged over models; pooled deltas
    weight cells equally. Bootstrap CIs resample scenarios within each cell.
  - H1 and H3 apply the 10-point criterion to the average over lengths (H1) or disruption
    levels (H3); per-level values are reported too.
  - Interaction p values come from a mixed model with two-way interactions only (statsmodels
    BinomialBayesMixedGLM, normal approximation). The three-way model is reported alongside.
  - Holm's correction covers four p values: the two interaction terms (H1, H3), the bootstrap
    equivalence test (H2) and the bootstrap cost ratio at list price (H4).
  - Failure categories are recomputed from the traces with the current rules.
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from metrics.cost import episode_cost, load_prices
from metrics.diagnostics import (
    CATEGORIES, ROOT, _table, all_uncapped, behaviour_row, budget_row, failure_row, groups, load_trace,
)
from metrics.failure import categorize
from metrics.recovery import COLUMNS as RECOVERY_COLUMNS, recovery_row
from metrics.repair_stats import repair_rows
from metrics.summarize import STRATEGIES, load_records

N_BOOT = 10_000
MARGIN = 0.05        # H2: equivalence margin, +-5 points
MIN_CHANGE = 0.10    # H1 and H3: the effect must be at least 10 points
ALPHA = 0.05
COMPARISONS = (("adaptive", "react"), ("local_repair", "react"), ("local_repair", "adaptive"))


# --- data ---------------------------------------------------------------------------------

def split_runs(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"main": [], "repeat": [], "uncapped": []}
    for r in records:
        if (r.get("caps") or {}).get("uncapped"):
            out["uncapped"].append(r)
        elif r.get("run", 1) == 1:
            out["main"].append(r)
        else:
            out["repeat"].append(r)
    return out


def finished(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if not r.get("infrastructure_failure")]


def cell(r: dict[str, Any]) -> tuple[int, int]:
    return r["length_level"], r["disruption_level"]


def scenario_diffs(records: list[dict[str, Any]], a: str, b: str) -> dict[tuple[int, int], list[float]]:
    """Per cell, one paired difference in success per scenario (a minus b), each the mean over
    models of that model's difference. A model missing either strategy for a scenario is left out
    of that scenario."""
    per: dict[tuple, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for r in finished(records):
        per[(r["scenario_id"], r["model"])][r["strategy"]].append(int(bool(r["success"])))
    by_scenario: dict[str, list[float]] = defaultdict(list)
    cells: dict[str, tuple[int, int]] = {}
    for r in finished(records):
        cells[r["scenario_id"]] = cell(r)
    for (sid, _), s in per.items():
        if s.get(a) and s.get(b):
            by_scenario[sid].append(np.mean(s[a]) - np.mean(s[b]))
    out: dict[tuple[int, int], list[float]] = defaultdict(list)
    for sid, diffs in sorted(by_scenario.items()):
        out[cells[sid]].append(float(np.mean(diffs)))
    return dict(out)


# --- bootstrap ----------------------------------------------------------------------------

def boot_means(values: list[float], n_boot: int, rng: np.random.Generator) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    return v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)


def boot_stat(
    groups_: dict[Any, list[float]], fn: Callable[[dict[Any, Any]], Any], n_boot: int, seed: int = 0,
) -> dict[str, Any]:
    """`fn` maps {group: mean} to a statistic; each group is resampled on its own. Returns the
    point estimate, the 95% interval and the resampled values."""
    if not groups_ or any(len(v) == 0 for v in groups_.values()):
        return {"estimate": None, "ci95": None, "boot": None, "n": 0}
    rng = np.random.default_rng(seed)
    point = fn({k: float(np.mean(v)) for k, v in groups_.items()})
    draws = {k: boot_means(v, n_boot, rng) for k, v in groups_.items()}
    boot = np.asarray(fn(draws), dtype=float)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"estimate": float(point), "ci95": (float(lo), float(hi)), "boot": boot,
            "n": sum(len(v) for v in groups_.values())}


def p_two_sided(boot: np.ndarray, null: float = 0.0) -> float:
    b = boot[~np.isnan(boot)]
    tail = min(np.sum(b <= null), np.sum(b >= null))
    return float(min(1.0, 2 * (tail + 1) / (len(b) + 1)))


def p_equivalence(boot: np.ndarray, margin: float = MARGIN) -> float:
    b = boot[~np.isnan(boot)]
    return float(max(np.sum(b <= -margin) + 1, np.sum(b >= margin) + 1) / (len(b) + 1))


def p_at_least(boot: np.ndarray, bound: float) -> float:
    """Share of resamples at or above `bound`: a one-sided p for "the statistic is below it"."""
    b = boot[~np.isnan(boot)]
    return float((np.sum(b >= bound) + 1) / (len(b) + 1))


def holm(pvalues: dict[str, "float | None"]) -> dict[str, "float | None"]:
    present = sorted((p, k) for k, p in pvalues.items() if p is not None)
    m, running, out = len(present), 0.0, {k: None for k in pvalues}
    for i, (p, k) in enumerate(present):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def _mean_of(keys: list) -> Callable[[dict], Any]:
    return lambda means: sum(means[k] for k in keys) / len(keys)


# --- hypotheses ---------------------------------------------------------------------------

def delta_table(records: list[dict[str, Any]], n_boot: int) -> list[dict[str, Any]]:
    rows = []
    for a, b in COMPARISONS:
        diffs = scenario_diffs(records, a, b)
        for c in sorted(diffs):
            s = boot_stat({c: diffs[c]}, _mean_of([c]), n_boot)
            rows.append({"comparison": f"{a}-{b}", "cell": f"L{c[0]}_D{c[1]}", **_brief(s)})
        if len(diffs) > 1:
            s = boot_stat(diffs, _mean_of(sorted(diffs)), n_boot)
            rows.append({"comparison": f"{a}-{b}", "cell": "all", **_brief(s)})
    return rows


def _brief(s: dict[str, Any]) -> dict[str, Any]:
    return {"estimate": s["estimate"], "ci95": s["ci95"], "n": s["n"]}


def h1(records: list[dict[str, Any]], n_boot: int) -> dict[str, Any]:
    """Change in delta from 0 to 3 disruptions, per length and averaged over lengths."""
    diffs = scenario_diffs(records, "adaptive", "react")
    lengths = sorted({L for L, D in diffs if (L, 0) in diffs and (L, 3) in diffs})
    per_length = {}
    for L in lengths:
        s = boot_stat({(L, 3): diffs[(L, 3)], (L, 0): diffs[(L, 0)]}, lambda m, L=L: m[(L, 3)] - m[(L, 0)], n_boot)
        per_length[f"L{L}"] = _brief(s)
    if not lengths:
        return {"per_length": {}, "pooled": None}
    keys = {k: diffs[k] for L in lengths for k in ((L, 3), (L, 0))}
    pooled = boot_stat(keys, lambda m: sum(m[(L, 3)] - m[(L, 0)] for L in lengths) / len(lengths), n_boot)
    return {"per_length": per_length, "pooled": pooled}


def h2(records: list[dict[str, Any]], n_boot: int) -> dict[str, Any]:
    """Delta at 0 disruptions, averaged over lengths, against the +-5 point margin."""
    diffs = scenario_diffs(records, "adaptive", "react")
    keys = sorted(k for k in diffs if k[1] == 0)
    if not keys:
        return {"pooled": None, "p": None}
    s = boot_stat({k: diffs[k] for k in keys}, _mean_of(keys), n_boot)
    return {"pooled": s, "p": p_equivalence(s["boot"])}


def h3(records: list[dict[str, Any]], n_boot: int) -> dict[str, Any]:
    """Delta at the longest length, per disruption level and averaged over them."""
    diffs = scenario_diffs(records, "adaptive", "react")
    if not diffs:
        return {"length": None, "per_disruption": {}, "pooled": None}
    longest = max(L for L, _ in diffs)
    keys = sorted(k for k in diffs if k[0] == longest)
    per = {f"D{k[1]}": _brief(boot_stat({k: diffs[k]}, _mean_of([k]), n_boot)) for k in keys}
    return {"length": longest, "per_disruption": per,
            "pooled": boot_stat({k: diffs[k] for k in keys}, _mean_of(keys), n_boot)}


def list_price_cost(record: dict[str, Any], prices: dict[str, Any]) -> "float | None":
    p = prices["models"].get(record["model"], {})
    if p.get("input") is None or p.get("output") is None:
        return None
    return ((record["input_tokens"] + record["cached_input_tokens"]) * p["input"]
            + record["output_tokens"] * p["output"]) / 1_000_000


def h4(records: list[dict[str, Any]], prices: dict[str, Any], n_boot: int, seed: int = 0) -> dict[str, Any]:
    """Cost per success, adaptive over ReAct, on the longest tasks, at list and caching price."""
    rs = finished(records)
    if not rs:
        return {}
    longest = max(r["length_level"] for r in rs)
    out: dict[str, Any] = {"length": longest}
    for label, price in (("list", list_price_cost), ("caching", episode_cost)):
        # per scenario: [cost_adaptive, wins_adaptive, cost_react, wins_react]
        per: dict[str, np.ndarray] = {}
        strata: dict[str, int] = {}
        priced_models = set()
        for r in rs:
            if r["length_level"] != longest or r["strategy"] not in ("adaptive", "react"):
                continue
            c = price(r, prices)
            if c is None:
                continue
            priced_models.add(r["model"])
            row = per.setdefault(r["scenario_id"], np.zeros(4))
            j = 0 if r["strategy"] == "adaptive" else 2
            row[j] += c
            row[j + 1] += bool(r["success"])
            strata[r["scenario_id"]] = r["disruption_level"]
        if not per:
            out[label] = None
            continue
        sids = sorted(per)
        table = np.stack([per[s] for s in sids])
        by_stratum: dict[int, np.ndarray] = defaultdict(list)
        for i, s in enumerate(sids):
            by_stratum[strata[s]].append(i)

        def ratio(t: np.ndarray) -> np.ndarray:
            t = np.atleast_2d(t) if t.ndim == 1 else t
            with np.errstate(divide="ignore", invalid="ignore"):
                r_ = (t[..., 0] / t[..., 1]) / (t[..., 2] / t[..., 3])
            return np.where(np.isfinite(r_), r_, np.nan)

        point = float(ratio(table.sum(axis=0))[0])
        rng = np.random.default_rng(seed)
        totals = np.zeros((n_boot, 4))
        for idx in by_stratum.values():
            idx = np.asarray(idx)
            pick = idx[rng.integers(0, len(idx), size=(n_boot, len(idx)))]
            totals += table[pick].sum(axis=1)
        boot = ratio(totals)
        valid = boot[~np.isnan(boot)]
        ci = tuple(float(x) for x in np.percentile(valid, [2.5, 97.5])) if len(valid) else None
        out[label] = {"estimate": point if math.isfinite(point) else None, "ci95": ci,
                      "p": p_at_least(boot, 1.0) if len(valid) else None,
                      "models": sorted(priced_models), "scenarios": len(sids)}
    return out


# --- regression ---------------------------------------------------------------------------

def fit_mixed(records: list[dict[str, Any]], three_way: bool, disruption_key: str = "disruption_level",
              seed: int = 0) -> "dict[str, Any] | None":
    """Mixed-effects logistic regression of success with a random intercept per scenario. Terms
    for a factor with one level (one model, say) are dropped. None if statsmodels is missing or
    the fit fails."""
    try:
        import pandas as pd
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    except ImportError:
        return None
    rs = finished(records)
    if not rs:
        return None
    df = pd.DataFrame({
        "success": [int(bool(r["success"])) for r in rs],
        "strategy": [r["strategy"] for r in rs],
        "length": [r["length_level"] for r in rs],
        "disruptions": [r[disruption_key] for r in rs],
        "model": [r["model"] for r in rs],
        "scenario": [r["scenario_id"] for r in rs],
    })
    S, L, D, M = "C(strategy, Treatment('react'))", "C(length)", "C(disruptions)", "C(model)"
    has = {name: df[col].nunique() > 1 for name, col in ((S, "strategy"), (L, "length"), (D, "disruptions"), (M, "model"))}
    if not has[S]:
        return None
    if three_way and has[L] and has[D]:
        terms = [f"{S} * {L} * {D}"]
    else:
        terms = [S]
        terms += [f"{S} * {L}"] if has[L] else []
        terms += [f"{S} * {D}"] if has[D] else []
        terms += [f"{L}:{D}"] if has[L] and has[D] else []
    terms += [M, f"{S}:{M}"] if has[M] else []
    formula = "success ~ " + " + ".join(terms)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = BinomialBayesMixedGLM.from_formula(formula, {"scenario": "0 + C(scenario)"}, df)
            res = model.fit_vb()
    except Exception as exc:  # a degenerate design, say all successes
        return {"formula": formula, "error": f"{type(exc).__name__}: {exc}", "terms": {}}
    terms_out = {}
    for name, mean, sd in zip(model.exog_names, res.fe_mean, res.fe_sd):
        z = mean / sd if sd > 0 else float("nan")
        terms_out[name] = {"coef": float(mean), "sd": float(sd), "z": float(z),
                           "p": float(math.erfc(abs(z) / math.sqrt(2))) if math.isfinite(z) else None}
    return {"formula": formula, "n": len(df), "terms": terms_out}


def term(fit: "dict[str, Any] | None", *parts: str) -> "dict[str, Any] | None":
    """The fitted term whose name holds every part and is a two-factor interaction."""
    if not fit or not fit.get("terms"):
        return None
    for name, t in fit["terms"].items():
        if all(p in name for p in parts) and name.count(":") == 1:
            return {"name": name, **t}
    return None


# --- secondary, repeats -------------------------------------------------------------------

def secondary(records: list[dict[str, Any]], n_boot: int) -> dict[str, Any]:
    gap = scenario_diffs(records, "local_repair", "adaptive")
    by_d: dict[int, dict[tuple, list[float]]] = defaultdict(dict)
    for k, v in gap.items():
        by_d[k[1]][k] = v
    repair_gap = {f"D{d}": _brief(boot_stat(ks, _mean_of(sorted(ks)), n_boot)) for d, ks in sorted(by_d.items())}
    tokens: dict[str, Any] = {}
    d0 = [r for r in finished(records) if r["disruption_level"] == 0]
    for s in STRATEGIES:
        t = [r["input_tokens"] + r["cached_input_tokens"] + r["output_tokens"] for r in d0 if r["strategy"] == s]
        tokens[s] = float(np.mean(t)) if t else None
    per: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in d0:
        per[(r["scenario_id"], r["model"])][r["strategy"]].append(
            r["input_tokens"] + r["cached_input_tokens"] + r["output_tokens"])
    paired = {}
    for a in ("local_repair", "react"):
        diffs = [np.mean(s[a]) - np.mean(s["adaptive"]) for s in per.values() if s.get(a) and s.get("adaptive")]
        if diffs:
            paired[f"{a}-adaptive"] = _brief(boot_stat({0: diffs}, _mean_of([0]), n_boot))
    return {"repair_gap": repair_gap, "tokens_d0": tokens, "tokens_d0_paired": paired}


def repeat_agreement(capped: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Over scenarios run more than once under the main caps: how often every run agreed."""
    per: dict[tuple, list[int]] = defaultdict(list)
    for r in finished(capped):
        per[(r["model"], r["strategy"], r["scenario_id"])].append(int(bool(r["success"])))
    rows: dict[tuple, list[list[int]]] = defaultdict(list)
    for (model, strategy, _), runs in per.items():
        if len(runs) > 1:
            rows[(model, strategy)].append(runs)
    out = []
    for (model, strategy), runs in sorted(rows.items()):
        out.append({
            "group": f"{model} {strategy}", "scenarios": len(runs),
            "runs": sum(len(x) for x in runs),
            "agree": sum(len(set(x)) == 1 for x in runs) / len(runs),
            "variance": float(np.mean([np.mean(x) * (1 - np.mean(x)) for x in runs])),
        })
    return out


# --- report -------------------------------------------------------------------------------

def _ci(s: "dict[str, Any] | None", spec: str = "+.2f") -> str:
    if not s or s.get("estimate") is None:
        return "-"
    lo, hi = s["ci95"] if s.get("ci95") else (float("nan"), float("nan"))
    return f"{format(s['estimate'], spec)} [{format(lo, spec)}, {format(hi, spec)}]"


def _p(p: "float | None") -> str:
    return "-" if p is None else f"{p:.4f}"


def counts(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by[(r["model"], r["strategy"])].append(r)
    return [{"group": f"{m} {s}", "episodes": len(rs), "infra": sum(bool(r.get("infrastructure_failure")) for r in rs),
             "reruns": sum(r.get("reruns") or 0 for r in rs)} for (m, s), rs in sorted(by.items())]


def success_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by: dict[tuple, list[int]] = defaultdict(list)
    for r in finished(records):
        by[(r["model"], cell(r), r["strategy"])].append(int(bool(r["success"])))
    order = {s: i for i, s in enumerate(STRATEGIES)}
    return [{"group": f"{m} L{c[0]}_D{c[1]} {s}", "n": len(v), "success": float(np.mean(v))}
            for (m, c, s), v in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1], order.get(kv[0][2], 9)))]


def hypotheses(records: list[dict[str, Any]], uncapped: list[dict[str, Any]], prices: dict[str, Any],
               n_boot: int, regression: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"h1": h1(records, n_boot), "h2": h2(records, n_boot), "h3": h3(records, n_boot),
                           "h3_uncapped": h3(uncapped, n_boot) if uncapped else None,
                           "h4": h4(records, prices, n_boot)}
    if regression:
        out["fit_two_way"] = fit_mixed(records, three_way=False)
        out["fit_three_way"] = fit_mixed(records, three_way=True)
        out["fit_fired"] = fit_mixed(records, three_way=False, disruption_key="disruptions_fired")
        if uncapped:
            out["fit_uncapped"] = fit_mixed(uncapped, three_way=False)
    longest = out["h3"]["length"]
    t1 = term(out.get("fit_two_way"), "[T.adaptive]", "C(disruptions)[T.3]")
    t3 = term(out.get("fit_two_way"), "[T.adaptive]", f"C(length)[T.{longest}]") if longest else None
    raw = {"H1": t1["p"] if t1 else None, "H2": out["h2"]["p"], "H3": t3["p"] if t3 else None,
           "H4": (out["h4"].get("list") or {}).get("p")}
    adj = holm(raw)
    pooled1, pooled2, pooled3 = out["h1"]["pooled"], out["h2"]["pooled"], out["h3"]["pooled"]
    unc3 = (out["h3_uncapped"] or {}).get("pooled")

    def big(s: "dict[str, Any] | None") -> bool:
        return bool(s and s.get("estimate") is not None and s["ci95"]
                    and s["estimate"] >= MIN_CHANGE and s["ci95"][0] > 0)

    list4 = out["h4"].get("list") or {}
    verdicts = {
        "H1": adj["H1"] is not None and adj["H1"] < ALPHA and big(pooled1),
        "H2": adj["H2"] is not None and adj["H2"] < ALPHA and bool(
            pooled2 and pooled2["ci95"] and -MARGIN < pooled2["ci95"][0] and pooled2["ci95"][1] < MARGIN),
        "H3": adj["H3"] is not None and adj["H3"] < ALPHA and big(pooled3) and big(unc3),
        "H4": adj["H4"] is not None and adj["H4"] < ALPHA and bool(list4.get("ci95") and list4["ci95"][1] < 1),
    }
    out["tests"] = {"terms": {"H1": t1, "H3": t3}, "p": raw, "holm": adj, "supported": verdicts}
    return out


def print_hypotheses(label: str, h: dict[str, Any]) -> None:
    print(f"\n=== hypotheses: {label} ===")
    print(f"H1  change in delta, 0 -> 3 disruptions (average over lengths): {_ci(h['h1']['pooled'])}")
    for L, s in h["h1"]["per_length"].items():
        print(f"      {L}: {_ci(s)}  (n={s['n']})")
    print(f"H2  delta at 0 disruptions (average over lengths): {_ci(h['h2']['pooled'])}  "
          f"equivalence margin +-{MARGIN:.2f}")
    print(f"H3  delta at the longest length L{h['h3']['length']} (average over disruptions): "
          f"{_ci(h['h3']['pooled'])}")
    for D, s in h["h3"]["per_disruption"].items():
        print(f"      {D}: {_ci(s)}  (n={s['n']})")
    if h.get("h3_uncapped"):
        print(f"    uncapped run: {_ci(h['h3_uncapped']['pooled'])}")
    for price in ("list", "caching"):
        s = h["h4"].get(price)
        print(f"H4  cost per success ratio, adaptive/ReAct, L{h['h4'].get('length')}, {price} price: "
              + ("no priced model" if not s else f"{_ci(s, '.3f')}  models={','.join(s['models'])}"))
    t = h["tests"]
    print(f"\n{'test':5} {'p':>8} {'Holm p':>8}  supported  term")
    for k in ("H1", "H2", "H3", "H4"):
        name = (t["terms"].get(k) or {}).get("name", "")
        print(f"{k:5} {_p(t['p'][k]):>8} {_p(t['holm'][k]):>8}  {str(t['supported'][k]):9}  {name}")
    for key, title in (("fit_two_way", "mixed model, two-way interactions (used for H1 and H3)"),
                       ("fit_three_way", "mixed model, full three-way"),
                       ("fit_fired", "sensitivity: two-way model on the fired disruption count"),
                       ("fit_uncapped", "uncapped run, two-way model")):
        fit = h.get(key)
        if fit is None:
            continue
        print(f"\n{title}\n  {fit['formula']}")
        if fit.get("error"):
            print(f"  fit failed: {fit['error']}")
            continue
        for name, v in fit["terms"].items():
            if "strategy" in name:
                print(f"  {name:70} {v['coef']:+7.2f}  sd {v['sd']:.2f}  p {_p(v['p'])}")


def print_secondary(sec: dict[str, Any]) -> None:
    print("\n=== secondary prediction (descriptive, no test) ===")
    for d, s in sec["repair_gap"].items():
        print(f"repair gap (local_repair - adaptive) at {d}: {_ci(s)}  (n={s['n']})")
    print("tokens per episode at 0 disruptions: "
          + ", ".join(f"{k} {'-' if v is None else f'{v:,.0f}'}" for k, v in sec["tokens_d0"].items()))
    for k, s in sec["tokens_d0_paired"].items():
        print(f"  paired {k}: {_ci(s, '+,.0f')}  (n={s['n']})")


def with_current_categories(records: list[dict[str, Any]], root: Path = ROOT) -> list[dict[str, Any]]:
    out = []
    for r in records:
        trace = None if r.get("success") or r.get("infrastructure_failure") else load_trace(r, root)
        out.append({**r, "failure_category": categorize(trace)} if trace else r)
    return out


def print_diagnostics(label: str, records: list[dict[str, Any]], per_cell: bool) -> None:
    print(f"\n=== diagnostics: {label} ===")
    grouped = groups(with_current_categories(records), per_cell)
    _table("behaviour", [
        ("group", "group", ""), ("n", "n", "d"), ("invalid", "invalid", ".1%"),
        ("writes/ep", "writes", ".1f"), ("reads/ep", "reads", ".1f"), ("excess", "excess", "+.1f"),
        ("revisions/ep", "revisions", ".1f"), ("progress", "progress", ".2f"),
        ("recovered", "recovery", ".1%"), ("fired", "fired", "d"), ("scheduled", "scheduled", "d"),
    ], [behaviour_row(g, rs) for g, rs in grouped])
    _table("budget and time", [
        ("group", "group", ""), ("n", "n", "d"), ("cap hits", "cap_hits", "d"), ("step cap", "step_cap", "d"),
        ("llm calls/ep", "llm_calls", ".1f"), ("tokens/ep", "tokens", ",.0f"), ("llm s/ep", "llm_s", ".1f"),
        ("tool s/ep", "tool_s", ".2f"), ("wall s/ep", "wall_s", ".1f"),
    ], [budget_row(g, rs) for g, rs in grouped])
    if all_uncapped(records):
        print("note: these episodes ran uncapped, so no token or action cap could be hit")
    _table("failures (categories recomputed from the traces)", [
        ("group", "group", ""), ("n", "n", "d"), ("success", "success", "d"),
        *[(c.replace("_", " "), c, "d") for c in CATEGORIES], ("uncategorised", "uncategorised", "d"),
        ("stale excl. step cap", "stale_no_step_cap", "d"),
    ], [failure_row(g, rs) for g, rs in grouped])
    _table("recovery cost (raw writes and tokens, no solver subtraction)", RECOVERY_COLUMNS,
           [recovery_row(g, rs) for g, rs in grouped])
    rows, _ = repair_rows(records)
    if rows:
        _table("local repair truncation", [
            ("cell", "cell", ""), ("episodes", "episodes", "d"), ("repairs", "repairs", "d"),
            ("capped", "capped", "d"), ("truncated", "truncated", "d"), ("cut share", "cut_share", ".2f"),
            ("steps cut", "steps_cut", "d"), ("episodes cut", "episodes_cut", "d"),
        ], rows)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if k != "boot"}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--set", dest="set_name", default="test", help="dev, pilot or test (default: test)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--per-cell", action="store_true", help="diagnostic tables per cell and strategy")
    ap.add_argument("--no-regression", action="store_true", help="skip the mixed models (faster)")
    ap.add_argument("--json", type=Path, default=None, help="also write the results here")
    args = ap.parse_args(argv)

    records, duplicates = load_records(args.folders, args.set_name)
    if not records:
        print("no records")
        return 0
    runs = split_runs(records)
    main_run, uncapped = runs["main"], runs["uncapped"]
    if not main_run and uncapped:
        print("note: no capped run in these records (a pilot?), so the uncapped run stands in for "
              "the main run, and the separate uncapped checks are skipped")
        main_run, uncapped = uncapped, []
    if duplicates:
        print(f"note: {duplicates} duplicate episode(s) ignored (the same four-tuple in two files)")
    prices = load_prices()
    models = sorted({r["model"] for r in main_run})
    print(f"set={args.set_name}  models={', '.join(models)}  main={len(main_run)}  "
          f"repeat={len(runs['repeat'])}  uncapped={len(uncapped)}  bootstrap={args.n_boot}")

    _table("episodes, infrastructure failures and reruns (main run)", [
        ("group", "group", ""), ("episodes", "episodes", "d"), ("infra", "infra", "d"), ("reruns", "reruns", "d"),
    ], counts(main_run))
    _table("success rate (main run)", [("group", "group", ""), ("n", "n", "d"), ("success", "success", ".2f")],
           success_rows(main_run))
    print("\npaired comparisons (main run, pooled over models)")
    for row in delta_table(main_run, args.n_boot):
        print(f"  {row['comparison']:22} {row['cell']:7} {_ci(row)}  (n={row['n']})")

    result: dict[str, Any] = {"set": args.set_name, "models": models, "n_boot": args.n_boot,
                              "counts": {k: len(v) for k, v in runs.items()}}
    result["pooled"] = hypotheses(main_run, uncapped, prices, args.n_boot, not args.no_regression)
    print_hypotheses("pooled over models" if len(models) > 1 else models[0], result["pooled"])
    if len(models) > 1:
        result["per_model"] = {}
        for m in models:
            h = hypotheses([r for r in main_run if r["model"] == m], [r for r in uncapped if r["model"] == m],
                           prices, args.n_boot, not args.no_regression)
            result["per_model"][m] = h
            print_hypotheses(m, h)

    result["secondary"] = secondary(main_run, args.n_boot)
    print_secondary(result["secondary"])
    capped = main_run + runs["repeat"] if runs["main"] else []
    result["repeat"] = repeat_agreement(capped)
    if result["repeat"]:
        _table("repeat runs: share of scenarios where every run agreed", [
            ("group", "group", ""), ("scenarios", "scenarios", "d"), ("runs", "runs", "d"),
            ("all agree", "agree", ".1%"), ("mean variance", "variance", ".3f"),
        ], result["repeat"])
    print_diagnostics("main run", main_run, args.per_cell)
    if uncapped:
        print_diagnostics("uncapped run", uncapped, args.per_cell)
    if args.json:
        args.json.write_text(json.dumps(_jsonable(result), indent=1) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
