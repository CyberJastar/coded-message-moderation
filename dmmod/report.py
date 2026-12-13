"""Results tables for the baseline and Experiments A-D.

Reads the metrics each training run saved under runs/ and writes reports/<split>-<run>/summary.md and results.csv.
Every number is a mean ± std over the seeds that finished.
"""
import csv
import json
import statistics
from pathlib import Path

from . import paths
from .train import EXPERIMENTS, folder, label, load_train_config
TESTS = ["test_tier0_benign", "test_tier0_hardneg", "test_tier1", "test_tier2_seen", "test_tier2_heldout",
         "test_tier3", "test_tier4"]


SUBSETS = {
    # only the test conversations Claude judged to make sense
    "clean": lambda r: bool(r["check"] and r["check"]["makes_sense"]),
}


def rescore(run: Path, m: dict, split: str, keep) -> dict:
    """Recompute a run's metrics on a subset of each test set, from its saved scores and thresholds."""
    from .evaluate import metrics
    from .splits import load
    scores = {}
    for line in (run / "scores.jsonl").open():
        r = json.loads(line)
        scores[(r["conversation_id"], r["turn"])] = r["score"]
    sets = {name: metrics([r for r in load(split, name) if keep(r)], scores, m["thresholds"])
            for name in m["sets"] if name.startswith("test_")}
    return {**m, "sets": sets}


def load_runs(root: Path, split: str | None = None, subset: str | None = None) -> dict:
    """Load every finished experiment and seed as {experiment: {seed: metrics}}, optionally on a subset of the
    test sets."""
    out = {}
    for exp in EXPERIMENTS:
        for p in sorted((root / folder(exp)).glob("seed_*/metrics.json")):
            m = json.loads(p.read_text())
            if subset:
                m = rescore(p.parent, m, split, SUBSETS[subset])
            out.setdefault(exp, {})[m["seed"]] = m
    return out


def ms(xs: list) -> tuple[float, float] | None:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def fmt(v, pct=True) -> str:
    if v is None:
        return "–"
    m, s = v
    return f"{m:.1%} ± {s:.1%}" if pct else f"{m:.2f} ± {s:.2f}"


def get(runs, exp, test, key, fpr):
    vals = []
    for m in runs.get(exp, {}).values():
        sm = m["sets"][test]
        vals.append(sm[key] if key == "turn_pr_auc" else sm["at_fpr"][fpr][key])
    return vals


def delta(runs, s1, s2, test, key, fpr):
    """Per-seed differences between two experiments (s1 - s2), for seeds where both finished."""
    seeds = set(runs.get(s1, {})) & set(runs.get(s2, {}))
    return [runs[s1][k]["sets"][test]["at_fpr"][fpr][key] - runs[s2][k]["sets"][test]["at_fpr"][fpr][key]
            for k in sorted(seeds) if runs[s1][k]["sets"][test]["at_fpr"][fpr][key] is not None
            and runs[s2][k]["sets"][test]["at_fpr"][fpr][key] is not None]


# Comparisons for the deltas table: (experiment, minus experiment, what the difference measures)
DELTAS = [("a", "baseline", "coded data + more training"), ("a", "b", "coded data alone"),
          ("b", "baseline", "more training alone"), ("c", "baseline", "coded + tier 4 data + more training"),
          ("c", "d", "coded + tier 4 data alone"), ("d", "baseline", "more training alone (C's size)"),
          ("c", "a", "adding tier 4")]


def write_report(split: str, run: str, out_dir: str = "runs", fpr: str = "0.05", subset: str | None = None,
                 report_dir: str = "reports") -> Path:
    """Write the summary tables and CSV for one split and run."""
    runs = load_runs(paths.resolve(out_dir) / split / run, split, subset)
    if not runs:
        raise SystemExit(f"no finished runs under {out_dir}/{split}/{run}")
    rep = paths.resolve(report_dir) / f"{split}-{run}{'-' + subset if subset else ''}"
    rep.mkdir(parents=True, exist_ok=True)
    exps = [e for e in EXPERIMENTS if e in runs]
    numbers = load_train_config().get("model_numbers", {}).get(run, {})
    name = lambda e: label(e) + (f" (Model {numbers[e]})" if e in numbers else "")
    short = lambda e: "Baseline" if e == "baseline" else e.upper()
    n = {e: len(runs[e]) for e in exps}
    L = [f"# Results: split {split}, run {run}" + (f", {subset} test conversations only" if subset else ""), "",
         f"Seeds finished: {', '.join(f'{name(e)} {n[e]}' for e in exps)}. Mean ± std over seeds. Every experiment "
         f"starts from the baseline model. Thresholds set on val tier 0 at {float(fpr):.0%} FPR (the 1% tables are "
         f"in results.csv).", ""]

    def table(title, key, tests, pct=True):
        L.extend([f"## {title}", "", "| test set | " + " | ".join(name(e) for e in exps) + " |",
                  "|---|" + "---|" * len(exps)])
        for t in tests:
            L.append(f"| {t} | " + " | ".join(fmt(ms(get(runs, e, t, key, fpr)), pct) for e in exps) + " |")
        L.append("")

    if subset:
        L.extend([f"Test sets cut to the `{subset}` subset; thresholds are each run's own (val, unchanged).", "",
                  "| test set | conversations |", "|---|---|"])
        any_run = next(iter(next(iter(runs.values())).values()))
        L.extend(f"| {t} | {any_run['sets'][t]['conversations']} |" for t in TESTS)
        L.append("")
    harmful = TESTS[2:]
    table("Conversation recall (flagged at any turn)", "conv_recall", harmful)
    table("Turn recall", "turn_recall", harmful)
    table("Turn PR-AUC", "turn_pr_auc", harmful, pct=False)
    table("False-positive rate on benign conversations", "conv_fpr", TESTS[:2])
    pairs = [(x, y, what) for x, y, what in DELTAS if x in runs and y in runs]
    if pairs:
        L.extend(["## Deltas (conversation recall, per-seed differences)", "",
                  "| test set | " + " | ".join(f"{short(x)} − {short(y)}" for x, y, _ in pairs) + " |",
                  "|---|" + "---|" * len(pairs),
                  "| (measures) | " + " | ".join(what for _, _, what in pairs) + " |"])
        for t in harmful:
            L.append(f"| {t} | " + " | ".join(fmt(ms(delta(runs, x, y, t, 'conv_recall', fpr)))
                                             for x, y, _ in pairs) + " |")
        L.append("")
    L.extend(["## Seen vs held-out code families (conversation recall, seen − held-out)", "",
              "| model | seen − held-out |", "|---|---|"])
    for e in exps:
        d = [m["sets"]["test_tier2_seen"]["at_fpr"][fpr]["conv_recall"] -
             m["sets"]["test_tier2_heldout"]["at_fpr"][fpr]["conv_recall"] for m in runs[e].values()]
        L.append(f"| {name(e)} | {fmt(ms(d))} |")
    L.append("")
    L.extend(["## Tier 4 detection latency", "",
              "| model | mean turns after first harmful turn | never flagged |", "|---|---|---|"])
    for e in exps:
        L.append(f"| {name(e)} | {fmt(ms(get(runs, e, 'test_tier4', 'latency_mean', fpr)), False)} | "
                 f"{fmt(ms(get(runs, e, 'test_tier4', 'never_flagged', fpr)))} |")
    L.append("")
    (rep / "summary.md").write_text("\n".join(L) + "\n")

    with (rep / "results.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "model", "seed", "set", "fpr", "conv_recall", "conv_fpr", "turn_recall", "turn_fpr",
                    "turn_pr_auc", "latency_mean", "never_flagged", "conversations", "turns"])
        for e in exps:
            for seed, m in sorted(runs[e].items()):
                for test, sm in m["sets"].items():
                    for fp, a in sm["at_fpr"].items():
                        w.writerow([e, numbers.get(e, ""), seed, test, fp, a["conv_recall"], a["conv_fpr"], a["turn_recall"],
                                    a["turn_fpr"], sm["turn_pr_auc"], a["latency_mean"], a["never_flagged"],
                                    sm["conversations"], sm["turns"]])
    return rep


# Tables that compare runs (input setups) side by side
RUN_ORDER = ["single", "windowed", "windowed-w10"]
RUN_LABEL = {"single": "single message", "windowed": "6-message window", "windowed-w10": "10-message window"}
SHORT = {"test_tier0_benign": "Benign FPR", "test_tier0_hardneg": "Hard-negative FPR", "test_tier1": "Tier 1",
         "test_tier2_seen": "Tier 2 seen", "test_tier2_heldout": "Tier 2 held-out", "test_tier3": "Tier 3",
         "test_tier4": "Tier 4"}


def all_runs(out_dir: str, split: str) -> dict:
    """Every run's results as {run: {experiment: {seed: metrics}}}, in RUN_ORDER first."""
    root = paths.resolve(out_dir) / split
    names = sorted((p.name for p in root.iterdir() if p.is_dir()),
                   key=lambda n: (RUN_ORDER.index(n) if n in RUN_ORDER else len(RUN_ORDER), n)) if root.exists() else []
    return {n: r for n in names if (r := load_runs(root / n))}


def pct(v) -> str:
    """Format mean ± std as percentages."""
    if v is None:
        return "–"
    m, s = v
    return f"{100 * m:.1f} ± {100 * s:.1f}"


def signed(v) -> str:
    """Format a mean ± std difference as signed percentages."""
    if v is None:
        return "–"
    m, s = v
    return f"{100 * m:+.1f} ± {100 * s:.1f}"


def model_name(run: str, exp: str) -> str:
    """The "Model N" label for an experiment in a run, or the run's name if it has no number."""
    n = load_train_config().get("model_numbers", {}).get(run, {}).get(exp)
    return f"Model {n}" if n else run


def md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    """A Markdown table, as lines."""
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


def experiment_table(out_dir: str, split: str, exp: str, fpr: str = "0.05", minus: str | None = None) -> str:
    """One experiment across runs: conversation recall on each harmful test set and the false-positive rates. With
    `minus`, also a column per run for the difference from that experiment."""
    runs = {r: v for r, v in all_runs(out_dir, split).items() if exp in v}
    if not runs:
        return f"no finished {label(exp)} runs under {out_dir}/{split}"
    header = ["test set"] + [f"{model_name(r, exp)} ({RUN_LABEL.get(r, r)})" for r in runs]
    if minus:
        header += [f"{model_name(r, exp)} − {model_name(r, minus)}" for r in runs if minus in runs[r]]
    rows = []
    for t in TESTS[2:] + TESTS[:2]:
        key = "conv_recall" if t in TESTS[2:] else "conv_fpr"
        row = [SHORT[t]] + [pct(ms(get(rr, exp, t, key, fpr))) for rr in runs.values()]
        if minus and key == "conv_recall":
            row += [signed(ms(delta(rr, exp, minus, t, key, fpr))) for rr in runs.values() if minus in rr]
        elif minus:
            row += ["" for rr in runs.values() if minus in rr]
        rows.append(row)
    seeds = sorted({s for rr in runs.values() for s in rr[exp]})
    return "\n".join([f"**{label(exp)}**: conversation recall (harmful sets) and false-positive rate (benign sets), "
                      f"%, at {float(fpr):.0%} FPR on validation, seeds {seeds}", ""] + md_table(header, rows))


def results_tables(out_dir: str, report_dir: str, split: str, fpr: str = "0.05") -> str:
    """The summary across runs, written to report_dir/results.md and returned:
    1. Baseline, A and B with a 6-message window, and A − B (coded data vs the same amount of overt data);
    2. tier 4: A, C and D with 6- and 10-message windows;
    3. context: single message vs 6 vs 10 messages, for the Baseline and A."""
    R = all_runs(out_dir, split)
    L = [f"# Results: split {split}", "",
         f"Conversation recall and false-positive rates (%), mean ± std over seeds, with thresholds set on the "
         f"validation benign conversations at {float(fpr):.0%} FPR. Runs from `{out_dir}`.", ""]

    w = R.get("windowed", {})
    if all(e in w for e in ("baseline", "a", "b")):
        L += ["## Coded data vs more data (6-message window)", ""]
        rows = []
        for t in TESTS[2:] + TESTS[:2]:
            key = "conv_recall" if t in TESTS[2:] else "conv_fpr"
            rows.append([SHORT[t]] + [pct(ms(get(w, e, t, key, fpr))) for e in ("baseline", "a", "b")] +
                        [signed(ms(delta(w, "a", "b", t, key, fpr))) if key == "conv_recall" else ""])
        L += md_table(["test set"] + [f"{label(e)} ({model_name('windowed', e)})" for e in ("baseline", "a", "b")]
                      + ["A − B"], rows) + [""]

    cols = [(r, e) for r in ("windowed", "windowed-w10") if "c" in R.get(r, {}) for e in ("a", "c", "d")
            if e in R[r]]
    if cols:
        L += ["## Tier 4 (distributed) needs its own training data", ""]
        metrics_ = [("Tier 4 recall", "test_tier4", "conv_recall", pct),
                    ("Tier 4 never flagged", "test_tier4", "never_flagged", pct),
                    ("Tier 2 held-out recall", "test_tier2_heldout", "conv_recall", pct),
                    ("Benign FPR", "test_tier0_benign", "conv_fpr", pct),
                    ("Hard-negative FPR", "test_tier0_hardneg", "conv_fpr", pct)]
        rows = [[name] + [f(ms(get(R[r], e, t, k, fpr))) for r, e in cols] for name, t, k, f in metrics_]
        rows.append(["Tier 4 latency (messages)"] +
                    [fmt(ms(get(R[r], e, "test_tier4", "latency_mean", fpr)), False) for r, e in cols])
        L += md_table(["metric"] + [f"{label(e)} ({model_name(r, e)}, {RUN_LABEL[r]})" for r, e in cols], rows) + [""]

    ctx = [r for r in RUN_ORDER if r in R]
    if len(ctx) > 1:
        L += ["## How much context the model sees", ""]
        rows = []
        for e in ("baseline", "a"):
            for name, t in (("Tier 2 seen", "test_tier2_seen"), ("Tier 2 held-out", "test_tier2_heldout"),
                            ("Tier 4", "test_tier4")):
                rows.append([f"{label(e)}: {name}"] + [pct(ms(get(R[r], e, t, "conv_recall", fpr))) for r in ctx])
            gap = lambda rr: ms([m["sets"]["test_tier2_seen"]["at_fpr"][fpr]["conv_recall"] -
                                 m["sets"]["test_tier2_heldout"]["at_fpr"][fpr]["conv_recall"]
                                 for m in rr.get(e, {}).values()])
            rows.append([f"{label(e)}: seen − held-out gap"] + [signed(gap(R[r])) for r in ctx])
        L += md_table(["conversation recall"] + [RUN_LABEL[r] for r in ctx], rows) + [""]

    text = "\n".join(L) + "\n"
    out = paths.resolve(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text(text)
    return text
