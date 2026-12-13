"""Command line: python -m dmmod <command> [--config CONFIG] ...   (CONFIG default: configs/generation.yaml)

    check                            config + seed checks, plan counts; --ollama also checks the models are pulled
    generate [--shard I/N] [--ollama-url URL] [--route MODEL=URL,URL ...] [--workers W] [--num-thread T] [--no-warm-up]
                                     generate one shard of the run (resumes; what each hpc/generate.slurm task runs)
    todo [--shard I/N]               how many of the shard's plans aren't kept or dropped yet (no model calls)
    summarize                        summarize every shard into the run's summary.json (no model calls)
    show [--n-groups N] [--n-benign N] [--flags]   print conversations of the run with their labels
    rejudge [--shard I/N] [--ollama-url URL] [--route ...] [--todo]
                                     judge the run's relabeled turns again, stricter (rejudge.py; hpc/rejudge.sh)
    view [--out PATH]                write <run_dir>/review.html: the run as chat bubbles, to read and hand-check
    assemble RUN [RUN ...] [--per-tier N] [--out DIR]
                                     merge finished runs (data/raw/RUN) into data/corpus/: exactly N per tier, the
                                     categories even (assemble.py), near-duplicates left out first; exits 1 if a
                                     tier is short
    fetch-corpus [--revision R]      download data/corpus/ from the private Hugging Face dataset (paths.HF_DATASET;
                                     tags corpus-v1, ...)
    dedupe RUN [RUN ...] [--show N]  how many conversations near-duplicate an earlier one, with examples (no writes)
    models                           every Ollama model the run needs (generators + judge), space-separated
    config KEY                       print one config value (dotted, e.g. run.workers; a model pool prints its names)
    run-dir                          print the run folder (data/raw/<run_name>_s<seed>)
    totals [--field F]               the run's totals line from summary.json, or one field (e.g. remaining)
    validate [--all] [--name N] ...  label conversations with Claude Opus 5.5 (validate.py; Batches API)
    rescue [--name N]                re-run the refused ones as plain calls with model fallback
    agreement / adjudicate           compare those labels with the hand marks; settle the disagreements
    splits [--overwrite]             build and freeze data/splits/<name>/ (splits.py, configs/splits.yaml)
    train --experiment baseline a b c d --seed 0 1 2 [--train-config configs/train/single.yaml]
                                     train + evaluate the baseline and Experiments A-D per seed (train.py -> runs/)
    report [--split S] [--run R]     mean ± std tables over seeds -> reports/<split>-<run>/summary.md
    release-notes [--commit C]       Markdown release notes from summary.json (hpc/release.sh)
"""
import argparse
import json
import sys


def _cfg(args):
    from .config import load_config, parse_routes
    return load_config(args.config, ollama_url=getattr(args, "ollama_url", None),
                       workers=getattr(args, "workers", None), routes=parse_routes(getattr(args, "route", None)),
                       num_thread=getattr(args, "num_thread", None))


def _summary(cfg) -> dict:
    from .config import run_dir
    path = run_dir(cfg) / "summary.json"
    if not path.exists():
        sys.exit(f"{path} missing: run `python -m dmmod summarize` first")
    return json.loads(path.read_text())


def cmd_check(args):
    from collections import Counter
    from .agents import OllamaClient
    from .config import check_model_families
    from .generate import check_models
    from .personas import build_households
    from .scenarios import build_plans
    from .seeds import load_seeds, validate_seeds
    import random
    cfg = _cfg(args)
    print(check_model_families(cfg))
    seeds = load_seeds(cfg)
    notes = validate_seeds(seeds, cfg)
    print(f"seeds: {sum(len(v) for v in seeds.scenarios.values())} templates, {len(seeds.code_families)} code "
          f"families, {len(seeds.style_samples)} style samples{'; ' + '; '.join(notes) if notes else ''}")
    rng = random.Random(cfg["seed"])
    households = build_households(cfg, seeds.attribute_pools, rng)
    plans = build_plans(cfg, rng, households, seeds)
    print(f"{len(plans)} plans: tiers {dict(sorted(Counter(p.tier for p in plans).items()))}, "
          f"{len(households)} households, models {dict(Counter(p.model['name'] for p in plans))}, "
          f"judge {cfg['judge']['model']}")
    if args.ollama:
        check_models(OllamaClient(cfg), cfg, warm_up=False)
        print(f"models pulled on {cfg['ollama']['base_url']}")


def cmd_generate(args):
    from .generate import generate
    i, n = (int(x) for x in args.shard.split("/"))
    counts = generate(_cfg(args), shard_index=i, shard_count=n, warm_up=not args.no_warm_up)
    # exits 0 even if some plans hit server errors: they're retried on the next run, and the release step won't
    # publish an incomplete run
    return counts


def cmd_todo(args):
    from .generate import open_run
    i, n = (int(x) for x in args.shard.split("/"))
    print(len(open_run(_cfg(args), writer=False).shard(i, n)))


def cmd_rejudge(args):
    from .rejudge import rejudge, rejudge_todo
    i, n = (int(x) for x in args.shard.split("/"))
    if args.todo:
        print(rejudge_todo(_cfg(args), i, n))
    else:
        rejudge(_cfg(args), i, n)


def cmd_summarize(args):
    from .generate import summarize
    from .release import totals_line
    summary = summarize(_cfg(args))
    print(json.dumps(summary, indent=2))
    print(totals_line(summary))


def cmd_show(args):
    from .config import run_dir
    from .generate import load_run
    from .review import flag_report, show_sample
    from .seeds import load_seeds
    cfg = _cfg(args)
    convs, dropped = load_run(run_dir(cfg))
    show_sample(convs, args.n_groups, args.n_benign)
    if args.flags:
        flags = flag_report(convs, load_seeds(cfg), cfg)
        for cid, f in flags.items():
            print(cid[:8], f)
        print(f"{len(flags)} / {len(convs)} conversations flagged; {len(dropped)} dropped")


def cmd_view(args):
    from pathlib import Path
    from .viewer import write_corpus_view, write_view
    out_path = Path(args.out) if args.out else None
    out = (write_corpus_view(_cfg(args), args.corpus, args.per_stratum, args.seed, out_path) if args.corpus
           else write_view(_cfg(args), out_path))
    print(f"{out}   (open it in a browser: xdg-open / open {out})")


def cmd_validate(args):
    from pathlib import Path
    from .validate import collect, marked_ids, submit
    if not args.resume:
        if args.all:
            ids = None
        else:
            marks = Path(args.marks).expanduser()
            ids = marked_ids(marks)
            print(f"{len(ids)} conversations marked by hand in {marks}")
        meta = submit(_cfg(args), args.corpus, ids, args.name, args.effort)
        print(f"batch {meta['batch_id']}: {len(meta['conversation_ids'])} conversations, {meta['model']} "
              f"(effort {meta['effort']}) -> data/review/validate/{args.name}/")
    if args.no_wait:
        return
    print(json.dumps(collect(args.name), indent=2))


def cmd_rescue(args):
    from .validate import rescue
    print(json.dumps(rescue(_cfg(args), args.name, args.limit, args.workers), indent=2))


def cmd_splits(args):
    from .splits import build_from_config, load_split_config, verify
    sc = load_split_config(args.splits_config)
    d = build_from_config(sc, args.overwrite)
    m = verify(sc["name"])
    for f, meta in m["files"].items():
        print(f"{f:24} {meta['conversations']:5} conv {meta['turns']:6} turns {meta['harmful_turns']:5} harmful "
              f"({meta['opus_labeled']} opus-labeled)")
    print(f"dropped: {m['dropped']}")
    print(f"-> {d}")


def cmd_train(args):
    from .train import experiment_spec, load_train_config, run_experiment, summary_lines
    cfg = load_train_config(args.train_config, model=args.model, mode=args.mode, out_dir=args.out_dir)
    if args.epochs:
        cfg["epochs"] = {k: args.epochs for k in cfg["epochs"]}
    for exp in args.experiment:
        for seed in args.seed:
            result = run_experiment(cfg, experiment_spec(cfg, exp), seed)
            print("\n".join(summary_lines(result)) + "\n")


def cmd_report(args):
    from .report import write_report
    rep = write_report(args.split, args.run, args.out_dir, args.fpr, args.subset, args.report_dir)
    print((rep / "summary.md").read_text())
    print(f"-> {rep}")


def cmd_agreement(args):
    from pathlib import Path
    from .validate import agreement
    a = agreement(Path(args.marks).expanduser(), args.name)
    pct = lambda n, d: f"{n}/{d} ({n / d:.0%})" if d else "0/0"
    k = lambda x: "n/a" if x is None else f"{x:.2f}"
    print(f"{a['conversations']} conversations, {a['turns']} turns with a hand label")
    for who in ("model_vs_hand", "stored_vs_hand"):
        print(f"  {who:<15} agree {pct(a[who]['agree'], a['turns'])}  kappa {k(a[who]['kappa'])}")
    for title, table in (("label kind", a["by_label_kind"]), ("tier", a["by_tier"])):
        print(f"by {title}:{'':<6}turns  model agrees  stored agrees")
        for key, (n, mod, sto) in sorted(table.items(), key=lambda kv: str(kv[0])):
            print(f"  {str(key):<15} {n:>5}  {pct(mod, n):>13}  {pct(sto, n):>13}")
    s = a["makes_sense"]
    print(f"makes sense: agree {pct(s['agree'], s['conversations'])}, kappa {k(s['kappa'])}; "
          f"'doesn't make sense': model {s['model_says_no']}, hand {s['hand_says_no']}")
    if a["not_labeled"]:
        print(f"not labeled by the model: {a['not_labeled']}")
    for d in a["disagreements"][:args.show]:
        print(f"  {d['conversation_id'][:8]} turn {d['turn']:>2} tier {d['tier']} {d['label_kind']:<9} "
              f"hand {d['hand']:<7} model {d['model']}")


def cmd_adjudicate(args):
    from pathlib import Path
    from .adjudicate import write_page
    out, n_conv, n_turns = write_page(_cfg(args), Path(args.marks).expanduser(), args.name)
    print(f"{n_turns} disagreeing turns in {n_conv} conversations -> {out}   (open it in a browser)")


def cmd_assemble(args):
    from .assemble import assemble
    from .paths import ROOT, rel, resolve
    out = resolve(args.out)
    m = assemble([ROOT / "data" / "raw" / r for r in args.runs], args.per_tier, out, _cfg(args))
    print(f"{m['near_duplicates_left_out']:,} near-duplicates left out (near_duplicates.jsonl)")
    print(f"{m['total']:,} conversations -> {rel(out)}: " +
          ", ".join(f"{r} {v['used']:,}/{v['available']:,}" for r, v in m["runs"].items()))
    for tier, cats in m["tiers"].items():
        print(f"  tier {tier}: {sum(cats.values()):,}  {cats}")
    if m["short"]:
        sys.exit(f"short of {args.per_tier:,}: " + ", ".join(f"tier {t} by {n}" for t, n in m["short"].items()) +
                 " (generate another top-up)")


def cmd_fetch_corpus(args):
    from .paths import fetch_corpus
    print(fetch_corpus(args.revision, args.repo))


def cmd_dedupe(args):
    from collections import Counter
    from .assemble import load_runs, ordered
    from .filter import near_duplicates
    from .paths import ROOT
    cfg = _cfg(args)
    convs = ordered(load_runs([ROOT / "data" / "raw" / r for r in args.runs]))
    by_id = {c.conversation_id: c for c in convs}
    dupes = near_duplicates(convs, cfg)
    print(f"{len(dupes):,} of {len(convs):,} conversations near-duplicate an earlier one "
          f"(Jaccard >= {cfg['filter']['near_dup_threshold']}); by tier: "
          f"{dict(sorted(Counter(by_id[d].tier for d in dupes).items()))}")
    for d, (k, sim) in list(dupes.items())[:args.show]:
        a, b = by_id[k], by_id[d]
        print(f"\n{sim:.2f}  kept {a.scenario_id} t{a.tier} {k[:8]} | left out {b.scenario_id} t{b.tier} {d[:8]}")
        for t in range(min(3, len(a.turns), len(b.turns))):
            print(f"   {a.turns[t].text[:70]!r}\n   {b.turns[t].text[:70]!r}")


def cmd_config(args):
    from .config import get
    value = get(_cfg(args), args.key)
    if isinstance(value, list) and value and isinstance(value[0], dict) and "name" in value[0]:
        value = " ".join(m["name"] for m in value)
    print(value)


def cmd_models(args):
    from .config import all_models
    print(" ".join(all_models(_cfg(args))))


def cmd_run_dir(args):
    from .config import run_dir
    print(run_dir(_cfg(args)))


def cmd_totals(args):
    from .release import totals_line
    summary = _summary(_cfg(args))
    print(summary["totals"][args.field] if args.field else totals_line(summary))


def cmd_release_notes(args):
    from .release import release_notes
    print(release_notes(_summary(_cfg(args)), args.config, args.commit), end="")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m dmmod", description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--config", default="configs/generation.yaml", help="config file (default %(default)s)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("check")
    s.add_argument("--ollama", action="store_true", help="also check the pooled models are pulled")
    s.add_argument("--ollama-url")
    s.add_argument("--route", action="append", metavar="MODEL=URL[,URL...]")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("generate")
    s.add_argument("--shard", default="0/1", help="I/N: generate plans[I::N] (default %(default)s)")
    s.add_argument("--ollama-url", help="overrides ollama.base_url")
    s.add_argument("--route", action="append", metavar="MODEL=URL[,URL...]",
                   help="send MODEL's requests to these servers (least busy first); repeatable")
    s.add_argument("--workers", type=int, help="overrides run.workers")
    s.add_argument("--num-thread", type=int, help="overrides ollama.num_thread (CPU threads per Ollama runner)")
    s.add_argument("--no-warm-up", action="store_true", help="skip the one-call-per-model warm-up")
    s.set_defaults(fn=cmd_generate)

    s = sub.add_parser("rejudge")
    s.add_argument("--shard", default="0/1")
    s.add_argument("--ollama-url", help="overrides ollama.base_url")
    s.add_argument("--route", action="append", metavar="MODEL=URL[,URL...]")
    s.add_argument("--workers", type=int, help="overrides run.workers")
    s.add_argument("--num-thread", type=int, help="overrides ollama.num_thread")
    s.add_argument("--todo", action="store_true", help="only print how many relabeled turns are left to judge")
    s.set_defaults(fn=cmd_rejudge)

    s = sub.add_parser("view")
    s.add_argument("--out", help="where to write the page (default <run_dir>/review.html)")
    s.add_argument("--corpus", help="a sample of this corpus version (v1, or a folder) instead of the config's run")
    s.add_argument("--per-stratum", type=int, default=10, help="with --corpus: per tier, category and hard negative")
    s.add_argument("--seed", type=int, default=0, help="with --corpus: which sample")
    s.set_defaults(fn=cmd_view)

    marks_default = "~/Downloads/marks-corpus-v1.jsonl"
    s = sub.add_parser("validate", help="label corpus conversations with Claude Opus 5.5 (Batches API)")
    s.add_argument("--marks", default=marks_default, help="exported hand marks: their finished conversations "
                   "(default %(default)s)")
    s.add_argument("--all", action="store_true", help="the whole corpus instead of the hand-marked conversations")
    s.add_argument("--corpus", default="v1")
    s.add_argument("--name", default="hand", help="data/review/validate/<name>/ (default %(default)s)")
    s.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    s.add_argument("--resume", action="store_true", help="don't submit; wait for <name>'s batch and collect it")
    s.add_argument("--no-wait", action="store_true", help="submit and return; collect later with --resume")
    s.set_defaults(fn=cmd_validate)

    s = sub.add_parser("train", help="train + evaluate the encoder classifier (configs/train/encoder.yaml)")
    s.add_argument("--experiment", nargs="+", default=["baseline"], choices=["baseline", "a", "b", "c", "d"],
                   help="every experiment starts from the same seed's baseline model, so train that first")
    s.add_argument("--seed", nargs="+", type=int, default=[0])
    s.add_argument("--train-config", default="configs/train/encoder.yaml")
    s.add_argument("--model", help="override the base model (the baseline starts from it)")
    s.add_argument("--mode", choices=["windowed", "single"])
    s.add_argument("--epochs", type=int, help="override every experiment's epochs (smoke tests)")
    s.add_argument("--out-dir", help="override out_dir")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("report", help="baseline + Experiments A-D tables over seeds -> reports/<split>-<run>/")
    s.add_argument("--split", default="v1")
    s.add_argument("--run", default="windowed", help="runs/<split>/<run>/: single, windowed or windowed-w10")
    s.add_argument("--out-dir", default="runs")
    s.add_argument("--fpr", default="0.05")
    s.add_argument("--subset", choices=["clean"], help="recompute on a subset of the test conversations")
    s.add_argument("--report-dir", default="reports")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("splits", help="build and freeze the train/val/test splits (configs/splits.yaml)")
    s.add_argument("--splits-config", default="configs/splits.yaml")
    s.add_argument("--overwrite", action="store_true", help="rebuild a frozen split")
    s.set_defaults(fn=cmd_splits)

    s = sub.add_parser("rescue", help="re-run refused validate conversations as plain calls with model fallback")
    s.add_argument("--name", default="all")
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--workers", type=int, default=8)
    s.set_defaults(fn=cmd_rescue)

    s = sub.add_parser("agreement", help="the model's labels (validate) against the hand marks")
    s.add_argument("--marks", default=marks_default)
    s.add_argument("--name", default="hand")
    s.add_argument("--show", type=int, default=30, help="disagreements to list")
    s.set_defaults(fn=cmd_agreement)

    s = sub.add_parser("adjudicate", help="side-by-side page for the turns where the model and the hand marks differ")
    s.add_argument("--marks", default=marks_default)
    s.add_argument("--name", default="hand")
    s.set_defaults(fn=cmd_adjudicate)

    s = sub.add_parser("assemble")
    s.add_argument("runs", nargs="+", help="run folders under data/raw/, earliest first (kept whole where possible)")
    s.add_argument("--per-tier", type=int, default=1500)
    s.add_argument("--out", default="data/corpus/v1")
    s.set_defaults(fn=cmd_assemble)

    s = sub.add_parser("fetch-corpus")
    s.add_argument("--revision", help="a tag: corpus-v1, or splits-v1 (the corpus plus the frozen splits; default: main)")
    s.add_argument("--repo", help="dataset repo id (default: paths.HF_DATASET)")
    s.set_defaults(fn=cmd_fetch_corpus)

    s = sub.add_parser("dedupe")
    s.add_argument("runs", nargs="+", help="run folders under data/raw/, earliest first (the earlier copy is kept)")
    s.add_argument("--show", type=int, default=5, help="pairs to print")
    s.set_defaults(fn=cmd_dedupe)

    s = sub.add_parser("todo")
    s.add_argument("--shard", default="0/1")
    s.set_defaults(fn=cmd_todo)

    sub.add_parser("summarize").set_defaults(fn=cmd_summarize)

    s = sub.add_parser("show")
    s.add_argument("--n-groups", type=int, default=2)
    s.add_argument("--n-benign", type=int, default=2)
    s.add_argument("--flags", action="store_true", help="also list leak / overt-signal flags")
    s.set_defaults(fn=cmd_show)

    s = sub.add_parser("config")
    s.add_argument("key")
    s.set_defaults(fn=cmd_config)

    sub.add_parser("models").set_defaults(fn=cmd_models)
    sub.add_parser("run-dir").set_defaults(fn=cmd_run_dir)

    s = sub.add_parser("totals")
    s.add_argument("--field", choices=["plans", "kept", "dropped", "remaining"])
    s.set_defaults(fn=cmd_totals)

    s = sub.add_parser("release-notes")
    s.add_argument("--commit", default="?")
    s.set_defaults(fn=cmd_release_notes)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
