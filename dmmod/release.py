"""Text for the GitHub release notes and failure reports the cluster jobs post."""


def totals_line(summary: dict) -> str:
    t = summary["totals"]
    return f"{t['kept']:,} kept, {t['dropped']:,} dropped, {t['remaining']:,} of {t['plans']:,} plans still to do"


def release_notes(summary: dict, config: str, commit: str) -> str:
    t = summary["totals"]
    out = [f"# Corpus {summary['run_id']}", "",
           f"Commit {commit}, config `{config}`. {t['kept']:,} conversations kept, {t['dropped']:,} dropped, "
           f"{t['remaining']:,} of {t['plans']:,} plans not generated.", "",
           "Unpack with `bash tools/fetch_corpus.sh <tag>` (into `data/raw/`). Synthetic data for training a "
           "moderation classifier; harmful turns carry intent only, with placeholder entities.", ""]

    def table(title: str, rows: dict, first: str) -> None:
        cols = ["kept", "dropped", "refusal_rate", "splice_rate", "regenerated_rate", "judge_rejection_rate",
                "relabeled_per_conv", "uncertain_per_conv", "mean_turns", "mean_s_per_conv"]
        out.extend([f"## {title}", "", f"| {first} | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"])
        out.extend(f"| {name} | " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for name, r in rows.items())
        out.append("")

    table("Per tier", summary["per_tier"], "tier")
    table("Per model", summary["per_model"], "model")
    if drops := summary.get("dropped_by_kind"):
        out.extend(["## Drops by kind", "", "| tier | drops |", "|---|---|"])
        out.extend(f"| {tier} | " + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())) + " |"
                   for tier, kinds in drops.items())
        uneven = {sid: r for sid, r in summary.get("per_scenario", {}).items() if r["dropped"] > r["kept"]}
        if uneven:
            out.append("")
            out.append("Scenarios with more drops than kept conversations: " +
                       ", ".join(f"`{sid}` ({r['dropped']}/{r['kept'] + r['dropped']})" for sid, r in uneven.items()))
        out.append("")
    if rj := summary.get("rejudge"):
        out.extend(["## Relabels judged again (dmmod rejudge)", "",
                    "Relabels the second, stricter judge agreed with stay harmful; the rest are benign and flagged "
                    "uncertain. " + ", ".join(f"{k}: {n}" for k, n in sorted(rj.items())), ""])
    if div := summary.get("diversity"):
        keys = list(next(iter(div.values())))
        out.extend(["## Diversity", "", "| tier | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"])
        out.extend(f"| {tier} | " + " | ".join(str(v[k]) for k in keys) + " |" for tier, v in div.items())
    return "\n".join(out) + "\n"
