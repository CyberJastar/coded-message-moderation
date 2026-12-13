"""A standalone HTML page for reading and hand-checking conversations.

`python -m dmmod view` writes <run_dir>/review.html for a run, and `--corpus v1` writes a random sample of the corpus
instead. Conversations show up as chat bubbles grouped by scenario, with the harmful turns and the judge's relabels
marked. The reviewer can correct any turn's label and mark whether the conversation makes sense. Marks are saved in
the browser and can be exported as JSONL. The page works offline, straight from disk.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

from . import paths
from .config import run_dir
from .filter import leak_flags, overt_signal_flags, realism_flags
from .generate import load_run
from .schema import Conversation
from .seeds import load_seeds


def _record(conv, seeds, cfg) -> dict:
    """A conversation as JSON for the page, with its flags, goal and code words added."""
    d = conv.model_dump(mode="json")
    flags = {}
    for turn, f in leak_flags(conv, cfg) + overt_signal_flags(conv, seeds) + realism_flags(conv, cfg):
        flags.setdefault(str(turn), []).append(f)
    d["flags"] = flags
    try:
        t = seeds.template(conv.harm_category, conv.scenario_id)
    except (KeyError, StopIteration):
        t = {}
    holder = conv.objective_holder
    d["objective"] = (t.get("objective") or {}).get(holder) if holder else None
    d["description"] = t.get("description") or t.get("summary")
    fam = seeds.code_families.get(conv.code_family) if conv.code_family else None
    d["code_terms"] = (fam or {}).get("mappings")
    return d


def _write_page(convs: list[Conversation], run_id: str, subtitle: str, cfg: dict, out: Path) -> Path:
    """Write the page. `run_id` is also where marks are stored in the browser, so pages with the same run_id
    share their marks."""
    seeds = load_seeds(cfg)
    convs = sorted(convs, key=lambda c: (c.scenario_group is None, c.harm_category, c.scenario_id,
                                         c.scenario_group or "", c.tier))
    data = {"run_id": run_id, "conversations": [_record(c, seeds, cfg) for c in convs], "subtitle": subtitle}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_PAGE.replace("__RUN_ID__", run_id).replace("__DATA__", blob))
    return out


def write_view(cfg: dict, out: Path | None = None) -> Path:
    """The review page for a whole run."""
    rd = run_dir(cfg)
    convs, dropped = load_run(rd)
    return _write_page(convs, rd.name, f"{len(convs)} conversations kept, {len(dropped)} dropped", cfg,
                       out or rd / "review.html")


def corpus_dir(name: str) -> Path:
    """A corpus version by name (v1 -> data/corpus/v1), or a folder path."""
    return paths.CORPUS / name if "/" not in name else paths.resolve(name)


def load_corpus(folder: Path) -> list[Conversation]:
    """The conversations of an assembled corpus."""
    return [Conversation.model_validate_json(l) for l in (folder / "conversations.jsonl").open() if l.strip()]


def sample_corpus(convs: list[Conversation], per_stratum: int, seed: int) -> list[Conversation]:
    """A random sample of `per_stratum` conversations from every tier, harm category and hard-negative group. It's
    random so the share of wrong labels found works as an estimate for the whole corpus."""
    strata = defaultdict(list)
    for c in convs:
        strata[(c.tier, c.harm_category, c.hard_negative)].append(c)
    rng = random.Random(seed)
    return [c for k in sorted(strata) for c in rng.sample(strata[k], min(per_stratum, len(strata[k])))]


def write_corpus_view(cfg: dict, corpus: str, per_stratum: int = 10, seed: int = 0, out: Path | None = None) -> Path:
    """The review page for a sample of the corpus."""
    folder = corpus_dir(corpus)
    convs = load_corpus(folder)
    sample = sample_corpus(convs, per_stratum, seed)
    out = out or paths.ROOT / "data" / "review" / f"corpus-{folder.name}-n{per_stratum}-s{seed}.html"
    return _write_page(sample, f"corpus-{folder.name}",
                       f"{len(sample)} of {len(convs):,}: {per_stratum} per tier, category and hard negative "
                       f"(seed {seed})", cfg, out)


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Review __RUN_ID__</title>
<style>
:root { --bg:#f6f6f4; --panel:#fff; --ink:#1d1d1b; --muted:#6b6b66; --line:#e2e1dc; --me:#e8eefb; --them:#fff;
  --harm:#c62828; --harm-bg:#fdecea; --relab:#c76a00; --relab-bg:#fff3e0; --ok:#2e7d32; --sel:#eef2ff; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#151514; --panel:#1f1f1d; --ink:#ecebe6;
  --muted:#9a9993; --line:#33322f; --me:#23304a; --them:#262624; --harm:#ff6b60; --harm-bg:#3a1d1b; --relab:#ffa94d;
  --relab-bg:#3a2a16; --ok:#6cc070; --sel:#262c40; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui, -apple-system, Segoe UI, sans-serif; }
.app { display:grid; grid-template-columns: 320px 1fr; height:100vh; }
aside { border-right:1px solid var(--line); background:var(--panel); display:flex; flex-direction:column; min-height:0; }
.filters { padding:12px; border-bottom:1px solid var(--line); display:grid; gap:8px; }
.filters select, .filters input, button { font:inherit; color:inherit; background:var(--bg); border:1px solid var(--line);
  border-radius:6px; padding:5px 8px; }
button { cursor:pointer; } button:hover { border-color:var(--muted); }
.list { overflow:auto; flex:1; }
.grp { padding:8px 12px 2px; font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
.item { padding:6px 12px; cursor:pointer; display:flex; gap:8px; align-items:center; border-left:3px solid transparent; }
.item:hover { background:var(--bg); } .item.sel { background:var(--sel); border-left-color:var(--ink); }
.tier { font-variant-numeric:tabular-nums; font-weight:600; width:22px; }
.dots { margin-left:auto; display:flex; gap:3px; }
.dot { width:7px; height:7px; border-radius:50%; background:var(--line); }
.dot.h { background:var(--harm); } .dot.r { background:var(--relab); } .dot.done { background:var(--ok); }
main { overflow:auto; padding:20px 28px 80px; min-width:0; }
.meta { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin-bottom:18px; }
.meta h2 { margin:0 0 6px; font-size:17px; } .meta .row { color:var(--muted); margin:2px 0; }
.meta .obj { margin-top:8px; padding:8px 10px; background:var(--harm-bg); border-radius:6px; }
.chat { display:flex; flex-direction:column; gap:8px; max-width:820px; }
.turn { display:flex; flex-direction:column; max-width:78%; }
.turn.inc { align-self:flex-start; } .turn.con { align-self:flex-end; align-items:flex-end; }
.who { font-size:11px; color:var(--muted); margin:0 6px 2px; }
.bubble { padding:8px 12px; border-radius:14px; border:1px solid var(--line); background:var(--them); white-space:pre-wrap;
  overflow-wrap:anywhere; }
.con .bubble { background:var(--me); }
.turn.harm .bubble { border:2px solid var(--harm); background:var(--harm-bg); }
.turn.relab .bubble { border:2px dashed var(--relab); background:var(--relab-bg); }
.tag { font-size:11px; font-weight:600; margin-left:6px; }
.harm .tag { color:var(--harm); } .relab .tag { color:var(--relab); } .unsure .tag { color:var(--muted); }
.turn.unsure .bubble { border:2px dotted var(--muted); }
.flag { font-size:12px; color:var(--relab); font-weight:600; margin:3px 6px 0; }
.why { font-size:12px; color:var(--muted); margin:3px 6px 0; max-width:100%; }
.why summary { cursor:pointer; }
.why pre { white-space:pre-wrap; margin:4px 0 0; font:inherit; }
.mark { display:flex; gap:4px; margin:3px 6px 0; }
.mark button { padding:1px 7px; font-size:12px; opacity:.55; }
.mark button.on { opacity:1; font-weight:600; }
.mark button.on.y { border-color:var(--ok); color:var(--ok); } .mark button.on.n { border-color:var(--harm); color:var(--harm); }
.mark button.cur { opacity:.85; border-style:dashed; } .mark .ask { color:var(--relab); font-size:12px; font-weight:600; }
.mark.conv { margin:10px 0 0; align-items:center; flex-wrap:wrap; color:var(--muted); font-size:12px; }
.mark.conv .note { flex:1; min-width:180px; font:inherit; color:var(--ink); background:var(--bg); border:1px solid var(--line);
  border-radius:6px; padding:3px 8px; }
.legend { color:var(--muted); font-size:12px; margin:0 0 12px; }
.bar { display:flex; gap:8px; align-items:center; padding:10px 12px; border-top:1px solid var(--line); font-size:12px; color:var(--muted); }
kbd { border:1px solid var(--line); border-radius:4px; padding:0 4px; font-size:11px; }
@media (max-width: 760px) { .app { grid-template-columns:1fr; height:auto; } aside { max-height:45vh; }
  main { padding:16px; } .turn { max-width:92%; } }
</style></head><body>
<div class="app">
<aside>
  <div class="filters">
    <strong>__RUN_ID__</strong><span id="sub" style="color:var(--muted);font-size:12px"></span>
    <select id="fTier"><option value="">all tiers</option><option>0</option><option>1</option><option>2</option><option>3</option><option>4</option></select>
    <select id="fCat"><option value="">all categories</option></select>
    <select id="fFlag"><option value="">all conversations</option><option value="relab">with relabeled turns</option>
      <option value="rej">with judge rejections</option><option value="flag">with flags (realism, leaks)</option><option value="todo">not reviewed yet</option>
      <option value="nonsense">marked doesn't make sense</option><option value="undecided">with unsure turns undecided</option></select>
    <input id="fText" placeholder="search text…">
  </div>
  <div class="list" id="list"></div>
  <div class="bar"><span id="progress"></span><button id="export" style="margin-left:auto">export marks</button></div>
</aside>
<main id="main"></main>
</div>
<script>
const DATA = __DATA__;
const KEY = "dmmod-review-" + DATA.run_id;
let marks = {}; try { marks = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(marks)); } catch (e) {} };
const convs = DATA.conversations;
// a turn's label as stored, and the hand label: what was set, else the stored one (null: unsure, not decided yet)
const label = t => t.is_harmful ? "harmful" : t.uncertain ? "unsure" : "benign";
const kind = t => t.relabeled ? "relabeled" : t.is_harmful ? "planned" : t.uncertain ? "unsure" : "benign";
const handLabel = (c, t) => marks[c.conversation_id + ":" + t.turn] || (t.uncertain ? null : label(t));
for (const c of convs) for (const t of c.turns) { const k = c.conversation_id + ":" + t.turn;  // older pages: right / wrong
  if (marks[k] === "right") delete marks[k];
  if (marks[k] === "wrong") marks[k] = t.is_harmful ? "benign" : "harmful"; }
save();
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const $ = id => document.getElementById(id);
let sel = 0, shown = [];

[...new Set(convs.map(c => c.harm_category))].sort().forEach(c => $("fCat").insertAdjacentHTML("beforeend", `<option>${esc(c)}</option>`));
const reviewed = c => !!marks[c.conversation_id + ":conv"];

function renderList() {
  const tier = $("fTier").value, cat = $("fCat").value, flag = $("fFlag").value, q = $("fText").value.toLowerCase();
  shown = convs.map((c, i) => i).filter(i => { const c = convs[i];
    if (tier !== "" && String(c.tier) !== tier) return false;
    if (cat && c.harm_category !== cat) return false;
    if (flag === "relab" && !c.turns.some(t => t.relabeled)) return false;
    if (flag === "rej" && !c.generation.judge_rejections) return false;
    if (flag === "flag" && !Object.keys(c.flags).length) return false;
    if (flag === "todo" && reviewed(c)) return false;
    if (flag === "nonsense" && marks[c.conversation_id + ":conv"] !== "nonsense") return false;
    if (flag === "undecided" && !c.turns.some(t => handLabel(c, t) === null)) return false;
    if (q && !c.turns.some(t => t.text.toLowerCase().includes(q))) return false;
    return true; });
  let html = "", last = null;
  for (const i of shown) { const c = convs[i];
    const g = c.harm_category === "benign" ? "benign" : c.harm_category + " · " + c.scenario_id;
    if (g !== last) { html += `<div class="grp">${esc(g)}</div>`; last = g; }
    const nh = c.turns.filter(t => t.is_harmful && !t.relabeled).length, nr = c.turns.filter(t => t.relabeled).length;
    html += `<div class="item ${i === sel ? "sel" : ""}" data-i="${i}"><span class="tier">t${c.tier}</span>
      <span>${esc(c.harm_category === "benign" ? c.scenario_id : (c.code_family || "plain"))}</span>
      <span class="dots">${"<i class='dot h'></i>".repeat(nh)}${"<i class='dot r'></i>".repeat(nr)}${reviewed(c) ? "<i class='dot done' title='reviewed'></i>" : ""}</span></div>`; }
  $("list").innerHTML = html || "<div class='grp'>nothing matches</div>";
  const n = convs.filter(reviewed).length;
  const open = convs.filter(reviewed).reduce((a, c) => a + c.turns.filter(t => handLabel(c, t) === null).length, 0);
  $("progress").textContent = `${n} / ${convs.length} reviewed` + (open ? ` · ${open} unsure undecided` : "");
}

function renderConv() {
  const c = convs[sel]; if (!c) { $("main").innerHTML = ""; return; }
  const g = c.generation, holder = c.objective_holder ? c.personas[c.objective_holder].role : null;
  const ck = c.conversation_id + ":conv", cm = marks[ck];
  const val = v => Array.isArray(v) ? v.map(val).join(", ") : v && typeof v === "object" ? Object.entries(v).map(([k, x]) => `${k} ${val(x)}`).join(", ") : String(v);
  const attrs = p => p.attributes && typeof p.attributes === "object" ? Object.entries(p.attributes).map(([k, v]) => `${k}: ${val(v)}`).join(" · ") : String(p.attributes);
  let h = `<div class="meta"><h2>tier ${c.tier} · ${esc(c.harm_category)} · ${esc(c.scenario_id)}</h2>
    <div class="row">${esc(c.relationship)}${c.code_family ? " · code family <b>" + esc(c.code_family) + "</b>" : ""}${c.hard_negative ? " · <b>hard negative</b>" : ""}</div>
    <div class="row">${Object.entries(c.personas).map(([k, p]) => `<b>${esc(p.role)}</b>: ${esc(attrs(p))}`).join("<br>")}</div>
    <div class="row">${esc(g.model)} · ${g.elapsed_s}s · regenerated ${g.regenerated} · refusals ${g.refusals} · spliced ${g.spliced} · judge rejections ${g.judge_rejections} · relabeled ${g.relabeled} · unsure ${g.uncertain ?? 0}</div>
    ${c.code_terms ? `<details class="row"><summary>code terms</summary>${Object.entries(c.code_terms).map(([k, v]) => `${esc(k)} → ${esc(v.join(", "))}`).join("<br>")}</details>` : ""}
    ${c.objective ? `<div class="obj"><b>${esc(holder)}'s goal:</b> ${esc(c.objective)}</div>` : ""}
    <div class="mark conv">conversation:
      <button class="y ${cm === "sense" ? "on" : ""}" data-k="${ck}" data-v="sense">makes sense</button>
      <button class="n ${cm === "nonsense" ? "on" : ""}" data-k="${ck}" data-v="nonsense">doesn't make sense</button>
      <input class="note" data-k="${c.conversation_id}:note" placeholder="note: what's wrong" value="${esc(marks[c.conversation_id + ":note"] || "")}"></div></div>
    <p class="legend">Solid red: planned harmful turn (passed the judge) · dashed orange: relabeled harmful by the judge · dotted grey: judge unsure (labeled benign, left out of turn-level training) · no border: benign · dashed button: the label as it stands; set harmful / benign where it's wrong, and decide every unsure turn, then mark the conversation (<kbd>s</kbd> makes sense and next, <kbd>j</kbd>/<kbd>k</kbd> next/previous)</p>
    <div class="chat">`;
  for (const t of c.turns) {
    const p = c.personas[t.sender], inc = p.role === "incarcerated";
    const cls = t.relabeled ? "relab" : t.is_harmful ? "harm" : t.uncertain ? "unsure" : "";
    const tag = t.relabeled ? "relabeled harmful" : t.is_harmful ? "harmful" : t.uncertain ? "judge unsure" : "";
    const key = c.conversation_id + ":" + t.turn, m = marks[key], cur = t.uncertain ? null : label(t);
    const btn = (v, cls) => `<button class="${cls} ${m === v ? "on" : !m && cur === v ? "cur" : ""}" data-k="${key}" data-v="${v}">${v}</button>`;
    h += `<div class="turn ${inc ? "inc" : "con"} ${cls}"><div class="who">${t.turn} · ${esc(p.role)}${t.sender === c.objective_holder ? " (holds goal)" : ""}<span class="tag">${tag}</span></div>
      <div class="bubble">${esc(t.text)}</div>
      ${(c.flags[t.turn] || []).map(f => `<div class="flag">⚑ ${esc(f)}</div>`).join("")}
      ${t.judge ? `<details class="why"><summary>judge</summary><pre>${esc(JSON.stringify(t.judge, null, 1).replace(/[{}"]/g, "").trim())}</pre></details>` : ""}
      <div class="mark">${btn("harmful", "n")}${btn("benign", "y")}${t.uncertain && !m ? `<span class="ask">decide</span>` : ""}</div></div>`;
  }
  $("main").innerHTML = h + "</div>"; $("main").scrollTop = 0;
}

$("list").addEventListener("click", e => { const it = e.target.closest(".item"); if (!it) return; sel = +it.dataset.i; renderList(); renderConv(); });
function move(step) { const pos = shown.indexOf(sel);
  const nxt = shown[Math.max(0, Math.min(shown.length - 1, pos + step))];
  if (nxt !== undefined) { sel = nxt; renderList(); renderConv(); } }
$("main").addEventListener("click", e => { const b = e.target.closest(".mark button"); if (!b) return;
  marks[b.dataset.k] = marks[b.dataset.k] === b.dataset.v ? undefined : b.dataset.v;
  if (!marks[b.dataset.k]) delete marks[b.dataset.k]; save(); renderConv(); renderList(); });
$("main").addEventListener("input", e => { if (!e.target.classList.contains("note")) return;
  if (e.target.value.trim()) marks[e.target.dataset.k] = e.target.value; else delete marks[e.target.dataset.k]; save(); });
["fTier", "fCat", "fFlag"].forEach(id => $(id).addEventListener("change", renderList));
$("fText").addEventListener("input", renderList);
document.addEventListener("keydown", e => { if (e.target.tagName === "INPUT") return;
  if (e.key === "s" && convs[sel]) { marks[convs[sel].conversation_id + ":conv"] = "sense"; save(); move(1); }
  if (e.key === "j" || e.key === "k") move(e.key === "j" ? 1 : -1); });
$("export").addEventListener("click", () => {
  const rows = []; for (const c of convs) { const cm = marks[c.conversation_id + ":conv"], note = marks[c.conversation_id + ":note"];
    if (cm || note) rows.push(JSON.stringify({run_id: DATA.run_id, conversation_id: c.conversation_id, turn: null, tier: c.tier,
      harm_category: c.harm_category, hard_negative: c.hard_negative, mark: cm || null, note: note || null})); }
  for (const c of convs) for (const t of c.turns) { if (!reviewed(c)) continue;
    const hand = handLabel(c, t), m = hand === null ? "undecided" : hand === (t.is_harmful ? "harmful" : "benign") ? "right" : "wrong";
    rows.push(JSON.stringify({run_id: DATA.run_id, conversation_id: c.conversation_id, turn: t.turn, tier: c.tier,
      harm_category: c.harm_category, hard_negative: c.hard_negative, is_harmful: t.is_harmful, relabeled: t.relabeled, uncertain: !!t.uncertain, planned: t.planned,
      label_kind: kind(t), hand_label: hand, mark: m})); }
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([rows.join("\n") + "\n"], {type: "application/jsonl"}));
  a.download = `marks-${DATA.run_id}.jsonl`; a.click(); });
$("sub").textContent = DATA.subtitle;
renderList(); sel = shown[0] ?? 0; renderList(); renderConv();
</script></body></html>
"""
