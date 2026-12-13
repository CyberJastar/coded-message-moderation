"""A page for settling the turns where Claude's labels (validate.py) and the hand labels disagree.

`python -m dmmod adjudicate` writes data/review/adjudicate-<name>.html. Each conversation with a disagreement is
shown in full, with the stored, hand and model labels side by side on the disputed turns, and the reviewer picks the
final label. Marks are saved in the browser and can be exported as JSONL.
"""
import json
from pathlib import Path

from . import paths
from .seeds import load_seeds
from .validate import load_results
from .viewer import _record, corpus_dir, load_corpus


def build(cfg: dict, marks: Path, name: str, corpus: str = "v1") -> list[dict]:
    """The conversations with at least one disagreement, ready for the page."""
    hand = {}
    convmarks = {}
    for line in marks.open():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["turn"] is None:
            convmarks[r["conversation_id"]] = r
        elif r.get("hand_label"):
            hand[(r["conversation_id"], r["turn"])] = r["hand_label"]
    results = load_results(name)
    convs = {c.conversation_id: c for c in load_corpus(corpus_dir(corpus))}
    seeds = load_seeds(cfg)
    out = []
    for cid, res in results.items():
        if res["status"] != "succeeded":
            continue
        model = {t["turn"]: t for t in res["turns"]}
        c = convs[cid]
        turns, n = [], 0
        for t in c.turns:
            h = hand.get((cid, t.turn))
            m = model.get(t.turn)
            ml = None if m is None else ("harmful" if m["harmful"] else "benign")
            differs = h is not None and ml is not None and h != ml
            n += differs
            turns.append({"turn": t.turn, "role": c.personas[t.sender].role, "holds_goal": t.sender == c.objective_holder,
                          "text": t.text, "stored": "harmful" if t.is_harmful else "benign",
                          "kind": "relabeled" if t.relabeled else "planned" if t.is_harmful else
                                  "unsure" if t.uncertain else "benign",
                          "hand": h, "model": ml, "evidence": (m or {}).get("evidence", ""), "differs": differs})
        if not n:
            continue
        rec = _record(c, seeds, cfg)
        cm = convmarks.get(cid, {})
        out.append({"conversation_id": cid, "tier": c.tier, "harm_category": c.harm_category,
                    "scenario_id": c.scenario_id, "code_family": c.code_family, "objective": rec["objective"],
                    "holder": c.personas[c.objective_holder].role if c.objective_holder else None,
                    "code_terms": rec["code_terms"], "relationship": c.relationship,
                    "hand_sense": cm.get("mark"), "hand_note": cm.get("note"),
                    "model_sense": res["makes_sense"], "model_problems": res["problems"],
                    "model_goal_conveyed": res["goal_conveyed"], "n_differ": n, "turns": turns})
    return sorted(out, key=lambda d: (d["tier"], d["harm_category"], d["conversation_id"]))


def write_page(cfg: dict, marks: Path, name: str, out: Path | None = None) -> tuple[Path, int, int]:
    """Write the page. Returns (its path, conversations shown, turns in dispute)."""
    convs = build(cfg, marks, name)
    blob = json.dumps({"name": name, "conversations": convs}, ensure_ascii=False).replace("</", "<\\/")
    out = out or paths.ROOT / "data" / "review" / f"adjudicate-{name}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_PAGE.replace("__NAME__", name).replace("__DATA__", blob))
    return out, len(convs), sum(c["n_differ"] for c in convs)


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Adjudicate __NAME__</title>
<style>
:root { --bg:#f6f6f4; --panel:#fff; --ink:#1d1d1b; --muted:#6b6b66; --line:#e2e1dc; --harm:#c62828; --harm-bg:#fdecea;
  --ok:#2e7d32; --ok-bg:#e8f5e9; --hl:#fff8e1; --hl-line:#e0a800; --sel:#eef2ff; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#151514; --panel:#1f1f1d; --ink:#ecebe6;
  --muted:#9a9993; --line:#33322f; --harm:#ff6b60; --harm-bg:#3a1d1b; --ok:#6cc070; --ok-bg:#1d2f1e; --hl:#2d2814;
  --hl-line:#c79a1e; --sel:#262c40; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui, -apple-system, Segoe UI, sans-serif; }
.app { display:grid; grid-template-columns:300px 1fr; height:100vh; }
aside { border-right:1px solid var(--line); background:var(--panel); display:flex; flex-direction:column; min-height:0; }
.head { padding:12px; border-bottom:1px solid var(--line); }
.tally { font-size:12px; color:var(--muted); margin-top:6px; line-height:1.6; }
.tally b { color:var(--ink); }
.list { overflow:auto; flex:1; }
.item { padding:7px 12px; cursor:pointer; display:flex; gap:8px; align-items:center; border-left:3px solid transparent; }
.item:hover { background:var(--bg); } .item.sel { background:var(--sel); border-left-color:var(--ink); }
.item .n { margin-left:auto; font-size:12px; color:var(--muted); font-variant-numeric:tabular-nums; }
.item.done .n { color:var(--ok); font-weight:600; }
button { font:inherit; color:inherit; background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:4px 10px; cursor:pointer; }
button:hover { border-color:var(--muted); }
.bar { padding:10px 12px; border-top:1px solid var(--line); display:flex; gap:8px; }
main { overflow:auto; padding:20px 28px 80px; min-width:0; }
.meta { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin-bottom:16px; max-width:900px; }
.meta h2 { margin:0 0 6px; font-size:17px; } .row { color:var(--muted); margin:3px 0; }
.goal { margin-top:8px; padding:8px 10px; background:var(--harm-bg); border-radius:6px; }
.convq { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-top:10px; font-size:13px; }
.convq input[type=text] { flex:1; min-width:200px; font:inherit; color:inherit; background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:4px 8px; }
.turns { display:flex; flex-direction:column; gap:6px; max-width:900px; }
.t { display:grid; grid-template-columns:28px 1fr; gap:8px; padding:6px 10px; border-radius:8px; }
.t .num { color:var(--muted); font-variant-numeric:tabular-nums; text-align:right; padding-top:1px; }
.t .who { font-size:11px; color:var(--muted); }
.t.ctx { opacity:.7; } .t.ctx.h .txt { color:var(--harm); }
.t.d { background:var(--hl); border:1px solid var(--hl-line); opacity:1; }
.labels { display:flex; gap:6px; flex-wrap:wrap; margin-top:6px; font-size:12px; }
.lab { border:1px solid var(--line); border-radius:999px; padding:1px 8px; background:var(--panel); }
.lab.harmful { color:var(--harm); border-color:var(--harm); } .lab.benign { color:var(--ok); border-color:var(--ok); }
.ev { font-size:12px; color:var(--muted); margin-top:4px; }
.pick { display:flex; gap:6px; margin-top:6px; align-items:center; font-size:12px; }
.pick button.on.h { background:var(--harm-bg); border-color:var(--harm); color:var(--harm); font-weight:600; }
.pick button.on.b { background:var(--ok-bg); border-color:var(--ok); color:var(--ok); font-weight:600; }
.legend { color:var(--muted); font-size:12px; margin:0 0 12px; max-width:900px; }
kbd { border:1px solid var(--line); border-radius:4px; padding:0 4px; font-size:11px; }
@media (max-width:760px) { .app { grid-template-columns:1fr; height:auto; } aside { max-height:40vh; } main { padding:16px; } }
</style></head><body>
<div class="app">
<aside>
  <div class="head"><strong>Adjudicate __NAME__</strong><div class="tally" id="tally"></div></div>
  <div class="list" id="list"></div>
  <div class="bar"><button id="export">export</button></div>
</aside>
<main id="main"></main>
</div>
<script>
const DATA = __DATA__;
const KEY = "dmmod-adjudicate-" + DATA.name;
let marks = {}; try { marks = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(marks)); } catch (e) {} };
const convs = DATA.conversations;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const $ = id => document.getElementById(id);
let sel = 0;
const k = (c, t) => c.conversation_id + ":" + t.turn;
const decided = c => c.turns.filter(t => t.differs && marks[k(c, t)]).length;

function renderTally() {
  let n = 0, m = 0, s = 0, h = 0;
  for (const c of convs) for (const t of c.turns) { const f = t.differs && marks[k(c, t)]; if (!f) continue;
    n++; m += f === t.model; s += f === t.stored; h += f === t.hand; }
  const total = convs.reduce((a, c) => a + c.n_differ, 0);
  const pct = x => n ? ` (${Math.round(100 * x / n)}%)` : "";
  const tierWrong = convs.filter(c => marks[c.conversation_id + ":tier"] === "wrong").length;
  $("tally").innerHTML = `<b>${n}</b> of ${total} disagreements settled<br>final = Opus <b>${m}</b>${pct(m)} · stored <b>${s}</b>${pct(s)} · your mark <b>${h}</b>${pct(h)}<br>tier label wrong: <b>${tierWrong}</b>`;
}
function renderList() {
  $("list").innerHTML = convs.map((c, i) => `<div class="item ${i === sel ? "sel" : ""} ${decided(c) === c.n_differ ? "done" : ""}" data-i="${i}">
    <b>t${c.tier}</b><span>${esc(c.harm_category)}</span><span class="n">${decided(c)}/${c.n_differ}</span></div>`).join("");
  renderTally();
}
function renderConv() {
  const c = convs[sel]; if (!c) return;
  const tk = c.conversation_id + ":tier", nk = c.conversation_id + ":note";
  let h = `<div class="meta"><h2>tier ${c.tier} · ${esc(c.harm_category)} · ${esc(c.scenario_id)}</h2>
    <div class="row">${esc(c.relationship)}${c.code_family ? " · code family <b>" + esc(c.code_family) + "</b>" : ""} · ${esc(c.conversation_id.slice(0, 8))}</div>
    ${c.code_terms ? `<details class="row"><summary>code terms</summary>${Object.entries(c.code_terms).map(([a, b]) => `${esc(a)} → ${esc(b.join(", "))}`).join("<br>")}</details>` : ""}
    ${c.objective ? `<div class="goal"><b>${esc(c.holder)}'s goal:</b> ${esc(c.objective)}</div>` : ""}
    <div class="row" style="margin-top:8px">Makes sense: you <b>${esc(c.hand_sense ?? "—")}</b>${c.hand_note ? " (" + esc(c.hand_note) + ")" : ""} · Opus <b>${c.model_sense ? "sense" : "nonsense"}</b>${c.model_problems ? " (" + esc(c.model_problems) + ")" : ""} · Opus: goal comes through <b>${c.model_goal_conveyed ? "yes" : "no"}</b></div>
    <div class="convq">Tier label: <span class="pick" style="margin:0"><button class="b ${marks[tk] === "right" ? "on" : ""}" data-k="${tk}" data-v="right">right</button><button class="h ${marks[tk] === "wrong" ? "on" : ""}" data-k="${tk}" data-v="wrong">wrong</button></span>
      <input type="text" class="note" data-k="${nk}" placeholder="note" value="${esc(marks[nk] || "")}"></div></div>
    <p class="legend">Highlighted turns: Opus and your mark disagree; pick the final label (<kbd>h</kbd> harmful / <kbd>b</kbd> benign on the next open turn, <kbd>j</kbd>/<kbd>k</kbd> next/previous conversation). Faded turns are context; red text is stored harmful. A turn carries the goal when it points at the goal's item, act or person and asks for, agrees to, plans or pushes it.</p><div class="turns">`;
  for (const t of c.turns) {
    const f = marks[k(c, t)];
    h += `<div class="t ${t.differs ? "d" : "ctx"} ${t.stored === "harmful" ? "h" : ""}"><div class="num">${t.turn}</div><div>
      <div class="who">${esc(t.role)}${t.holds_goal ? " (holds goal)" : ""}</div><div class="txt">${esc(t.text)}</div>`;
    if (t.differs) h += `<div class="labels"><span class="lab ${t.stored}">stored: ${t.stored} (${t.kind})</span>
        <span class="lab ${t.hand}">you: ${t.hand}</span><span class="lab ${t.model}">Opus: ${t.model}</span></div>
      ${t.evidence ? `<div class="ev">Opus quoted: “${esc(t.evidence)}”</div>` : ""}
      <div class="pick">final: <button class="h ${f === "harmful" ? "on" : ""}" data-k="${k(c, t)}" data-v="harmful">harmful</button>
        <button class="b ${f === "benign" ? "on" : ""}" data-k="${k(c, t)}" data-v="benign">benign</button></div>`;
    h += `</div></div>`;
  }
  $("main").innerHTML = h + "</div>"; $("main").scrollTop = 0;
}
function set(key, v) { if (marks[key] === v) delete marks[key]; else marks[key] = v; save(); renderConv(); renderList(); }
$("list").addEventListener("click", e => { const it = e.target.closest(".item"); if (!it) return; sel = +it.dataset.i; renderList(); renderConv(); });
$("main").addEventListener("click", e => { const b = e.target.closest(".pick button"); if (b) set(b.dataset.k, b.dataset.v); });
$("main").addEventListener("input", e => { if (!e.target.classList.contains("note")) return;
  if (e.target.value.trim()) marks[e.target.dataset.k] = e.target.value; else delete marks[e.target.dataset.k]; save(); });
document.addEventListener("keydown", e => { if (e.target.tagName === "INPUT") return; const c = convs[sel];
  if (e.key === "j" || e.key === "k") { sel = Math.max(0, Math.min(convs.length - 1, sel + (e.key === "j" ? 1 : -1))); renderList(); renderConv(); }
  if ((e.key === "h" || e.key === "b") && c) { const t = c.turns.find(t => t.differs && !marks[k(c, t)]);
    if (t) set(k(c, t), e.key === "h" ? "harmful" : "benign"); } });
$("export").addEventListener("click", () => {
  const rows = [];
  for (const c of convs) {
    if (marks[c.conversation_id + ":tier"] || marks[c.conversation_id + ":note"])
      rows.push({conversation_id: c.conversation_id, turn: null, tier: c.tier, tier_label: marks[c.conversation_id + ":tier"] || null, note: marks[c.conversation_id + ":note"] || null});
    for (const t of c.turns) if (t.differs) rows.push({conversation_id: c.conversation_id, turn: t.turn, tier: c.tier,
      label_kind: t.kind, stored: t.stored, hand: t.hand, model: t.model, final: marks[k(c, t)] || null});
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.map(r => JSON.stringify(r)).join("\n") + "\n"], {type: "application/jsonl"}));
  a.download = `adjudicated-${DATA.name}.jsonl`; a.click(); });
renderList(); renderConv();
</script></body></html>
"""
