#!/usr/bin/env python3
"""Track 2 (U1): Build a completely double-blind, self-contained HTML human
uniqueness annotation kit (zero label leakage, zero model predictions).

Stratified 120-item sample from eval/items_v2.json:
  - 75 scenes (3 per motif across all 25 motifs)
  - 25 stories (1 per motif across all 25 motifs)
  - 20 skeletons (stratified across high-confusion / core-morphism motifs)

Outputs:
  arr2027/blind_annotator/annotator.html      (single-file offline UI to share)
  arr2027/blind_annotator/blind_items.json    (blind item payload, no answers)
  arr2027/blind_annotator/PRIVATE_KEY.json    (DO NOT SHARE with annotators)
"""
from __future__ import annotations

import base64
import io
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent.parent
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)


def encode_thumb(rel_path: str, max_side: int = 640) -> str:
    im = Image.open(REPO / rel_path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    rng = random.Random(20261204)
    v2 = json.loads((REPO / "eval" / "items_v2.json").read_text())
    lib_en = json.loads((REPO / "data" / "library_en.json").read_text())
    dev_en = json.loads((REPO / "data" / "devices_en.json").read_text())

    by_task_motif = defaultdict(lambda: defaultdict(list))
    for it in v2["items"]:
        if it["task"] in ("scene2motif", "story2motif", "skeleton2motif"):
            by_task_motif[it["task"]][it["answer"]].append(it)

    motifs = list(lib_en.keys())
    selected = []

    # 3 scenes per motif = 75
    for m in motifs:
        pool = list(by_task_motif["scene2motif"][m])
        rng.shuffle(pool)
        selected.extend(pool[:3])

    # 1 story per motif = 25
    for m in motifs:
        pool = list(by_task_motif["story2motif"][m])
        rng.shuffle(pool)
        if pool:
            selected.append(pool[0])

    # 20 skeletons across distinct motifs
    skel_motifs = list(motifs)
    rng.shuffle(skel_motifs)
    for m in skel_motifs[:20]:
        pool = list(by_task_motif["skeleton2motif"][m])
        rng.shuffle(pool)
        if pool:
            selected.append(pool[0])

    rng.shuffle(selected)

    blind_items = []
    private_key = []
    for idx, it in enumerate(selected):
        blind_id = f"B{idx+1:03d}"
        voice = {"scene2motif": "scene", "story2motif": "story", "skeleton2motif": "skeleton"}[it["task"]]
        entry = {
            "blind_id": blind_id,
            "voice": voice,
        }
        if "image" in it:
            entry["image_data_uri"] = encode_thumb(it["image"])
        if "text" in it:
            entry["text"] = it["text"]
        blind_items.append(entry)
        private_key.append({
            "blind_id": blind_id,
            "orig_id": it["id"],
            "task": it["task"],
            "voice": voice,
            "intended_motif": it["answer"],
            "image": it.get("image"),
        })

    # Build motif reference menu (clean invariant + operational story cue, NO leakage of item labels)
    menu = []
    for m in motifs:
        menu.append({
            "id": m,
            "label": m.replace("_", " ").title(),
            "invariant": lib_en[m]["invariant_en"],
            "story_cue": dev_en[m]["device_en"],
        })

    (OUT / "blind_items.json").write_text(json.dumps(blind_items, indent=2))
    (OUT / "PRIVATE_KEY.json").write_text(json.dumps(private_key, indent=2))

    # Build self-contained offline HTML annotator
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GEB-Bench Double-Blind Structural Annotation (N={len(blind_items)})</title>
<style>
  :root {{ --bg:#faf8f4; --card:#fffdf9; --ink:#1c1c1c; --dim:#6c665c; --line:#e3ded4; --acc:#b3402a; --ok:#2c6e31; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:var(--bg); color:var(--ink); }}
  .top {{ position:sticky; top:0; z-index:10; background:var(--card); border-bottom:1px solid var(--line); padding:10px 20px; display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }}
  .top h1 {{ margin:0; font-size:17px; }}
  .controls {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
  input[type=text], select {{ padding:6px 10px; border:1px solid var(--line); border-radius:6px; font-size:14px; background:#fff; }}
  button {{ padding:7px 14px; border-radius:6px; border:1px solid var(--line); background:#fff; cursor:pointer; font-size:13.5px; font-weight:600; }}
  button.primary {{ background:var(--acc); color:#fff; border-color:var(--acc); }}
  button:disabled {{ opacity:.4; cursor:not-allowed; }}
  .main {{ display:grid; grid-template-columns:minmax(0,1.05fr) minmax(0,1fr); gap:20px; max-width:1360px; margin:18px auto; padding:0 18px 60px; }}
  @media(max-width:920px) {{ .main {{ grid-template-columns:1fr; }} }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px; }}
  .badge {{ display:inline-block; font:12px/1 monospace; text-transform:uppercase; padding:4px 8px; border-radius:5px; background:#f1ede4; color:var(--acc); font-weight:bold; }}
  .stim-img {{ max-width:100%; max-height:540px; display:block; margin:14px auto; border:1px solid var(--line); border-radius:8px; background:#fff; }}
  .stim-txt {{ white-space:pre-wrap; background:#f7f3ea; border-left:3px solid var(--acc); padding:14px 16px; border-radius:0 8px 8px 0; font:15.5px/1.65 Georgia,serif; margin:14px 0; max-height:520px; overflow:auto; }}
  .qblock {{ margin:14px 0; padding-top:12px; border-top:1px dashed var(--line); }}
  .qblock h3 {{ margin:0 0 8px; font-size:14.5px; }}
  .motif-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(175px,1fr)); gap:6px; max-height:380px; overflow:auto; padding:4px; }}
  .mcard {{ border:1px solid var(--line); border-radius:6px; padding:7px 9px; cursor:pointer; background:#fff; font-size:12.5px; }}
  .mcard:hover {{ border-color:var(--acc); }}
  .mcard.sel-prim {{ border-color:var(--acc); background:#fbf1ee; font-weight:600; }}
  .mcard.sel-sec {{ border-color:var(--ok); background:#eef6ef; }}
  .mcard .mid {{ font-weight:700; color:var(--ink); display:block; }}
  .mcard .minv {{ color:var(--dim); font-size:11.5px; display:block; margin-top:2px; line-height:1.35; }}
  .bar {{ height:6px; background:#e8e3d9; border-radius:4px; overflow:hidden; width:160px; }}
  .bar > div {{ height:100%; background:var(--acc); transition:width .2s; }}
  .help {{ font-size:12.5px; color:var(--dim); margin:4px 0 8px; }}
</style>
</head>
<body>
<div class="top">
  <div>
    <h1>GEB-Bench Double-Blind Annotation</h1>
    <div style="font-size:12px;color:var(--dim)">Independent blind structural review &middot; No intended labels or model predictions shown</div>
  </div>
  <div class="controls">
    <input type="text" id="annotatorId" placeholder="Annotator ID (e.g. A1)" size="16">
    <div class="bar"><div id="progBar" style="width:0%"></div></div>
    <span id="progTxt" style="font:12.5px monospace">0 / {len(blind_items)}</span>
    <button onclick="go(-1)">&larr; Prev</button>
    <button onclick="go(1)">Next &rarr;</button>
    <button onclick="jumpNextUnlabeled()">Next Unlabeled</button>
    <button class="primary" onclick="exportJSON()">Export JSON</button>
  </div>
</div>

<div class="main">
  <div class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center">
      <span class="badge" id="itemBadge">B001 &middot; SCENE</span>
      <span id="savedStatus" style="font-size:12.5px;color:var(--ok)"></span>
    </div>
    <div id="stimArea"></div>
    <div class="qblock">
      <h3>Instructions</h3>
      <div class="help">
        <b>Step 1 (Primary):</b> Click the single best-fitting structural motif for this item (or <code>NONE_OR_UNCLEAR</code> if no motif clearly applies).<br>
        <b>Step 2 (Valid Set S(x)):</b> Optionally check any <i>additional</i> motifs that genuinely co-occur as valid structural interpretations (e.g., an image that legitimately exhibits both <i>Nesting</i> and <i>Recursion</i>). Leave empty if the primary motif is uniquely supported.<br>
        <b>Step 3 (Confidence):</b> Rate your confidence and advance.
      </div>
    </div>
  </div>

  <div class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
      <h3 style="margin:0;font-size:15px">1. Select Primary Motif <span id="primDisp" style="color:var(--acc)"></span></h3>
      <input type="text" id="filterBox" placeholder="Filter motifs..." oninput="renderMenus()" size="16">
    </div>
    <div class="motif-grid" id="primaryGrid"></div>

    <div class="qblock">
      <h3>2. Additional Valid Co-occurring Motifs (Optional — leave blank if unique)</h3>
      <div class="motif-grid" id="secondaryGrid" style="max-height:200px"></div>
    </div>

    <div class="qblock" style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px">
      <div>
        <b>3. Confidence:</b>
        <label><input type="radio" name="conf" value="high" onchange="setConf('high')"> High</label>
        <label><input type="radio" name="conf" value="medium" onchange="setConf('medium')"> Medium</label>
        <label><input type="radio" name="conf" value="low" onchange="setConf('low')"> Low</label>
      </div>
      <button class="primary" onclick="go(1)">Save &amp; Next &rarr;</button>
    </div>
  </div>
</div>

<script>
const ITEMS = {json.dumps(blind_items)};
const MENU = {json.dumps(menu)};
const STORE_KEY = "geb_arr2027_blind_v1";
let state = JSON.parse(localStorage.getItem(STORE_KEY) || '{{"annotator_id":"","idx":0,"answers":{{}}}}');
document.getElementById("annotatorId").value = state.annotator_id || "";
document.getElementById("annotatorId").addEventListener("input", e => {{ state.annotator_id = e.target.value.trim(); save(); }});

function save() {{ localStorage.setItem(STORE_KEY, JSON.stringify(state)); updateProg(); }}
function curItem() {{ return ITEMS[state.idx]; }}
function curAns() {{
  const id = curItem().blind_id;
  if (!state.answers[id]) state.answers[id] = {{ primary: null, additional_valid: [], confidence: "high", ts: null }};
  return state.answers[id];
}}
function updateProg() {{
  const done = Object.values(state.answers).filter(a => a.primary).length;
  document.getElementById("progTxt").textContent = done + " / " + ITEMS.length;
  document.getElementById("progBar").style.width = (100 * done / ITEMS.length).toFixed(1) + "%";
}}
function setPrimary(mid) {{
  const a = curAns();
  a.primary = mid;
  a.additional_valid = a.additional_valid.filter(x => x !== mid);
  a.ts = new Date().toISOString();
  save(); renderMenus();
}}
function toggleSec(mid) {{
  const a = curAns();
  if (a.primary === mid) return;
  const i = a.additional_valid.indexOf(mid);
  if (i >= 0) a.additional_valid.splice(i, 1); else a.additional_valid.push(mid);
  a.ts = new Date().toISOString();
  save(); renderMenus();
}}
function setConf(c) {{ curAns().confidence = c; save(); }}
function go(delta) {{
  state.idx = Math.max(0, Math.min(ITEMS.length - 1, state.idx + delta));
  save(); render();
}}
function jumpNextUnlabeled() {{
  for (let i = 0; i < ITEMS.length; i++) {{
    const k = (state.idx + 1 + i) % ITEMS.length;
    if (!(state.answers[ITEMS[k].blind_id] && state.answers[ITEMS[k].blind_id].primary)) {{
      state.idx = k; save(); render(); return;
    }}
  }}
  alert("All " + ITEMS.length + " items have been labeled!");
}}
function renderMenus() {{
  const q = document.getElementById("filterBox").value.trim().toLowerCase();
  const a = curAns();
  document.getElementById("primDisp").textContent = a.primary ? ("[" + a.primary + "]") : "(none)";
  const pGrid = document.getElementById("primaryGrid");
  const sGrid = document.getElementById("secondaryGrid");
  pGrid.innerHTML = ""; sGrid.innerHTML = "";
  const extraNone = {{ id: "NONE_OR_UNCLEAR", label: "None / Unclear", invariant: "No listed motif clearly fits this item.", story_cue: "" }};
  const showCue = curItem().voice === "story";
  for (const m of [...MENU, extraNone]) {{
    if (q && !(m.id.includes(q) || m.label.toLowerCase().includes(q) || m.invariant.toLowerCase().includes(q))) continue;
    const d1 = document.createElement("div");
    d1.className = "mcard" + (a.primary === m.id ? " sel-prim" : "");
    d1.innerHTML = `<span class="mid">${{m.label}}</span><span class="minv">${{showCue && m.story_cue ? m.story_cue : m.invariant}}</span>`;
    d1.onclick = () => setPrimary(m.id);
    pGrid.appendChild(d1);

    if (m.id !== "NONE_OR_UNCLEAR") {{
      const d2 = document.createElement("div");
      const isSec = a.additional_valid.includes(m.id);
      d2.className = "mcard" + (isSec ? " sel-sec" : "");
      d2.innerHTML = `<span class="mid">${{isSec ? "✓ " : ""}}${{m.label}}</span>`;
      d2.onclick = () => toggleSec(m.id);
      sGrid.appendChild(d2);
    }}
  }}
  document.getElementById("savedStatus").textContent = a.primary ? "Labeled" : "Unlabeled";
}}
function render() {{
  const it = curItem();
  document.getElementById("itemBadge").textContent = `${{it.blind_id}} · ${{it.voice.toUpperCase()}} (${{state.idx + 1}}/${{ITEMS.length}})`;
  const area = document.getElementById("stimArea");
  area.innerHTML = "";
  if (it.image_data_uri) {{
    const img = document.createElement("img");
    img.className = "stim-img"; img.src = it.image_data_uri; area.appendChild(img);
  }}
  if (it.text) {{
    const pre = document.createElement("div");
    pre.className = "stim-txt"; pre.textContent = it.text; area.appendChild(pre);
  }}
  const a = curAns();
  for (const r of document.querySelectorAll('input[name="conf"]')) r.checked = (r.value === (a.confidence || "high"));
  renderMenus(); updateProg();
}}
function exportJSON() {{
  const aid = state.annotator_id || prompt("Enter your Annotator ID (e.g., A1):") || "anon";
  state.annotator_id = aid; save();
  const payload = {{ annotator_id: aid, exported_at: new Date().toISOString(), n_items: ITEMS.length, answers: state.answers }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = `blind_annotations_${{aid}}.json`; a.click();
  URL.revokeObjectURL(url);
}}
render();
</script>
</body>
</html>"""

    (OUT / "annotator.html").write_text(html)
    print(f"Built double-blind kit: {len(blind_items)} items -> {OUT / 'annotator.html'} ({(OUT / 'annotator.html').stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
