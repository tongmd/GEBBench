#!/usr/bin/env python3
"""Track 3 (B1 & B2): Build Controlled Ablation Items on the exact 210 linked
scene-to-story questions from eval/items_v2.json + eval/items_v2_adv.json.

Controls directly answering ICLR 2027 reviewers (Qqaa, WV4Z, BoqZ):
  B1a  direct_nomenu          1-call baseline (exact original crossvoice prompt)
  B1b  same_menu_direct       1-call WITH the exact 4-motif menu + voice definitions
                              given to identification (isolates information asymmetry!)
  B1c  cot_label_then_match   1-call WITH same menu + explicit step-by-step label
                              then match in one forward pass (isolates decomposition!)
  B1d  indep_scene_id         Independent 4-way scene ID (same 4-motif menu)
  B1e  indep_story_id         Independent 4-way story ID for each candidate (deduped!)
       -> Enables BOTH deterministic label-equality matching AND
  B1f  decomposed_model_sel   Model-based selection given the model's own independent
                              predicted labels + items (isolates deterministic rule!)
  B2a  xv_scene_thm_prose     Math theorem with formula notation stripped to plain prose
                              (isolates explicitness vs modality in target voice!)
  B2b  xv_scene_story_compact Shortened/compact structural story excerpt (~40% length)
                              where possible without breaking form-device check.

Output: arr2027/controls/control_items.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)


def strip_math_symbols(thm: str) -> str:
    """Convert symbolic math formulas to plain prose to test explicitness control (B2)."""
    s = thm
    # Remove parenthetical historical/author citations like (1938), (S. Banach 1922, ...)
    s = re.sub(r"\([^)]*\d{4}[^)]*\)", "", s)
    # Replace common math notation with plain words
    repls = [
        ("⊆", " is contained in "), ("⋂", " the intersection of "),
        ("∀", "for every "), ("∃!", "there is a unique "), ("∃", "there exists "),
        ("⇒", " implies "), ("⇔", " if and only if "), ("↔", " corresponds to "),
        ("→", " goes to "), ("≠", " differs from "), ("≤", " is at most "),
        ("≥", " is at least "), ("∈", " in "), ("∉", " not in "),
        ("∅", " empty "), ("∞", " infinity "), ("×", " by "),
        ("φ", "f"), ("σ", "s"), ("λ", "v"), ("ρ", "r"), ("ξ", "x"),
    ]
    for a, b in repls:
        s = s.replace(a, b)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main():
    v2 = json.loads((REPO / "eval" / "items_v2.json").read_text())
    adv = json.loads((REPO / "eval" / "items_v2_adv.json").read_text())
    lib_en = json.loads((REPO / "data" / "library_en.json").read_text())
    dev_en = json.loads((REPO / "data" / "devices_en.json").read_text())

    # Map image -> crossvoice, xv_scene_thm, adv4
    xv_by_img = {it["image"]: it for it in v2["items"] if it["task"] == "crossvoice"}
    xvt_by_img = {it["image"]: it for it in v2["items"] if it["task"] == "xv_scene_thm"}
    adv_by_img = {it["image"]: it for it in adv["items"] if it["task"] == "scene2motif_family4"}

    paired_questions = []
    unique_stories = {}  # (story_text_hash, menu_tuple) -> item

    for img, xv in sorted(xv_by_img.items()):
        # Ordered candidate motifs from crossvoice A-D
        cand_motifs = [xv["option_motifs"][k] for k in ("A", "B", "C", "D")]
        # Operational menu matching both visual invariant & story form device
        menu_lines = []
        for m in cand_motifs:
            menu_lines.append(
                f"- {m}: [Structural invariant] {lib_en[m]['invariant_en']} "
                f"[Story realization] {dev_en[m]['device_en']}"
            )
        menu_text = "\n".join(menu_lines)
        menu_key = tuple(sorted(cand_motifs))

        # Deduplicated independent story identification calls
        story_ids = {}
        for letter in ("A", "B", "C", "D"):
            st_txt = xv["options"][letter]
            st_motif = xv["option_motifs"][letter]
            skey = f"{st_motif}|{hash(st_txt) & 0xffffffff:08x}|{'+'.join(menu_key)}"
            story_ids[letter] = skey
            if skey not in unique_stories:
                unique_stories[skey] = {
                    "story_key": skey,
                    "text": st_txt,
                    "answer": st_motif,
                    "candidate_motifs": list(menu_key),
                    "menu_text": menu_text,
                }

        xvt = xvt_by_img.get(img)
        xvt_prose_opts = None
        if xvt:
            xvt_prose_opts = {k: strip_math_symbols(v) for k, v in xvt["options"].items()}

        paired_questions.append({
            "qid": xv["id"],
            "image": img,
            "source_motif": xv["option_motifs"][xv["answer"]],
            "answer_letter": xv["answer"],
            "options": xv["options"],
            "option_motifs": xv["option_motifs"],
            "candidate_motifs": cand_motifs,
            "menu_text": menu_text,
            "story_keys": story_ids,
            "xvt_answer_letter": xvt["answer"] if xvt else None,
            "xvt_options_prose": xvt_prose_opts,
            "xvt_option_motifs": xvt["option_motifs"] if xvt else None,
            "has_adv4": img in adv_by_img,
        })

    payload = {
        "n_paired_questions": len(paired_questions),
        "n_unique_story_id_calls": len(unique_stories),
        "paired_questions": paired_questions,
        "unique_story_calls": list(unique_stories.values()),
    }
    out_path = OUT / "control_items.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Built B1/B2 controls: {len(paired_questions)} paired questions, "
          f"{len(unique_stories)} deduplicated story ID calls -> {out_path}")


if __name__ == "__main__":
    main()
