"""Run the released primary evaluator with resumable ChatAnywhere transport."""

from __future__ import annotations

import importlib.util
import threading
from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace

from run_functor_iso_and_loop import (
    HERE,
    ROOT,
    atomic,
    call,
    complete,
    credentials,
    exclusive,
    execute,
    failure_entry,
    launch,
    retry_options,
    read,
)

EVAL = ROOT / "eval"
spec = importlib.util.spec_from_file_location("primary_reference", EVAL / "run_eval_v2.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
state = threading.local()
TASKS = [
    "scene2motif",
    "skeleton2motif",
    "story2motif",
    "theorem2motif",
    "crossvoice",
    "xv_scene_thm",
    "xv_story_thm",
    "scene2motif_family4",
]


def transport(base, key, model, content, max_tokens):
    options = {"max_tokens": max_tokens, **getattr(state, "options", {})}
    state.result = call(model, content, **options)
    # Reference parser scores full content, then retains its first 200 characters.
    return state.result["raw"] if state.result["ok"] else None


# This module instance belongs exclusively to this runner.
reference.call = transport
reference.img_payload = lru_cache(maxsize=300)(reference.img_payload)


def inputs():
    data = read(EVAL / "items_v2.json")
    adv = read(EVAL / "items_v2_adv.json")
    assert len(data["items"]) == 946 and len(adv["items"]) == 210
    items = {x["id"]: x for x in data["items"] + adv["items"]}
    assert len(items) == 1156 and {x["task"] for x in items.values()} == set(TASKS)
    assert all(
        (ROOT / x["image"]).exists() for x in items.values() if x["task"] in reference.VISION_TASKS
    )
    return data["menu"], items


def summary(rows):
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r["correct"])
    return {t: dict(n=len(a), acc=round(sum(a) / len(a), 4)) for t, a in sorted(by_task.items())}


def primary_path(model):
    return EVAL / "results_v2" / f"ca_{model}.json"


def history_path(model):
    return HERE / "results" / f"primary_api_failure_history_{model}.json"


def run(model, workers):
    menu, items = inputs()
    path = primary_path(model)
    history = history_path(model)
    base, _ = credentials()
    args = SimpleNamespace(base=base, key=None, model=model, max_tokens=8192)
    with exclusive(path):
        out = read(path) if path.exists() else dict(model=model, base=base, summary={}, records=[])
        assert out["model"] == model and out["base"] == base
        records = {r["id"]: r for r in out["records"]}
        assert len(records) == len(out["records"]) and records.keys() <= items.keys()
        for uid, r in records.items():
            assert all(r[k] == items[uid][k] for k in ("answer", "task", "split"))
        failures = read(history) if history.exists() else dict(model=model, api_failure_history=[])

        def save():
            rows = [records[uid] for uid in items if uid in records]
            out.update(records=rows, summary=summary(rows))
            atomic(path, out)

        def request(uid):
            state.options = retry_options(
                [e for e in failures["api_failure_history"] if e["id"] == uid], model
            )
            row = reference.run_item(args, menu, items[uid])
            return dict(ok=True, row=row, options=state.options) if state.result["ok"] else state.result

        def accept(uid, result):
            if result["ok"]:
                records[uid] = result["row"]
                if result["options"]:
                    failures.setdefault("recovery_settings", {})[uid] = result["options"]
                    atomic(history, failures)
            else:
                # Keep failure provenance outside the exact seven-field primary schema.
                failures["api_failure_history"].append(failure_entry(uid, result))
                atomic(history, failures)

        execute(
            model, workers, list(items), lambda uid: complete(records.get(uid)), request, accept, save
        )
        assert len(records) == 1156 and all(map(complete, records.values()))
        print(model, "completed", len(records), "api_fail=0", out["summary"], flush=True)


if __name__ == "__main__":
    launch(run)
