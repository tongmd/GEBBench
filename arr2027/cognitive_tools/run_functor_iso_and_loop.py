"""Concurrent ChatAnywhere evaluation with per-model locks and a single checkpoint writer."""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from contextlib import contextmanager

import requests

from build_functor_iso_and_loop import ARR, HERE, ROOT, atomic, check_pair, read

MODELS = ("gpt-6-luna", "gemini-4-hydrogen", "claude-haiku-5-5")
LOCAL = threading.local()
CHOICE = 'Output JSON only: {"choice":"A|B|C|D"}'
ITEMS = HERE / "functor_iso_items.json"


def credentials():
    env = {}
    for line in (ARR / ".env.local").read_text().splitlines():
        name, _, value = line.removeprefix("export ").partition("=")
        env[name.strip()] = value.strip().strip("'\"")
    base, key = env["CHATANYWHERE_BASE_URL"].rstrip("/"), env["CHATANYWHERE_API_KEY"]
    assert base.startswith("https://") and key
    return base, key


@contextmanager
def exclusive(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with (HERE / ("." + path.stem + ".lock")).open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def retry_options(attempts, model):
    """Escalate only on budget failures, including those in old checkpoints."""

    def truncated(a):
        return a["error"].startswith(
            ("empty or truncated response: max_tokens", "empty or truncated response: length")
        )

    exhausted = [a for a in attempts if truncated(a)]
    if model.startswith("claude"):
        opts = {"native": True, "thinking": {"type": "disabled"}}
    else:
        opts = {"reasoning_effort": "low"}

    def reduced(a):
        return all(a.get(k) == v for k, v in opts.items())

    rejected = any(
        reduced(a) and a["error"].startswith(("HTTP 400", "HTTP 422")) for a in attempts
    )
    if not rejected and not any(map(reduced, exhausted)):
        empty = sum("truncated" in a["error"] or a["error"] == "'content'" for a in attempts)
        return opts if empty >= 3 else {}
    if rejected:
        opts = {}
        if not exhausted:
            return opts
    opts["max_tokens"] = 16384
    long_failures = sum(a.get("max_tokens") == 16384 for a in exhausted)
    if long_failures >= 2:
        opts["temperature"] = 0.2 if long_failures == 2 else 0.4
    return opts


def failure_entry(uid, result):
    return dict(
        id=uid,
        ts=time.time(),
        error=result["error"],
        reasoning_effort=result.get("reasoning_effort"),
        thinking=result.get("thinking"),
        native=result.get("native"),
        output_config=result.get("output_config"),
        max_tokens=result.get("max_tokens", 8192),
        temperature=result.get("temperature", 0.0),
    )


def native_parts(content):
    """Preserve order, bytes and prompt on the same provider's Messages interface."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if part["type"] == "text":
            parts.append(part)
        else:
            uri, data = part["image_url"]["url"].split(",", 1)
            mime = uri.split(";")[0].removeprefix("data:")
            parts.append(dict(type="image", source=dict(type="base64", media_type=mime, data=data)))
    return parts


def call(model, content, native=False, **payload_options):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.base, LOCAL.key = credentials()
    start = time.monotonic()
    try:
        headers = {"Authorization": "Bearer " + LOCAL.key}
        if native:
            headers = {"x-api-key": LOCAL.key, "anthropic-version": "2023-06-01"}
            content = native_parts(content)
        r = LOCAL.session.post(
            LOCAL.base + ("/messages" if native else "/chat/completions"),
            headers=headers,
            json={
                "model": model,
                "temperature": 0.0,
                "max_tokens": 8192,
                "messages": [dict(role="user", content=content)],
                **payload_options,
            },
            timeout=300 if payload_options.get("max_tokens", 8192) > 8192 else 150,
            allow_redirects=False,
        )
        if r.status_code != 200:
            raise ValueError(f"HTTP {r.status_code} {r.text[:250]}")
        data = r.json()
        if native:
            raw = "".join(b["text"] for b in data.get("content", []) if b.get("type") == "text")
            stop = data.get("stop_reason")
        else:
            choice = data["choices"][0]
            raw = choice["message"].get("content")
            stop = choice.get("finish_reason")
        if not isinstance(raw, str) or not raw.strip() or stop in ("length", "max_tokens"):
            raise ValueError(
                f"empty or truncated response: {stop}, usage {str(data.get('usage'))[:180]}"
            )
        return dict(
            ok=True,
            native=native,
            **payload_options,
            raw=raw,
            usage=data.get("usage"),
            served_model=data.get("model"),
            latency_s=round(time.monotonic() - start, 3),
        )
    except (requests.RequestException, KeyError, TypeError, IndexError, ValueError) as exc:
        msg = str(exc).replace(LOCAL.key, "[redacted]")
        return dict(
            ok=False,
            raw="",
            native=native,
            **payload_options,
            error=re.sub(r"sk-[\w-]+", "[redacted]", msg)[:300],
        )


def complete(record):
    return bool(record and record.get("ok", True) is True and (record.get("raw") or "").strip())


def execute(model, workers, ids, done, request, accept, save):
    """Only the coordinator updates shared records. Drain fresh work before retrying errors."""
    pending = [uid for uid in ids if not done(uid)]
    assert len(ids) == len(set(ids))
    print(model, "pending", len(pending), "of", len(ids), flush=True)
    if not pending:
        return
    random.Random(3001).shuffle(pending)
    rounds = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending:
            # Probe on a real outstanding item. Back off a model-wide outage before scaling.
            failures = []
            queue = iter(pending)
            jobs = {}
            offset = 0
            saved = 0
            while True:
                limit = 1 if not offset and not rounds else workers
                while len(jobs) < limit:
                    uid = next(queue, None)
                    if uid is None:
                        break
                    jobs[pool.submit(request, uid)] = uid
                if not jobs:
                    break
                for future in wait(jobs, return_when=FIRST_COMPLETED).done:
                    uid = jobs.pop(future)
                    result = future.result()
                    accept(uid, result)
                    offset += 1
                    if not result["ok"]:
                        failures.append(uid)
                        if len(failures) <= 2:
                            print(model, uid, result["error"], flush=True)
                if offset - saved >= 12 or not jobs or offset == 1:
                    save()
                    saved = offset
                if offset == 1 or offset % 100 == 0 or offset == len(pending):
                    print(
                        model,
                        "pass",
                        rounds + 1,
                        "processed",
                        offset,
                        "/",
                        len(pending),
                        "failed",
                        len(failures),
                        flush=True,
                    )
                if offset == 1 and failures and not rounds:
                    failures.extend(queue)
                    break
            pending = [uid for uid in failures if not done(uid)]
            if pending:
                time.sleep(min(90, 2 ** min(7, rounds + 1)) + random.random())
                rounds += 1
    assert all(map(done, ids))


def options(q):
    return "\n\n".join(f"[{k}]\n{v}" for k, v in q["options"].items())


def static_jobs(data):
    for q in data["exact_functor_isomorphism"]:
        for arm, instr in [
            ("exact_iso_direct", 'Output JSON only: {"answer":"..."}'),
            (
                "exact_iso_cot",
                'Work through the problem step by step. Check the result. End with JSON: {"answer":"..."}',
            ),
            (
                "exact_iso_functor_tool",
                "Use the isomorphism as a tool. Specify Φ and its inverse between the two domains. "
                "Pull b back to x=Φ⁻¹(b). Infer and apply f (or f₂ after f₁) in that source domain to get x′. "
                "Push forward to b′=Φ(x′). Include the maps with the pullback and the operation with the transformed value. "
                'Output JSON only: {"pullback":"...","source_transformed":"...","answer":"..."}',
            ),
        ]:
            yield arm, q, q["question"] + "\n" + instr
    for q in data["cross_voice_square"]:
        obs = (
            "The image gives a on the left and a′ on the right."
            if q["images"]
            else f"a:\n{q['a']}\na′:\n{q['a_prime']}"
        )
        common = (
            "Carry the structural change a → a′ over to b. Which candidate is b′?\n"
            + obs
            + "\n\nb:\n"
            + q["b"]
            + "\n\n"
            + options(q)
            + "\n\n"
        )
        yield "xvoice_sq_direct", q, common + CHOICE
        yield (
            "xvoice_sq_abstract_tool",
            q,
            (
                common
                + "Domain-independent invariants:\n"
                + q["iso_tool_vocab"]
                + "\nBinary structural properties:\n"
                + "\n".join("- " + desc for _, desc in data["probes"])
                + "\nProject a and a′ onto these invariants. Identify the properties added, removed, inverted or collapsed. "
                "Project b and apply that change. Project all candidates and select the match. "
                'End with JSON: {"a_motif":"...", "a_prime_motif":"...", "operator_delta":"...", '
                '"b_motif":"...", "b_prime_motif":"...", "choice":"A|B|C|D"}'
            ),
        )
    for q in data["imagination"]:
        common = (
            "Write a new microstory about "
            + q["world"]
            + ". "
            + q["format"]
            + " Use a period and a single space after each line number if numbered. "
            "Return only the story in plain text, without commentary, extra lines or Markdown."
        )
        yield (
            "recomb_raw_exemplars",
            q,
            (
                "Infer the two structural patterns from these separate examples. "
                "Realize both in one new work.\n\nExample one\n"
                + q["examples"][0]
                + "\n\nExample two\n"
                + q["examples"][1]
                + "\n\n"
                + common
            ),
        )
        yield (
            "recomb_abstract_tools",
            q,
            (
                "Solve both constraints jointly in abstract form before instantiating the prose.\n"
                + "\n".join(q["invariants"])
                + "\n\n"
                + common
            ),
        )
    for q in data["loop_pairs"]:
        yield (
            "loop_encode_z0",
            q,
            (
                "Observe this story. Extract its defining structural invariant as a domain-agnostic "
                "tool in at most two sentences, with no character or object names. Output JSON only: "
                '{"invariant_tool":"..."}\n\n' + q["experience"]
            ),
        )


def dynamic_jobs(data, records):
    for q in data["loop_pairs"]:
        tool = records["loop_encode_z0|" + q["id"]]["pred"]
        yield (
            "loop_reconstruct_z1",
            q,
            (
                "Initial experience:\n"
                + q["experience"]
                + "\n\nYour invariant tool:\n"
                + tool
                + "\n\nBoundary Counterexample: The artifact below shares superficial similarities with your concept, yet it does NOT realize the target structure. "
                "Revise and sharpen your domain-agnostic structural invariant tool (<= 2 sentences, <= 50 words, zero character/object names) "
                "so it includes the initial experience while strictly excluding this counterexample.\n"
                + q["counterexample"]
                + '\n\nOutput JSON only: {"invariant_tool":"..."}'
            ),
        )


def heldout_jobs(data, records):
    for q in data["loop_queries"]:
        for stage, source in [("z0", "loop_encode_z0"), ("z1", "loop_reconstruct_z1")]:
            tool = records[source + "|" + q["target"]]["pred"]
            yield (
                "loop_eval_" + stage,
                q,
                (
                    "Which candidate best realizes this structural invariant?\n"
                    + tool
                    + "\n\n"
                    + ("Choose a labeled panel in the montage." if q["images"] else options(q))
                    + "\n"
                    + CHOICE
                ),
            )


def extract(raw, field):
    decoder = json.JSONDecoder()
    for match in reversed(list(re.finditer(r"\{", raw))):
        try:
            obj, _ = decoder.raw_decode(raw[match.start() :])
            val = obj.get(field)
            if isinstance(val, str) and val.strip():
                return val.strip()
        except ValueError:
            continue
    if field == "choice":
        letters = re.findall(r"\b[A-D]\b", raw)
        return letters[-1] if letters else None
    if field == "invariant_tool":
        return raw.strip()
    return None


def score(arm, q, raw):
    if arm.startswith("recomb"):
        a, b, ok = check_pair(q["pair_id"], raw)
        return dict(z1=a, z2=b, correct=ok)
    if "answer" not in q:
        tool = extract(raw, "invariant_tool")
        return dict(pred=tool, words=len(tool.split()), json_tool=tool != raw.strip())
    pred = extract(raw, "answer" if arm.startswith("exact") else "choice")
    if q.get("domain") == "lo_shu" and pred:
        pred = re.sub(r"\s*,\s*", ",", pred)
    result = dict(answer=q["answer"], pred=pred, correct=pred == q["answer"])
    if "foil_letter" in q:
        result.update(foil_confusion=pred == q["foil_letter"])
    return result


def fi_path(model):
    return HERE / "results" / f"fi_{model}.json"


def run(model, workers):
    data = read(ITEMS)
    path = fi_path(model)
    digest = hashlib.sha256(ITEMS.read_bytes()).hexdigest()
    with exclusive(path):
        out = (
            read(path)
            if path.exists()
            else dict(
                model=model,
                base=credentials()[0],
                items_sha256=digest,
                records={},
                api_failure_history=[],
            )
        )
        assert out["model"] == model and out["items_sha256"] == digest
        records = out["records"]

        def save():
            out["api_fail"] = sum(not complete(r) for r in records.values())
            out["completed"] = len(records) - out["api_fail"]
            atomic(path, out)

        for stage in (static_jobs(data), dynamic_jobs(data, records), heldout_jobs(data, records)):
            jobs = {arm + "|" + q["id"]: (arm, q, prompt) for arm, q, prompt in stage}

            def request(uid):
                _, q, prompt = jobs[uid]
                images = [
                    dict(
                        type="image_url",
                        image_url=dict(
                            url="data:image/jpeg;base64,"
                            + base64.b64encode((ROOT / p).read_bytes()).decode()
                        ),
                    )
                    for p in q.get("images", [])
                ]
                opts = retry_options(records.get(uid, {}).get("failed_attempts", []), model)
                return call(
                    model, images + [dict(type="text", text=prompt)] if images else prompt, **opts
                )

            def accept(uid, result):
                arm, q, prompt = jobs[uid]
                attempts = records.get(uid, {}).get("failed_attempts", [])
                if result["ok"]:
                    result.update(score(arm, q, result["raw"]))
                else:
                    error = failure_entry(uid, result)
                    attempts.append(error)
                    out["api_failure_history"].append(error)
                records[uid] = dict(
                    id=q["id"],
                    arm=arm,
                    failed_attempts=attempts,
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    **result,
                )

            execute(
                model, workers, list(jobs), lambda uid: complete(records.get(uid)), request, accept, save
            )
        assert len(records) == 552 and all(map(complete, records.values()))
        print(model, "completed", len(records), "api_fail=0", flush=True)


def launch(fn):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16, help="simultaneous calls per model")
    parser.add_argument("--model", choices=MODELS, action="append")
    args = parser.parse_args()
    assert args.workers > 0
    print("PID", os.getpid(), "workers per model", args.workers, flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for job in as_completed(
            [pool.submit(fn, m, args.workers) for m in dict.fromkeys(args.model or MODELS)]
        ):
            job.result()


if __name__ == "__main__":
    launch(run)
