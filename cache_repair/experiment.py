"""Fresh model runs for a CPU cache repair experiment. Execute from this directory."""

import argparse
import collections
import gc
import hashlib
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

from verify import configuration, digest, prompts, validate

ort.disable_telemetry_events()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sessions(spec, path):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == spec["sha"], "unexpected model")
    graph = onnx.load(path, load_external_data=False)
    require(not any(t.external_data for t in graph.graph.initializer), "external weights")
    targets = [n for n in graph.graph.node if (n.domain, n.op_type) == ("com.microsoft", "MatMulNBits")]
    require(len(targets) == spec["count"], "wrong projection count")
    widths = collections.Counter()
    for n in targets:
        at = {a.name: a.i for a in n.attribute}
        widths[(at["bits"], at["block_size"])] += 1
    result = {}
    for level in (0, 4):
        for n in targets:
            attr = [a for a in n.attribute if a.name == "accuracy_level"]
            require(len(attr) <= 1, "duplicate attribute")
            if attr:
                attr[0].i = level
            else:
                n.attribute.append(helper.make_attribute("accuracy_level", level))
        require(
            all([a.i for a in n.attribute if a.name == "accuracy_level"] == [level] for n in targets),
            "level",
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = 2, 1
        # Avoid retaining an extra serialized copy of each graph in Python.
        with tempfile.NamedTemporaryFile(suffix=".onnx") as saved:
            saved.write(graph.SerializeToString())
            saved.flush()
            runtime = ort.InferenceSession(saved.name, opts, providers=["CPUExecutionProvider"])
        require(runtime.get_providers() == ["CPUExecutionProvider"], "provider mismatch")
        result[level] = runtime
    return result, {f"{b}b-{s}": k for (b, s), k in widths.items()}


def clip(cache, count):
    if not 0 <= count <= cache[0].shape[2]:
        raise ValueError("bad cache slice")
    return tuple(a[:, :, :count, :] for a in cache)


class Decoder:
    def __init__(self, spec, runtime):
        self.runtime = runtime
        layers, self.h, self.w = spec["layout"]
        self.keys = [f"past_key_values.{i}.{k}" for i in range(layers) for k in ("key", "value")]
        self.outputs = ["logits"] + [k.replace("past_key_values", "present") for k in self.keys]
        self.positions = "position_ids" in [a.name for a in runtime.get_inputs()]

    def empty(self):
        return tuple(np.empty((1, self.h, 0, self.w), np.float32) for _ in self.keys)

    def __call__(self, ids, state):
        n = state[0].shape[2]
        end = n + len(ids)
        require(ids and end <= 512, "out of range")
        feed = dict(zip(self.keys, state, strict=True))
        feed.update(
            input_ids=np.asarray([ids], dtype=np.int64), attention_mask=np.ones((1, end), dtype=np.int64)
        )
        if self.positions:
            feed["position_ids"] = np.arange(n, end, dtype=np.int64)[None, :]
        y, *kv = self.runtime.run(self.outputs, feed)
        require(y.shape[:2] == (1, len(ids)) and np.isfinite(y).all(), "invalid logits")
        require(all(a.shape == (1, self.h, end, self.w) for a in kv), "wrong cache shape")
        return y[0], tuple(kv)


def describe(scores, ref, alt):
    return {
        "id": int(scores.argmax()),
        "delta": float(scores[ref]) - float(scores[alt]),
        "sha": hashlib.sha256(scores.tobytes()).hexdigest(),
    }


def panel(d, prompt, stop, limit):
    # Only the reference advances the shared input. No hybrid cache survives a diagnostic call.
    state = {lv: d[lv].empty() for lv in (0, 4)}
    prefix = list(prompt)
    tokens, fast, events = [], [], []
    for step in range(1, limit + 1):
        ids = prefix if step == 1 else prefix[-1:]
        y0, s0 = d[0](ids, state[0])
        y4, s4 = d[4](ids, state[4])
        a, b = int(y0[-1].argmax()), int(y4[-1].argmax())
        tokens.append(a)
        fast.append(b)
        if a != b:

            def check(level, inputs, previous, a=a, b=b):
                return describe(d[level](inputs, previous)[0][-1], a, b)

            row = {"reference": describe(y0[-1], a, b), "candidate": describe(y4[-1], a, b)}
            if step > 1:
                row["retry"] = check(0, ids, state[4])
                row["swap"] = check(4, ids, state[0])
                for offset, name in enumerate(("keys", "values")):
                    mixed = tuple(state[0 if i % 2 == offset else 4][i] for i in range(len(state[0])))
                    row[name] = check(0, ids, mixed)
                for w in (4, 16, 64):
                    if step >= w:
                        row[f"last{w}"] = check(0, prefix[-w:], clip(state[4], len(prefix) - w))
            row["full"] = check(0, prefix, d[0].empty())
            events.append({"step": step, "cells": row})
        state = {0: s0, 4: s4}
        prefix.append(a)
        if a in stop:
            break
    return {"reference": tokens, "candidate": fast, "events": events}


def generate(decoder, prompt, stop, limit):
    kv, next_ids, out = decoder.empty(), prompt, []
    for _ in range(limit):
        y, kv = decoder(next_ids, kv)
        next_ids = [int(y[-1].argmax())]
        out.extend(next_ids)
        if out[-1] in stop:
            break
    return out


def checked(draft, verifier, prompt, stop, limit, block=4):
    # Both histories represent precisely the committed inputs except the last emitted token.
    # If a proposal fails, discard every uncommitted cache entry from BOTH sessions.
    require(limit > 0 and block >= 1, "empty decoding")
    ds, vs = draft.empty(), verifier.empty()
    out, log = [], []
    while len(out) < limit:
        entry = prompt if not out else out[-1:]
        previous = ds[0].shape[2]
        proposal = []
        for _ in range(min(block, limit - len(out))):
            y, ds = draft(entry if not proposal else proposal[-1:], ds)
            proposal.append(int(y[-1].argmax()))
            if proposal[-1] in stop:
                break
        batch = entry + proposal[:-1]
        z, vs = verifier(batch, vs)
        choices = z[len(entry) - 1 :].argmax(axis=1).tolist()
        require(len(choices) == len(proposal), "output alignment")
        accepted = 0
        for suggested, actual in zip(proposal, choices, strict=True):
            out.append(actual)
            accepted += 1
            if suggested != actual or actual in stop:
                break
        used = previous + len(entry) + accepted - 1
        ds, vs = clip(ds, used), clip(vs, used)
        log.append({"draft": proposal, "verified": choices, "used": accepted})
        if out[-1] in stop:
            break
    return out, log


def previous_cases(previous, metadata, inventory):
    """A resume input must contain an ordered, nonempty and incomplete prefix of cases."""
    saved = {k: v for k, v in previous.items() if k != "cases"}
    current = {k: v for k, v in metadata.items() if k != "cases"}
    require(saved == current, "checkpoint environment does not match")
    done = previous["cases"]
    require(0 < len(done) < len(inventory), "expected a partial run")
    require(list(done) == list(inventory)[: len(done)], "unexpected checkpoint order")
    for key, record in done.items():
        require(record["prompt"] == digest(inventory[key]["ids"]), "changed prompt")
    return done


def experiment(key, path, small=False, checkpoint=None, resume_from=None):
    spec = configuration[key]
    runtimes, widths = sessions(spec, path)
    gc.collect()
    d = {k: Decoder(spec, r) for k, r in runtimes.items()}
    result = {
        "model": key,
        "sha": spec["sha"],
        "widths": widths,
        "runtime": ort.__version__,
        "threads": [2, 1],
        "numpy": np.__version__,
        "onnx": onnx.__version__,
        "provider": "CPUExecutionProvider",
        "os": platform.system(),
        "machine": platform.machine(),
        "cases": {},
    }
    inventory = prompts(key)
    if resume_from is not None:
        require(not small, "pilot-only runs cannot resume")
        result["cases"] = previous_cases(json.loads(resume_from.read_text()), result, inventory)
        print("Retaining completed prompts", list(result["cases"]), flush=True)
    for i, (case, p) in enumerate(inventory.items()):
        if case in result["cases"]:
            continue
        if small and case != "pilot":
            continue
        limit = spec["cap"] if case == "pilot" else 64
        t = time.perf_counter()
        args = (p["ids"], spec["stop"], limit)
        record = panel(d, *args)
        record["prompt"] = digest(p["ids"])
        # Run from the prompt only. No access to the panel tokens or states.
        order = ("level0", "level4", "block4")
        timings = {}
        for name in order[i % 3 :] + order[: i % 3]:
            start = time.perf_counter()
            if name == "block4":
                record[name], record["blocks"] = checked(d[4], d[0], *args)
            else:
                record[name] = generate(d[int(name[-1])], *args)
            timings[name] = round(time.perf_counter() - start, 6)
        record["seconds"] = timings
        result["cases"][case] = record
        if checkpoint is not None:
            checkpoint.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
        print(
            key,
            ort.__version__,
            case,
            len(record["reference"]),
            len(record["events"]),
            record["level0"] == record["block4"],
            round(time.perf_counter() - t, 2),
            flush=True,
        )
    validate(result, small)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key", choices=configuration)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--pilot-only", action="store_true")
    cli.add_argument(
        "--resume-from", type=Path, help="Retain completed prompts from a separate checkpoint"
    )
    a = cli.parse_args()
    # Serialize writers to this results directory before checking for a completed run.
    import fcntl
    import os

    folder_fd = os.open(a.output.parent, os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(folder_fd, fcntl.LOCK_EX)
    if a.output.exists():
        prior = json.loads(a.output.read_text())
        require(
            prior["runtime"] == ort.__version__ and prior["model"] == a.key, "existing record mismatch"
        )
        validate(prior, a.pilot_only)
        print("Retained existing record. Use a new path for fresh inference.", a.output)
        raise SystemExit(0)
    checkpoint = a.output.with_suffix(".partial")
    if checkpoint.exists():
        raise FileExistsError("Unfinished record found. Use a new output path to rerun.")
    report = experiment(a.key, a.model, a.pilot_only, checkpoint, a.resume_from)
    checkpoint.rename(a.output)
