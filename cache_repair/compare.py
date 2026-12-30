"""Compare a fresh replication with the shipped measurements. Ignore wall-clock times."""

import argparse
import json
from pathlib import Path

import audit_window
from audit import VERSIONS, check_witness, first_mismatch, read, run
from verify import ROOT, ensure


def focus_report(folder, baseline):
    expected, actual = audit_window.audit(baseline), audit_window.audit(folder)
    changes = []
    for x, y in zip(expected, actual, strict=True):
        ensure(x[:2] == y[:2], "different width labels")
        if x[2:6] != y[2:6]:
            changes.append({"runtime": x[0], "width": x[1], "expected": x[2:6], "observed": y[2:6]})
    rows = {}
    for tag, version in VERSIONS.items():
        a, b = [read(d / f"window-{tag}.json") for d in (baseline, folder)]
        matches = sum(
            p[method]["sha256"] == q[method]["sha256"]
            for p, q in zip(a["cells"], b["cells"], strict=True)
            for method in ("batch", "serial")
        )
        rows[version] = {
            "same_input_history": a["prior"] == b["prior"],
            "same_full_reset_token": a["reset"]["winner"] == b["reset"]["winner"],
            "identical_score_vectors_of_44": matches,
            "batch_recoveries": [x[1] for x in actual if x[0] == version and x[2] == x[4]],
            "serial_recoveries": [x[1] for x in actual if x[0] == version and x[2] == x[5]],
        }
    return {"checks": rows, "changed_anchor_or_replay_ids": changes}


def full_report(folder, baseline):
    results, rows = run(folder)
    _, original = run(baseline)
    expected = {(model, version, name): case for model, version, name, case in original}
    changes = []
    different_probes = []
    for model, version, name, case in rows:
        key = (model, version, name)
        ref = expected[key]
        for stream in ("reference", "candidate", "level0", "level4", "block4"):
            offset = first_mismatch(ref[stream], case[stream])
            if offset is not None:
                changes.append({"case": key, "stream": stream, "first_difference": offset})

        def event_ids(record):
            return {
                (event["step"], probe): cell["id"]
                for event in record["events"]
                for probe, cell in event["cells"].items()
            }

        if event_ids(ref) != event_ids(case):
            different_probes.append(key)
    combined = results["groups"]["all"]
    return {
        "changed_sequences": changes,
        "cases_with_different_probe_tokens_or_coverage": different_probes,
        "observed_summary": {
            k: combined[k] for k in ("cases", "decisions", "events", "recovery", "exact")
        },
    }


def compare(mode, folder, baseline=ROOT / "results"):
    report = {"scope": mode, "operator_ranking_changes": {}}
    ok = True
    for tag, version in VERSIONS.items():
        local, other = [read(d / f"witness-{tag}.json") for d in (baseline, folder)]
        for item in (local, other):
            ensure(item["runtime"] == version, "wrong runtime")
            check_witness(item)

        def winners(item):
            return {(r["bits"], r["block"], r["level"], r["peak"]): r["winner"] for r in item["rows"]}

        before, after = winners(local), winners(other)
        diffs = [k for k, v in before.items() if after[k] != v]
        report["operator_ranking_changes"][version] = diffs
        ok &= not diffs
    if mode in ("focus", "full"):
        focus = focus_report(folder, baseline)
        report["focus"] = focus
        ok &= not focus["changed_anchor_or_replay_ids"] and all(
            r["same_input_history"] and r["same_full_reset_token"] for r in focus["checks"].values()
        )
    if mode == "full":
        detail = full_report(folder, baseline)
        report["full"] = detail
        ok &= (
            not detail["changed_sequences"]
            and not detail["cases_with_different_probe_tokens_or_coverage"]
        )
    report["selected_token_ids_match"] = bool(ok)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("quick", "focus", "full"))
    parser.add_argument("results", type=Path, help="Subdirectory containing the fresh JSON files")
    args = parser.parse_args()
    result = compare(args.scope, args.results)
    print(json.dumps(result, indent=2))
    if not result["selected_token_ids_match"]:
        raise SystemExit(1)
