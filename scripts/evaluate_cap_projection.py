"""Run both editors on the same cuts and grade unchanged, previously recorded decisions."""

import argparse
from itertools import product
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_sleeve_span_edits import trial
from test_visible_cap_scan import decision


def case(a, gid):
    file = gid.split("__")[-1] + ".json"
    old, row, edits, scan = [read(root / file) for root in (a.cad, a.cohort, a.edits, a.scan)]
    if any(r["id"] != gid for r in (old, row, edits, scan)):
        raise ValueError("Different paired garment")
    actions = {f"{x}{y}": [x, y] for x, y in product((0, 1), repeat=2)}
    scores = trial(row, edits, read(a.decisions)["rows"][gid]["decisions"], a.dataset,
                   actions, chain=True, project=True, inverse=bool(a.previous))
    binary = {}
    for key in actions:
        if old["binary_actions"][key] != scores[key + "/guarded_chain"]:
            raise ValueError("Original executed action changed")
        binary[key] = scores[key + "/projected_chain"]
    decisions = {"oracle": ["10"]}
    for method in ("cloth/0/local", "cloth/0/global", "person/0/local"):
        selected = []
        for i, j in product((0, 1), repeat=2):
            pair = [decision(scan["scores"].get(f"{h}{i}_vs_{j}", {}).get(method, {}).get("margin_mm"))
                    for h in ("gather", "plain")]
            selected.append(None if None in pair else "".join(map(str, pair)))
        decisions[method] = selected
    counts = {}
    for method, keys in decisions.items():
        saved = old["binary_actions"]
        before = all(k is not None and saved[k]["joint"] for k in keys)
        after = all(k is not None and binary[k]["joint"] for k in keys)
        if method != "oracle" and before != scan["counts"][method]["cad"]:
            raise ValueError("Original scan-to-edit outcome changed")
        counts[method] = {"before": int(before), "after": int(after)}
    result = {"id": gid, "original": old["binary_actions"], "projected": binary, "counts": counts}
    if a.previous:
        previous = read(a.previous / file)
        if result != previous:
            raise ValueError("Original projection trial failed to replay")
        for variant in ("inverse_anchor", "guarded_inverse"):
            result[variant] = {key: scores[key + "/" + variant] for key in actions}
            for method, keys in decisions.items():
                counts[method + "/" + variant] = {"before": counts[method]["after"],
                    "after": int(all(k is not None and result[variant][k]["joint"] for k in keys))}
    return result


def run(a):
    ids = read(a.registration)["cases"]
    if read(a.scan / "protocol.json")["cad"] != digest(a.cad / "summary.json"):
        raise ValueError("Scan did not use this CAD cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {
        "registration": digest(a.registration), "cad": digest(a.cad / "summary.json"),
        "scan": digest(a.scan / "summary.json"), "decisions": digest(a.decisions),
        "previous_projection": digest(a.previous / "summary.json") if a.previous else None,
        "inverse": digest(Path(__file__).with_name("select_native_cap_anchor.py")) if a.previous else None,
        "cohort": digest(a.cohort / "summary.json"), "edits": digest(a.edits / "summary.json"),
        "scripts": {n: digest(Path(__file__).with_name(n + ".py")) for n in
                    ("evaluate_cap_projection", "project_cap_neighbors", "test_sleeve_span_edits")},
    })
    totals = {}
    for gid in ids:
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            record_json(f, case(a, gid))
        r = read(f)
        if r["id"] != gid:
            raise ValueError("Different stored garment")
        for m, v in r["counts"].items():
            counts = totals.setdefault(m, {"before": 0, "after": 0, "gained": [], "lost": []})
            for key in ("before", "after"):
                counts[key] += v[key]
            if v["before"] != v["after"]:
                counts["gained" if v["after"] else "lost"].append(gid)
    record_json(a.out / "summary.json", {"garments": len(ids), "methods": totals})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path)
    for k in ("cad", "scan", "registration", "cohort", "edits", "decisions", "dataset", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
