"""Request a second form only when one valid material envelope cannot explain the original reading."""

import argparse
import json
from pathlib import Path

from run_chunked_validation import digest


ARMS = ("keep", "undo")


def read(path):
    return json.loads(path.read_text())


def clean(report):
    drape = read(report).get("drape", {})
    return bool(drape.get("static") and drape["body_collisions"] == drape["self_collisions"] == 0)


def assess(reading, target_clean, libraries, error_mm):
    if not target_clean or any(not obj["clean"] for lib in libraries for obj in lib.values()):
        return {"action": None, "reason": "invalid assembly"}
    if reading is None or any(obj["mm"] is None for lib in libraries for obj in lib.values()):
        return {"action": None, "reason": "missing tape"}
    tape = 10 * round(reading / 10)
    possible = []
    for arm in ARMS:
        endpoints = [lib[arm]["mm"] for lib in libraries]
        if min(endpoints) - error_mm <= tape <= max(endpoints) + error_mm:
            possible.append(arm)
    if len(possible) == 1:
        return {"action": possible[0], "reason": "unique"}
    return {"action": None, "reason": "overlap" if possible else "outside both"}


def run(root):
    targets = root / "targets"
    protocol = targets / "protocol.json"
    rows = []
    for gid in read(protocol)["ids"]:
        sid = gid.split("__")[-1]
        views = {}
        for percent in (100, 90):
            libs = []
            for material in (0, 15):
                source = root / (("ref_" if percent == 100 else "diagnostic_") + str(material))
                if percent == 100:
                    values = read(source / sid / "scores.json")["candidates"]
                    lengths = {arm: (values[arm] or {}).get("length_mm") for arm in ARMS}
                else:
                    samples = [r["refs_mm"] for r in read(source / "summary.json")["rows"] if r["id"] == gid]
                    if len(samples) != 4 or any(s != samples[0] for s in samples):
                        raise ValueError("Inconsistent diagnostic candidates")
                    lengths = samples[0]
                libs.append({arm: {"mm": lengths[arm], "clean": clean(source / sid / arm / "result.json")}
                             for arm in ARMS})
            views[percent] = libs
        form_rows = read(root / "form90/summary.json")["rows"]
        for obs in read(targets / sid / "trace.json")["observations"]:
            arm, repeat = obs["truth"], str(obs["repeat"])
            match, = [r for r in form_rows if (r["id"], r["percent"], r["truth"], str(r["repeat"])) ==
                      (gid, 90, arm, repeat)]
            first = assess(obs["hem_mm"], clean(targets / sid / arm / repeat / "result.json"), views[100], 10)
            second = assess(match["hem_mm"], match["clean"], views[90], 10)
            action = first["action"] or second["action"]
            rows.append({"id": gid, "truth": arm, "repeat": repeat, "original": first, "diagnostic": second,
                         "requested_second": first["action"] is None, "action": action,
                         "strict_joint": action == arm and obs["supplied_joint"]})
    return {"source": digest(Path(__file__)), "target_protocol": digest(protocol), "error_mm": 10, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    result = run(a.study)
    if a.out.exists():
        if read(a.out) != result:
            raise ValueError("Existing interval scores differ")
    else:
        with a.out.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
