"""Join held-out sleeve repair outcomes to the same design's pristine control."""

import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
from prepare_recovered_drapes import record_json


def summarize(selection, run, ids=None):
    study = json.loads(selection.read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    if protocol["input"] != hashlib.sha256(selection.read_bytes()).hexdigest():
        raise ValueError("Different selection")
    result = {}
    for view in ("sparse", "broad"):
        for model in protocol["models"]:
            rows = [
                t
                for t in study["traces"]
                if (t["view"], t["model"]) == (view, model)
                and (ids is None or t["id"] in ids)
            ]
            counts = Counter()
            arms = {a: Counter() for a in protocol["arms"]}
            for t in rows:
                rid = t["id"]
                f = hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"
                clean, damaged = [
                    json.loads((run / (v + "_" + model + "_" + f)).read_text())
                    for v in ("clean", view)
                ]
                if any(
                    r["id"] != rid or r["model"] != model or r["view"] != v
                    for r, v in ((clean, "clean"), (damaged, view))
                ):
                    raise ValueError("Inconsistent garment record")
                counts["n"] += 1
                counts["parse_failures"] += int(
                    "parse_failure" in clean or "parse_failure" in damaged
                )
                counts["reference_valid"] += clean["pristine_pass"]
                counts["broken"] += damaged["broken"]
                counts["measured_status_disagreements"] += int(
                    t["broken"] != damaged["broken"]
                )
                for a, n in arms.items():
                    c = clean["arms"].get(a)
                    d = damaged["arms"].get(a)
                    clean_pass = bool(
                        c and c["lost"] == 0 and c["untouched_over_1mm"] == 0
                    )
                    n["clean_preserved"] += clean_pass
                    if d is None:
                        continue
                    n["lost_seams"] += d["lost"]
                    n["drafts_losing_valid_seams"] += d["lost"] > 0
                    n["target_pass"] += d["target_pass"]
                    if damaged["broken"] and d["target_pass"]:
                        n["recovered"] += 1
                        preserved = d["lost"] == 0 and d["untouched_over_1mm"] == 0
                        n["preserved_recovery"] += preserved
                        n["joint_clean"] += preserved and clean_pass
            result[view + "_" + model] = {
                "counts": dict(counts),
                "arms": {a: dict(n) for a, n in arms.items()},
            }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("selection", "run", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--strata", type=Path)
    a = p.parse_args()
    result = summarize(a.selection, a.run)
    if a.strata:
        if (
            hashlib.sha256(a.strata.read_bytes()).hexdigest()
            != json.loads(a.selection.read_text())["roster"]
        ):
            raise ValueError("Different paired design strata")
        pairs = json.loads(a.strata.read_text())["pairs"]
        result["by_program"] = {
            s: summarize(a.selection, a.run, {r[s] for r in pairs})
            for s in ("asymmetric", "symmetric")
        }
    record_json(a.out, result)
