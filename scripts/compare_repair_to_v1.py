"""Pair an alternative repair arm with the original v1 sparse trajectories."""
import argparse
import json
from pathlib import Path

from compare_visible_repairs import pair
from trace_sparse_repairs import by_id, measured_log_ratio, predicted_types, seam_checks, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "repairs", "predictions"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--arm-name", required=True)
    args = parser.parse_args()
    arm = args.arm_name
    if arm in {"raw", "model", "length", "targets", "common"}:
        parser.error("Use a distinct name for the alternative arm")
    trace = by_id(args.trace)
    repairs = by_id(args.repairs)
    predictions = by_id(args.predictions)
    if trace.keys() != repairs.keys() or trace.keys() != predictions.keys():
        raise ValueError("Arm IDs differ from the original trace")
    for gid, record in trace.items():
        repair = repairs[gid]
        checks = seam_checks(repair.get("seam_checks", []))
        labels = predicted_types(predictions[gid])
        record["garment"][arm] = {"joint": repair["joint"], "accepted": repair.get("accepted", False)}
        for seam in record["seams"]:
            key = pair(*seam["pair"])
            check = checks.get(key, {})
            seam[arm] = {"label": labels.get(key, "missing"), "candidate_status": check.get("status"),
                             "candidate_value": check.get("value"), "candidate_log_ratio": measured_log_ratio(check)}
    report = summarize(list(trace.values()), compared=arm, reference="model")
    print(json.dumps({"compared_arm": arm, "reference_arm": "model", **report}, indent=2))


if __name__ == "__main__":
    main()
