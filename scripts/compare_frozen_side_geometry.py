"""Score previously trained geometry-only seam heads on the same validation and local inputs."""

import argparse
import json
from pathlib import Path

from audit_frozen_native_side_intents import ARMS, SIDES, interpret, measure, samples
from edit_matched_cap_intents import read
from learn_panel_seam_context import predict
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_complete_published_frozen import read as table
from test_published_single_gather_edits import atomic_table, label
from transfer_sleeve_witnesses import cap_edges, held_out_models


def choices(geom, nets):
    roles = cap_edges(geom)
    for mode, net in nets.items():
        raw = json.dumps({"constraints": predict(net, geom)})
        yield (
            mode,
            tuple(interpret(geom, raw, s, roles, float("inf"))[0] for s in SIDES),
        )
    excess = [measure(geom, s, roles)[1] for s in SIDES]
    for t in (0.5, 3.0):
        yield f"ruler_{t}mm", tuple(int(e > t) for e in excess)


def summary(rows):
    result = []
    for arm in sorted({r["arm"] for r in rows}):
        for m in sorted({r["method"] for r in rows}):
            for sub in ("all", "different_class"):
                grp = [
                    r
                    for r in rows
                    if r["arm"] == arm
                    and r["method"] == m
                    and (sub == "all" or r["different_class"])
                ]
                result.append(
                    {
                        "arm": arm,
                        "method": m,
                        "subset": sub,
                        "designs": len(grp),
                        "both": sum(x["both"] for x in grp),
                        "abstained": sum(x["abstained"] for x in grp),
                        "false_gather": sum(x["false_gather"] for x in grp),
                        "missed_gather": sum(x["missed_gather"] for x in grp),
                    }
                )
    return result


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    audit = read(a.audit / "protocol.json")
    scores = {
        int(r["rank"]): r
        for r in table(a.audit / "scores.csv")
        if r["method"] == "operator_only" and r["arm"] == "clean"
    }
    _, clean = samples(a.validation / "clean")
    cases = {gid: n for n, gid in enumerate(clean, 1) if n in scores}
    if set(cases) != set(audit["source_digests"]):
        raise ValueError("Different source roster")
    nets = held_out_models(
        a.weights, a.training, {clean[gid][0]["design_id"] for gid in cases}
    )
    controls = {k: digest(a.weights / (k + ".pt")) for k in nets}
    record_json(
        a.out / "protocol.json",
        {
            "audit": digest(a.audit / "protocol.json"),
            "weights": controls,
            "script": digest(Path(__file__)),
            "checked_designs": len(cases),
            "preexisting_thresholds_mm": [0.5, 3.0],
        },
    )
    rows = []
    for arm in ARMS:
        if audit["arms"][arm]["protocol"] != digest(
            a.validation / arm / "batch_protocol.json"
        ):
            raise ValueError("Changed validation inputs")
        records = clean if arm == "clean" else samples(a.validation / arm)[1]
        for gid, n in cases.items():
            truth = tuple(int(scores[n][s + "_source"]) for s in SIDES)
            geom = json.loads(records[gid][0]["geometry_text"])
            for m, flags in choices(geom, nets):
                rows.append(
                    {
                        "arm": arm,
                        "rank": n,
                        "method": m,
                        "source": label(truth),
                        "selected": "" if None in flags else label(flags),
                        "different_class": int(truth[0] != truth[1]),
                        "both": int(flags == truth),
                        "abstained": int(None in flags),
                        "false_gather": sum(
                            t == 0 and v == 1 for t, v in zip(truth, flags, strict=True)
                        ),
                        "missed_gather": sum(
                            t == 1 and v == 0 for t, v in zip(truth, flags, strict=True)
                        ),
                    }
                )
    atomic_table(a.out / "scores.csv", rows)
    atomic_table(a.out / "summary.csv", summary(rows))
    if a.local:
        protocol = read(a.local / "protocol.json")
        if protocol["audit"] != digest(a.audit / "protocol.json") or protocol[
            "records"
        ] != digest(a.local / "queries.jsonl"):
            raise ValueError("Different native local questions")
        inputs = {
            r["id"]: r
            for r in (
                json.loads(l)
                for l in (a.local / "queries.jsonl").read_text().splitlines()
            )
        }
        acts = {
            (int(r["rank"]), r["damage"], r["mask"]): r
            for r in table(a.local / "damage_action_bank.csv")
        }
        out = []
        for key, c in protocol["cases"].items():
            if c["available"]:
                flags = dict(choices(json.loads(inputs[key]["geometry_text"]), nets))
            else:
                flags = dict.fromkeys(
                    (*nets, "ruler_0.5mm", "ruler_3.0mm"), (None, None)
                )
            for m, v in flags.items():
                selected = "" if None in v else label(v)
                r = acts.get((c["rank"], c["side"], selected), {})
                out.append(
                    {
                        "rank": c["rank"],
                        "damaged_side": c["side"],
                        "source": c["source"],
                        "method": m,
                        "available": c["available"],
                        "incoming_changed": c.get("changed"),
                        "selected": selected,
                        "correct": int(selected == c["source"] and c["available"]),
                        "repair": int(r.get("repair", 0)),
                        "edit": int(r.get("edit", 0)),
                        "joint": int(r.get("joint", 0)),
                    }
                )
        atomic_table(a.out / "local_results.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "audit", "weights", "training", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--local", type=Path)
    run(p.parse_args())
