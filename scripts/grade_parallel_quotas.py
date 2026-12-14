"""Compare feasible plan and final graph coverage including every rejected image."""

import argparse
import json
from pathlib import Path

from balance_panel_quotas import status
from beam_contour_capacity import probe
from compare_vertex_transfer import inputs
from decode_parallel_quotas import STAGES
from direct_gather_mode import finish
from draw_port_stream import checked
from partition_planned_support import GROUPS
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure
from train_planned_stitches import ARMS

FAIL = ("prefix", "unclosed", "short", "empty", "length")
MODES = ("original", "joint")
KEYS = (
    "panels",
    "stitches",
    "both",
    "degrees",
    "incidence",
    "sewn_order",
    "oriented",
    "collapsed",
    "exact",
)


def evaluate(target, r, old):
    out = {}
    for stage, v in r["plans"].items():
        state = status(v["plan"])
        if state != v["status"] or state not in ("ok", *FAIL):
            raise ValueError("Unknown status")
        out[stage] = {}
        for a in ARMS:
            out[stage][a] = {}
            for m in MODES:
                if state != "ok":
                    if a in v:
                        raise ValueError("Unreported fallback")
                    z = dict.fromkeys(KEYS, 0)
                else:
                    seq = v[a][m]
                    data = shape(seq)
                    q = compare(data, target)
                    q["degrees"] = probe(*data, target)["degrees"]
                    z = {k: q[k] for k in KEYS}
                    if stage == "serial" and any(
                        q[k] != old["results"]["blind"][a][m][k]
                        for k in q
                        if k != "degrees"
                    ):
                        raise ValueError("Different serial baseline")
                z.update({k: int(state == k) for k in FAIL})
                z.update(
                    valid=int(state == "ok"),
                    proposed=int(len(v["plan"]) == len(target[0])),
                )
                out[stage][a][m] = z
        for key in ("both", "valid", "degrees", "panels", "stitches"):
            if len({out[stage][a][m][key] for a in ARMS for m in MODES}) != 1:
                raise ValueError("Plan dependent on arm")
    return out


def tables(rows):
    report = []
    for tag in ("all", "unseen", *GROUPS):
        g = [r["results"] for r in rows if tag in r["tags"]]
        if not g:
            continue
        for stage in STAGES:
            for arm in ARMS:
                for mode in MODES:
                    a = [z[stage][arm][mode] for z in g]
                    b = [z["serial"][arm][mode] for z in g]
                    sums = {k: sum(v[k] for v in a) for k in a[0]}
                    for k in ("both", "degrees", "incidence", "exact"):
                        for label, d in (("gain", 1), ("loss", -1)):
                            sums[k + "_" + label] = sum(
                                u[k] - v[k] == d for u, v in zip(a, b, strict=True)
                            )
                    report.append(
                        dict(
                            support=tag,
                            stage=stage,
                            arm=arm,
                            method=mode,
                            n=len(g),
                            **sums,
                        )
                    )
    return {"scores.csv": report}


def run(paired, refs, decoded, prior, out, first):
    part = "first" if first else "all"
    dm, df = inputs(decoded, part, "decode_parallel_quotas")
    pm, pf = inputs(prior, "all", "reassign_planned_edges")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and pm["refs"] == digest(refs)
        and dm["paired"] == digest(paired / "paired.json")
        and not dm["small"]
    ):
        raise ValueError("Development split mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "balance_panel_quotas",
                    "beam_contour_capacity",
                    "decode_parallel_quotas",
                    "score_anonymous_beam",
                    "score_prefix_beam",
                    "score_coupled_images",
                    "stitch_topology",
                    "partition_planned_support",
                    "audit_sewn_order",
                    "draw_port_stream",
                )
            ),
            "prior": digest(prior / "all/done.json"),
            "decoded": digest(decoded / "protocol.json"),
            "refs": pm["refs"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_parallel_quotas")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            r = checked(out, pilot, i)
            if r["input"] != df[name]:
                raise ValueError("Pilot mismatch")
        else:
            d = checked(decoded, df, i)
            p = checked(prior, pf, i)
            result = evaluate(structure(json.loads(ref["geometry_text"])), d, p)
            r = {
                "rank": i,
                "source": stamp,
                "input": df[name],
                "tags": p["tags"],
                "results": result,
            }
            record_json(out / name, r)
        rows.append(r)
        files[name] = digest(out / name)
    if len(rows) != (8 if first else 388):
        raise ValueError("Missing reference")
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "decoded", "prior", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
