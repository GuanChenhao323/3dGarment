"""Pair two sealed searches by image. No reference input to search or selection."""

import argparse
import json
from pathlib import Path

from check_drawn_requests import structure_loss
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_role_amount import assess
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand

POLICIES = ("original", "reserve")
METHODS = ("post", "fixed", "equal", "learned")
METRICS = (
    "complete",
    "verified",
    "exact_verified",
    "t2",
    "strict",
    "iou_ppm",
    "f1_ppm",
    "generation_rejected",
    "solver_failed",
    "matched",
    "over",
    "fixed",
    "harmed",
    "t1_fail",
)
LEVELS = (
    "beam_count",
    "beam_graph",
    "count",
    "graph",
    "signed",
    "unsigned",
    "counts",
    "drawn",
)


def view(d, g, ref):
    z = structure_loss(d, g, ref)
    loss = z.pop("failure")
    z.update(
        count=int(loss not in ("count", "rejected")),
        graph=int(loss in ("complete", "incomplete")),
        signed=g["signed"],
        unsigned=g["unsigned"],
        counts=len({len(shape(b["actions"])[1]) for b in d["beam"]}),
        drawn=int(loss != "rejected"),
    )
    e = d["entry"]
    methods = {}
    drawings = {}
    for m in METHODS:
        v = g["scores"][m]
        self_ok = 0
        if v["valid"]:
            owner = "free" if m in ("post", "fixed") else e["owners"][m]
            k = m if owner == "free" else owner
            if owner not in drawings:
                obj = e["drafts"][owner]["geometry"]
                p, _, err = parse_output(compact(obj), "geometry")
                if err:
                    raise ValueError("Invalid projection")
                drawings[owner] = obj, p
            obj, p = drawings[owner]
            q = restore(p, **e["steps"][k]["step"])
            ops = expand(
                obj, e["rules"]["equal" if m in ("equal", "post") else "learned"]
            )
            oracle = g["proof"][owner]["initial"]["ops"]
            if sum(int(residual(q, t) > 3) for t in oracle) != v["over"]:
                raise ValueError("Changed execution")
            self_ok = int(bool(ops) and all(residual(q, t) <= 3 for t in ops))
        methods[m] = {
            **{k: v[k] for k in METRICS},
            "self": self_ok,
            "self_verified": self_ok * v["verified"],
        }
    return {"levels": z, "methods": methods}


def paired(rows):
    structures = []
    scores = []
    diffs = []
    for tag in ("all", "seen", "unseen", "changed"):
        seq = [
            r
            for r in rows
            if tag in ("all", r["support"]) or (tag == "changed" and r["changed"])
        ]
        if not seq:
            continue
        n = len(seq)
        for stage in POLICIES:
            structures.append(
                dict(
                    support=tag,
                    stage=stage,
                    n=n,
                    **{k: sum(r[stage]["levels"][k] for r in seq) for k in LEVELS},
                )
            )
            for m in METHODS:
                group = [r[stage]["methods"][m] for r in seq]
                sums = {k: sum(g[k] for g in group) for k in group[0]}
                for k in ("iou_ppm", "f1_ppm"):
                    sums[k] = round(sums[k] / n)
                scores.append(dict(support=tag, stage=stage, method=m, n=n, **sums))
        for m in ("levels", *METHODS):
            for k in (
                LEVELS[:-2]
                if m == "levels"
                else ("complete", "t2", "verified", "exact_verified", "self_verified")
            ):
                change = []
                for r in seq:
                    b, a = [
                        r[p]["levels"] if m == "levels" else r[p]["methods"][m]
                        for p in POLICIES
                    ]
                    change.append(a[k] - b[k])
                diffs.append(
                    {
                        "support": tag,
                        "method": m,
                        "metric": k,
                        "n": n,
                        "gain": change.count(1),
                        "loss": change.count(-1),
                    }
                )
    return {"scores.csv": scores, "strata.csv": structures, "pairs.csv": diffs}


def run(paired_inputs, refs, draw, grade, proposal, out, first):
    roots = (draw, grade, proposal)
    meta, files = zip(
        *(
            inputs(root, "all", s)
            for root, s in zip(
                roots,
                ("draw_role_amount", "grade_role_amount", "draw_count_reserve"),
                strict=True,
            )
        ),
        strict=True,
    )
    hashes = [digest(x / "all/done.json") for x in roots]
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and meta[0]["paired"] == digest(paired_inputs / "paired.json")
        and meta[1]["refs"] == digest(refs)
        and meta[1]["source"] == meta[2]["baseline"] == hashes[0]
    ):
        raise ValueError("Different predictions")
    cases = cohort(paired_inputs, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "check_drawn_requests",
                    "free_boundary_lengths",
                    "grade_role_amount",
                    "score_anonymous_beam",
                    "score_coupled_images",
                    "score_stitch_program",
                    "repair_rectangular_panels",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    results = {}
    rows = []
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        ref = cases[i - 1]
        d, g, p = [checked(root, f, i) for root, f in zip(roots, files, strict=True)]
        if (
            not g["input"] == p["baseline"] == files[0][name]
            or g["design"] != ref["design_id"]
        ):
            raise ValueError("Unpaired case")
        if pilot and i <= 120:
            row = checked(out, pilot["files"], i)
        else:
            if p["changed"]:
                h = assess((p, ref, g["support"] == "seen", stamp, files[2][name]))
                evidence = h
            else:
                if p["entry"] != d["entry"]:
                    raise ValueError("Changed drawing")
                h = g
                evidence = None
            row = {
                "rank": i,
                "source": stamp,
                "support": g["support"],
                "changed": p["changed"],
                "original": view(d, g, ref),
                "reserve": view(p, h, ref),
                "proof": evidence,
            }
            record_json(out / name, json.loads(compact(row)))
        results[name] = digest(out / name)
        rows.append(row)
        if i % 40 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", results, paired(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired_inputs", "refs", "draw", "grade", "proposal", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
