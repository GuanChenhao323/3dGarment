"""Repeat the constant-amount intervention on the independently trained projected generator."""

import argparse
import json
from pathlib import Path

import numpy as np
from direct_gather_mode import HEADS, POLICIES, assess_case, finish, summarize
from direct_gather_mode import helpers as scoring_sources
from draw_port_stream import archive, checked
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from solve_modal_gather import mode, solve
from transfer_vertex import helpers as model_sources

from sewable.gen.stitch_program import compact


def helpers():
    return {
        **model_sources(),
        **scoring_sources(),
        **signature(("transfer_vertex", "direct_gather_mode", "grade_transfer_vertex")),
    }


def predictions(pred):
    src, files = archive(pred, "transfer_vertex")
    if src["small"] or src["helpers"] != model_sources():
        raise ValueError("Wrong generator")
    return src, files


def predict(data, pred, out, first):
    src, files = predictions(pred)
    meta = read(data / "protocol.json")
    if (
        meta["pilot"]
        or meta["paired"] != src["paired"]
        or meta["files"]["program.npy"] != digest(data / "program.npy")
    ):
        raise ValueError("Changed training labels")
    val, count, n = mode(np.load(data / "program.npy", allow_pickle=False))
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "input": digest(pred / "all/done.json"),
            "value": val,
            "count": count,
            "n": n,
            "training": digest(data / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    proof = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        a = checked(pred, files, i)
        path = out / name
        if not path.exists():
            d = a["direct"]
            drawing = {"rank": i, **d["drawing"]}
            if drawing["status"] == "ok":
                paths = solve(drawing, {"rank": i, "status": "ok", **a["rules"]}, val)[
                    "paths"
                ]
                for k in HEADS:
                    if k not in paths and d["solutions"][k] != d["solutions"]["equal"]:
                        raise ValueError("Changed equality fallback")
            else:
                paths = {}
            record_json(
                path, {"rank": i, "source": stamp, "input": files[name], "paths": paths}
            )
        r = read(path)
        if r["source"] != stamp or r["rank"] != i or r["input"] != files[name]:
            raise ValueError("Wrong case")
        proof[name] = digest(path)
    finish(out, "first" if first else "all", proof)


def replay(entry, paths, base, ref):
    stats = base["checks"]["direct"]
    if entry["drawing"]["status"] == "ok":
        if not stats["raw"]["valid"]:
            raise ValueError("Missing scores")
        return assess_case(entry, paths, {"direct": stats, "proof": base["proof"]}, ref)
    if (
        paths
        or stats["raw"]["valid"]
        or any(not stats[k]["generation_rejected"] for k in ("equal", *HEADS))
    ):
        raise ValueError("Rejected drawing credited")
    return {"family": "rejected", "proof": {}, **{m: stats["equal"] for m in POLICIES}}


def score(paired, refs, pred, grade, fixed, out, first):
    src, files = predictions(pred)
    part = "first" if first else "all"
    ff = sealed(fixed, part)
    gf = sealed(grade, "all")
    cfg = read(fixed / "protocol.json")
    orig = read(grade / "protocol.json")
    if (
        src["paired"] != digest(paired / "paired.json")
        or cfg["code"] != digest(Path(__file__))
        or cfg["helpers"] != helpers()
        or cfg["value"] != 1.1
        or cfg["input"] != digest(pred / "all/done.json")
        or len(ff) != (8 if first else 500)
        or len(gf) != 503
        or orig["code"] != digest(Path(__file__).with_name("grade_transfer_vertex.py"))
        or orig["helpers"] != signature(orig["helpers"])
        or orig["refs"] != digest(refs)
        or orig["input"] != digest(pred / "protocol.json")
        or any(digest(Path("sewable/eval") / k) != v for k, v in orig["checks"].items())
    ):
        raise ValueError("Changed experiment")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "grade": digest(grade / "all/done.json"),
            "input": digest(fixed / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    proof = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: len(ff)], 1):
        name = f"case_{i:03d}.json"
        a = checked(pred, files, i)
        b = checked(grade, gf, i)
        f = checked(fixed, ff, i)
        if b["input"] != files[name] or f["input"] != files[name]:
            raise ValueError("Different input")
        path = out / name
        if not path.exists():
            r = replay(a["direct"], f["paths"], b, ref)
            record_json(
                path,
                json.loads(
                    compact(
                        {
                            "rank": i,
                            "source": stamp,
                            "fixed": ff[name],
                            "unseen": b["unseen"],
                            **r,
                        }
                    )
                ),
            )
        row = read(path)
        if (
            row["source"] != stamp
            or row["rank"] != i
            or row["fixed"] != ff[name]
            or row["unseen"] != b["unseen"]
        ):
            raise ValueError("Changed row")
        del row["proof"]
        rows.append(row)
        proof[name] = digest(path)
        if i % 25 == 0:
            print(i, flush=True)
    # The overall and paired tables retain failures. Matched-label strata describe parsed patterns only.
    tables = summarize(rows)
    finish(out, part, proof, tables)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    choices = ap.add_subparsers(required=True)
    for fn, paths in (
        (predict, ("data", "pred", "out")),
        (score, ("paired", "refs", "pred", "grade", "fixed", "out")),
    ):
        sub = choices.add_parser(fn.__name__)
        for k in paths:
            sub.add_argument(k, type=Path)
        sub.add_argument("--first", action="store_true")
        sub.set_defaults(fn=fn)
    args = vars(ap.parse_args())
    if not args["out"].resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    args.pop("fn")(**args)
