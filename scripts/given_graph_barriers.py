"""Compare the exact same declared addresses on source and graph-conditioned drawings."""

import argparse
import json
from pathlib import Path

from anonymous_pattern import supervision
from audit_stitch_novelty import records
from free_boundary_lengths import restore
from given_graph_radius import ground
from minimum_seam_radius import isolated
from predict_stitch_program import digest, read, record_json
from probe_free_boundary import radius
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

ARMS = ("reference", "joint", "plain")
KINDS = ("seam_equal", "ease", "gather")


def counts(kinds, source, bad, mobile, blocked, ok, ref_ok, ref_clean):
    if not mobile <= blocked <= bad or (ok and blocked):
        raise ValueError("Broken feasibility bound")
    result = {
        "seams": len(kinds),
        "raw_ok": int(not bad),
        "over": len(bad),
        "fixed": len(source - bad),
        "harmed": len(bad - source),
        "mobile": len(mobile),
        "blocked": len(blocked),
        "new_blocked": len(blocked - source),
        "isolated": int(not blocked),
        "free": ok,
        "coupled": int(not blocked and not ok),
        "ref_clean": ref_clean,
        "clean_free": ref_clean * ok,
        "ref_free": ref_ok,
        "free_lost": int(ref_ok and not ok),
        "free_gained": int(ok and not ref_ok),
    }
    for k in KINDS:
        indices = {i for i, t in enumerate(kinds) if t == k}
        result[k] = len(indices)
        result[k + "_blocked"] = len(blocked & indices)
        result[k + "_new"] = len((blocked - source) & indices)
    if sum(result[k] for k in KINDS) != len(kinds):
        raise ValueError("Missing operation class")
    return result


def inspect(item, source, actions):
    g, ops = ground(source, actions)
    ref = parse_output(compact(g), "geometry")[0]
    bad = {j for j, t in enumerate(ops) if residual(ref, t) > 3}
    witness = radius(ref, ops, True)
    feasible = int(witness is not None and witness["radius"] <= 10.00001)
    row = {
        "rank": item["rank"],
        "unseen": item["unseen"],
        "details": {"witness": witness},
    }
    for arm in ARMS:
        if arm == "reference":
            p = ref
            ok = feasible
        else:
            obj = item["drawings"][arm]
            if g["stitches"] != obj["stitches"] or not item[arm]["valid"]:
                raise ValueError("Different graph")
            p = parse_output(compact(obj), "geometry")[0]
            ok = item[arm]["free"]
            if ok:
                q = restore(p, item["paths"][arm]["free"])
                if any(residual(q, t) > 3.00001 for t in ops):
                    raise ValueError("Invalid replay")
        over = {j for j, t in enumerate(ops) if residual(p, t) > 3}
        if arm != "reference" and sorted(over) != item["paths"][arm]["bad"]:
            raise ValueError("Changed reference")
        mobile, blocked = isolated(p, ops)
        row[arm] = counts(
            [t[0] for t in ops],
            bad,
            over,
            set(mobile),
            set(blocked),
            ok,
            feasible,
            int(not bad),
        )
        row["details"][arm] = {
            "bad": sorted(over),
            "mobile": mobile,
            "blocked": blocked,
        }
    return row


def run(paired, drawings, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    n = 8 if first else 500
    meta = read(drawings / "protocol.json")
    seal = read(drawings / part / "done.json")
    cfg = read(paired / "paired.json")
    if (
        seal["source"] != digest(drawings / "protocol.json")
        or len(seal["files"]) != n
        or meta["helpers"] != signature(meta["helpers"])
        or meta["paired"] != digest(paired / "paired.json")
        or meta["code"] != digest(Path(__file__).with_name("given_graph_radius.py"))
        or any(
            digest(paired / f"{arm}.val.jsonl") != cfg["val"][arm]["sha256"]
            for arm in ("program", "geometry")
        )
    ):
        raise ValueError("Changed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": seal["source"],
            "helpers": signature(
                (
                    "minimum_seam_radius",
                    "given_graph_radius",
                    "probe_free_boundary",
                    "free_boundary_lengths",
                    "anonymous_pattern",
                )
            ),
        },
    )
    rows = []
    files = {}
    programs = list(records(paired / "program.val.jsonl"))
    shapes = list(records(paired / "geometry.val.jsonl"))
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        fn = out / name
        if (
            digest(drawings / name) != seal["files"][name]
            or programs[i - 1]["design_id"] != shapes[i - 1]["design_id"]
        ):
            raise ValueError("Changed source drawing")
        if not fn.exists():
            g = json.loads(target_of(shapes[i - 1]))
            actions = supervision({**g, "relations": [0] * len(g["stitches"])})[1]
            row = inspect(
                read(drawings / name), json.loads(target_of(programs[i - 1])), actions
            )
            row["source"] = seal["files"][name]
            record_json(fn, json.loads(compact(row)))
        row = read(fn)
        if row["rank"] != i or row["source"] != seal["files"][name]:
            raise ValueError("Changed rank")
        row.pop("details")
        rows.append(row)
        files[name] = digest(fn)
        if i % 20 == 0:
            print("case", i, flush=True)
    table = []
    for tag, g in groups(rows):
        for arm in ARMS:
            v = {k: sum(r[arm][k] for r in g) for k in g[0][arm]}
            table.append(dict(support=tag, n=len(g), arm=arm, **v))
    dest = out / part
    dest.mkdir(exist_ok=True)
    write(dest / "summary.csv", table)
    record_json(
        dest / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", n, len(table), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "drawings", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
