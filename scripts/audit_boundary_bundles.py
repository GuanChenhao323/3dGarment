"""Reconstruct named decisions and recheck unfamiliar multigraphs independently."""

import argparse
import json
from pathlib import Path

from audit_stitch_novelty import records
from boundary_bundles import compile_actions, encode
from check_slot_incidence import (
    graph,
    isomorphic,
    reference,
    signature_key,
    trace,
    training,
    verify,
)
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature

from sewable.gen.train import target_of

ARMS = ("fixed", "joint")
SUPPORT = ("all", "unseen", "new_graph")


def restore(m, rec, fixed):
    slots = {}
    seams = {}
    used = set()
    for k, options, j in zip(m["keys"], m["vocab"], rec["picks"], strict=True):
        if not 0 <= j < len(options):
            raise ValueError("Unknown option")
        if j == 0:
            continue
        if len(k) == 1:
            slots[k[0]] = tuple(options[j])
        else:
            a, b = k
            seams[a, b] = tuple(map(tuple, options[j]))
            for u, v, _ in seams[a, b]:
                for p in ((a, u), (b, v)):
                    if p in used:
                        raise ValueError("Repeated position")
                    used.add(p)
    available = {(a, j) for a, t in slots.items() for j, h in enumerate(t) if h}
    if (
        not used <= available
        or len(available - used) != rec["mismatch"]
        or (not fixed and used != available)
    ):
        raise ValueError("Unreported change")
    masks = {
        (a,): tuple(int((a, j) in used) for j in range(len(t)))
        for a, t in slots.items()
    }
    if compile_actions(masks | seams) != rec["actions"]:
        raise ValueError("Wrong stream")
    return masks, seams


def decision(masks, seams, target):
    t = {k: v for k, v in target.items() if len(k) == 1}
    u = {k: v for k, v in target.items() if len(k) == 2}

    def counts(s):
        return {k: len(v) for k, v in s.items()}

    roster = int(masks.keys() == t.keys())
    lengths = int(counts(masks) == counts(t))
    occupancy = int(masks == t)
    links = int(seams == u and masks == t)
    return {
        "roster": roster,
        "lengths": lengths,
        "occupancy": occupancy,
        "named_graph": int(roster and counts(seams) == counts(u)),
        "named_exact": links,
        "wrong_roster": 1 - roster,
        "wrong_length": roster - lengths,
        "wrong_mask": lengths - occupancy,
        "wrong_links": occupancy - links,
    }


def tables(rows):
    result = []
    for s in SUPPORT:
        g = [r for r in rows if s in r["tags"]]
        if not g:
            continue
        for a in ARMS:
            vals = [r["results"][a] for r in g]
            result.append(
                dict(
                    support=s,
                    method=a,
                    n=len(g),
                    **{k: sum(q[k] for q in vals) for k in vals[0]},
                )
            )
    return {"scores.csv": result}


def run(data, paired, refs, fit, decoded, grade, out, first):
    dm, df = inputs(decoded, "all", "decode_boundary_bundles")
    gm, gf = inputs(grade, "all", "grade_boundary_bundles")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and dm["paired"] == digest(paired / "paired.json")
        and dm["fit"] == digest(fit / "all/done.json")
        and read(fit / "protocol.json")["data"] == digest(data / "protocol.json")
        and gm["refs"] == digest(refs)
        and gm["decoded"] == digest(decoded / "protocol.json")
    ):
        raise ValueError("Mixed study")
    m = read(fit / "all/done.json")
    bank = training(data, dm["paired"])
    refs_val = cohort(paired, refs)
    items = list(records(paired / "geometry.val.jsonl"))
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "boundary_bundles",
                    "check_slot_incidence",
                    "draw_port_stream",
                    "score_coupled_images",
                    "audit_stitch_novelty",
                )
            ),
            "fit": dm["fit"],
            "refs": gm["refs"],
            "sources": [digest(d / "all/done.json") for d in (decoded, grade)],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "audit_boundary_bundles")[1]
    rows = []
    files = {}
    for i in range(113, 501):
        name = f"case_{i:03d}.json"
        old = checked(grade, gf, i)
        d = checked(decoded, df, i)
        if (
            old["input"] != df[name]
            or items[i - 1]["garment_id"] != refs_val[i - 1]["garment_id"]
        ):
            raise ValueError("Mixed ranks")
        ref = reference(refs_val[i - 1]["geometry_text"])
        target = encode(json.loads(target_of(items[i - 1])))
        same = bank.get(signature_key(ref), [])
        g = graph(ref)
        novel = not any(isomorphic(g, b) for b in same)
        if novel != ("new_graph" in old["tags"]):
            raise ValueError("Novelty drift")
        if first and not novel:
            continue
        results = {}
        for a in ARMS:
            v = d["plans"][a]
            masks, seams = restore(m, v, a == "fixed")
            z = decision(masks, seams, target)
            q = old["results"][a]
            if novel:
                levels = verify(trace(v["actions"]), ref)
                if any(q[k] != val for k, val in levels.items()):
                    raise ValueError("Independent check failed")
            if z["named_graph"] > q["incidence"] or z["named_exact"] > q["exact"]:
                raise ValueError("Broken hierarchy")
            results[a] = dict(
                **z,
                incidence=q["incidence"],
                exact=q["exact"],
                checked_novel=int(novel),
                exact_wrong_roster=q["exact"] * z["wrong_roster"],
            )
        row = {
            "source": stamp,
            "rank": i,
            "tags": old["tags"],
            "input": df[name],
            "grade": gf[name],
            "results": results,
        }
        if pilot and name in pilot and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        rows.append(row)
        files[name] = digest(out / name)
        if first and len(rows) == 2:
            break
    if len(rows) != (2 if first else 388) or sum(
        "new_graph" in r["tags"] for r in rows
    ) != (2 if first else 34):
        raise ValueError("Missing inputs")
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["data", "paired", "refs", "fit", "decoded", "grade", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
