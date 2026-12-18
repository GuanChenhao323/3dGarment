"""Re-match conditioned contours and separately follow each original transferred seam."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from audit_swap_contacts import ORIGINS, origin
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from form_contact_contours import EXEC, MODES, PLAN, PRED
from grade_external_8b import drawings
from grade_stitch_addresses import assess
from paired_program_peers import archive
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from select_by_draft import predictions
from solve_local_seam_graph import residual
from summarize_contact_swap import LOCK, score

from sewable.eval.sewability import intent_transfer

FORM = "155fac545eb75537f572c2c15f8eaf58333084873ce925aa4642201a3090631e"


def follow(p, q, z, ops, new):
    out = {k: Counter() for k in ORIGINS}
    for op in ops:
        where = origin(op, new)
        a, b, c = (int(s is None or residual(s, op) > 3) for s in (p, q, z))
        out[where].update(
            n=1, initial=a, formed=b, final=c, fixed=a * (1 - c), broken=(1 - a) * c
        )
    return out


def verify_content(original, text, new):
    a, b = map(json.loads, (original, text))
    before = a.pop("panels")
    after = b.pop("panels")
    if a != b:
        raise ValueError("Program changed")
    for left, right in zip(before, after, strict=True):
        if left["name"] in new:
            for panel in (left, right):
                panel.pop("verts")
                panel["edges"] = [e[0] for e in panel["edges"]]
        if left != right:
            raise ValueError("Changed retained geometry or edge types")


def one(task):
    i, paths, sig, ref = task
    name = f"case_{i:03d}.json"
    p, e, base, b = [
        checked(path, {name: h}, i) for path, h in zip(paths, sig, strict=True)
    ]
    if (
        b["input"] != sig[:2]
        or base["input"][:2] != sig[:2]
        or e["input"] != sig[0]
        or set(b["owners"]) != set(MODES)
    ):
        raise ValueError("Wrong case")
    owners = b["owners"]
    out = {
        "input": sig,
        "owners": owners,
        "scores": {},
        "proofs": {},
        "audit": {},
        "motion": {},
    }
    rec = p["hosts"]["program"]
    k = rec["choices"]["free"]
    if set(owners.values()) - {"free"} != set(b["results"]):
        raise ValueError("Missing variants")
    if k == "host":
        if b["results"] or base["owners"]["free"] != "host":
            raise ValueError("Changed host")
        return out
    entry = rec["edits"][k]
    text = entry["text"]
    old = e["draws"][e["owners"]["free"]]
    new = set(entry["new"])
    raw, mixed, _ = parse_output(text, "program")
    truth = reference(ref)
    mapping, _ = intent_transfer(raw, *truth)
    frozen = matched_ops(mapping)
    if len(frozen) != score(base, "free")["matched"]:
        raise ValueError("Changed original matching")
    for m, alt in {
        "free": {"text": text, "draw": old, "motion": 0},
        **b["results"],
    }.items():
        candidate = alt["text"]
        draw = alt["draw"]
        verify_content(text, candidate, new)
        if m != "free":
            out["scores"][m], out["proofs"][m] = assess(
                candidate, "program", draw, truth
            )
        d = drawings(candidate, "program", draw)
        q, z = d["raw"][1], d["emitted"][1]
        out["motion"][m] = alt["motion"]
        out["audit"][m] = {
            key: follow(raw, q, z, ops, new)
            for key, ops in (("mixed", mixed), ("transferred", frozen))
        }
        v = score(base, "free") if m == "free" else out["scores"][m]["emitted"]
        if (
            z is not None
            and sum(s["final"] for s in out["audit"][m]["mixed"].values())
            != v["own_bad"]
        ):
            raise ValueError("Inconsistent residual count")
    return out


def run(data, val, refs, root, first):
    info, _ = predictions(val)
    truth = cohort(data, refs)
    sources = [
        ("contact_swap", "plan_contact_swap", PRED),
        ("contact_execute", "execute_contact_swap", EXEC),
        ("contact_grade", "grade_contact_swap", LOCK),
        ("contact_contours", "form_contact_contours", FORM),
    ]
    paths = [root / k for k, _, _ in sources]
    files = []
    helpers = {}
    for path, (_, code, h) in zip(paths, sources, strict=True):
        meta, f = inputs(path, "all", code)
        if (
            digest(path / "all/done.json") != h
            or (h == LOCK and meta["refs"] != digest(refs))
            or (h == FORM and meta["plan"] != digest(PLAN))
        ):
            raise ValueError("Different experiment")
        helpers.update(meta["helpers"])
        files.append(f)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "refs": digest(refs),
        "sources": [h for _, _, h in sources],
        "helpers": {
            **helpers,
            **signature(
                tuple(c for _, c, _ in sources)
                + (
                    "grade_stitch_addresses",
                    "grade_external_8b",
                    "summarize_contact_swap",
                    "audit_swap_contacts",
                    "score_rule_recovery",
                    "rematch_coupled_images",
                )
            ),
        },
    }
    tasks = []
    for i, case in enumerate(info["cases"][: 8 if first else 500], 1):
        ref = truth[i - 1]
        if any(case[k] != ref[k] for k in ("images", "design_id", "garment_id")):
            raise ValueError("Design drift")
        name = f"case_{i:03d}.json"
        tasks.append((i, paths, [f[name] for f in files], ref))
    with ProcessPoolExecutor(max_workers=2) as pool:
        stream = pool.map(one, tasks)

        def evaluate(i, name):
            r = next(stream)
            if r["input"] != [f[name] for f in files]:
                raise ValueError("Task order")
            return r

        rows = archive(root / "contact_contours_grade", stamp, first, evaluate)
    print("verified cohort size", len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "val", "refs", "root"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
