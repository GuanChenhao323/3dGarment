"""Check all selected contacts against independent structure and manufacturing evidence."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from audit_sewn_order import levels
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_contact_swap import PRED
from gather_panel_radius import stage
from gather_patch_ports import RADIUS
from grade_program_peers import LOOK
from grade_stitch_addresses import assess
from grade_visual_gather_votes import PRIOR
from paired_program_peers import archive
from plan_contact_swap import HOSTS, PLAN, POLICIES, outside
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from select_by_draft import draft, predictions
from stitch_topology import structure

EXEC = "9aaab247ae324b9f29773834b9f111ec2ad4227762d98d8cce03f44d7c3a781d"
RULES = ("emitted", "procedure", "length", "equal")
STRUCT = ("valid", "compatible", "both", "incidence", "oriented", "exact")
REG = ("host", *POLICIES)


def consistency(host, r, arm):
    old = set(r["old"])
    new = set(r["new"])
    g = json.loads(r["text"])
    before = {p["name"]: p for p in host["panels"]}
    after = {p["name"]: p for p in g["panels"]}
    keep = outside(host["stitches"], old)
    if (
        max(len(old), len(new)) > 2
        or old - before.keys()
        or new & (before.keys() - old)
        or (before.keys() - old) | new != after.keys()
        or any(before[k] != after[k] for k in before.keys() - old)
        or not keep
        or keep != r["kept"]
        or 2 * len(keep) < max(len(g["stitches"]), len(host["stitches"]))
        or [host["stitches"][x] for x in keep] != g["stitches"][: len(keep)]
        or outside(g["stitches"], new) != list(range(len(keep)))
    ):
        raise ValueError("Unlicensed edit")
    if (
        arm == "program"
        and [host["relations"][x] for x in keep] != g["relations"][: len(keep)]
    ):
        raise ValueError("Retained instructions changed")

    def exposed(d, names):
        return {
            tuple(e) for a, b, f in d["stitches"] for e in (a, b) if e[0] not in names
        }

    if len(exposed(host, old) ^ exposed(g, new)) != r["changes"]:
        raise ValueError("Changed contacts")


def graphs(p, arm, text, target, base):
    result = {}
    for k, r in {"host": None, **p["edits"]}.items():
        if r:
            consistency(json.loads(text), r, arm)
        g = draft(text if not r else r["text"], arm)
        x = levels(g, target)
        result[k] = {
            **{j: x[j] for j in STRUCT if j != "compatible"},
            "compatible": int(stage(g, target) == 5),
            "changed": int(bool(r)),
            "contact": int(bool(r and r["changes"])),
            "ports": r["changes"] if r else 0,
            "removed": len(r["old"]) if r else 0,
            "added": len(r["new"]) if r else 0,
        }
    if any(result["host"][j] != base[j] for j in STRUCT if j != "compatible") or result[
        "host"
    ]["compatible"] != int(base["stage"] == 5):
        raise ValueError("Original structure drift")
    mapping = {"host": "host", **p["choices"]}
    rows = {k: result[v] for k, v in mapping.items()}
    if rows["fixed"]["contact"] or (
        rows["free"] != rows["fixed"] and not rows["free"]["contact"]
    ):
        raise ValueError("Non-nested choices")
    return rows


def one(task):
    i, sig, paths, ref, texts = task
    name = f"case_{i:03d}.json"
    p, ex, old, prior, grade = [
        checked(path, {name: h}, i) for path, h in zip(paths, sig, strict=True)
    ]
    if (
        ex["input"] != sig[0]
        or old["input"][1] != p["input"][0]
        or old["input"][2] != sig[3]
        or prior["input"][2] != sig[4]
        or grade["input"] != p["input"][2]
        or prior["nonmodal"] != old["other"]
    ):
        raise ValueError("Changed rank")
    target = structure(json.loads(ref["geometry_text"]))
    donor = old["scores"]["menu"]
    endpoint = {k: donor[k] for k in STRUCT if k != "compatible"}
    endpoint["compatible"] = int(donor["stage"] == 5)
    structural = {
        a: graphs(p["hosts"][a], a, texts[a], target, old["scores"][a]) for a in HOSTS
    }
    rec = p["hosts"]["program"]
    base = {k: grade["results"]["program_" + k] for k in RULES}
    scores = {"host": base}
    proofs = {}
    if ex["draws"]:
        truth = reference(ref)
        for owner, draw in ex["draws"].items():
            entry = rec["edits"][rec["choices"][owner]]
            scores[owner], proofs[owner] = assess(entry["text"], "program", draw, truth)
    for key, owner in ex["owners"].items():
        if owner == "host":
            if rec["choices"][key] != "host":
                raise ValueError("Missing execution")
        elif (
            rec["edits"][rec["choices"][key]]["text"]
            != rec["edits"][rec["choices"][owner]]["text"]
        ):
            raise ValueError("Not identical")
        if any(
            v["complete"] > structural["program"][key]["compatible"]
            for v in scores[owner].values()
        ):
            raise ValueError("Inconsistent match")
    return {
        "input": sig,
        "group": prior["group"],
        "nonmodal": prior["nonmodal"],
        "novel": prior["novel"],
        "unseen": prior["unseen"],
        "missing": int(old["miss"] and old["scores"]["either"]["stage"] < 5),
        "shared": int(old["miss"] and old["scores"]["all"]["stage"] < 5),
        "donor": endpoint,
        "graphs": structural,
        "scores": scores,
        "proofs": proofs,
        "owners": {"host": "host", **ex["owners"]},
    }


def run(data, val, lookup, refs, root, first):
    info, texts = predictions(val)
    sources = [
        (root / "contact_swap", "plan_contact_swap", PRED),
        (root / "contact_execute", "execute_contact_swap", EXEC),
        (root / "gather_radius", "gather_panel_radius", RADIUS),
        (root / "chord_assessment", "grade_chord_reach", PRIOR),
        (lookup, "grade_stitch_addresses", LOOK),
    ]
    files = []
    for path, code, h in sources:
        if digest(path / "all/done.json") != h:
            raise ValueError("Changed archive")
        meta, f = inputs(path, "all", code)
        if ("refs" in meta and meta["refs"] != digest(refs)) or (
            h in (PRED, EXEC) and meta["plan"] != digest(PLAN)
        ):
            raise ValueError("Different assessment")
        files.append(f)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "refs": digest(refs),
        "plan": digest(PLAN),
        "sources": [h for _, _, h in sources],
        "helpers": {
            **meta["helpers"],
            **signature(
                tuple(c for _, c, _ in sources)
                + (
                    "audit_sewn_order",
                    "paired_program_peers",
                    "compare_vertex_transfer",
                    "draw_port_stream",
                    "score_coupled_images",
                    "score_stitch_program",
                    "select_by_draft",
                    "stitch_topology",
                    "score_rule_recovery",
                    "rematch_coupled_images",
                    "solve_local_seam_graph",
                )
            ),
        },
    }
    truth = cohort(data, refs)
    tasks = []
    for i, case in enumerate(info["cases"][: 8 if first else 500], 1):
        ref = truth[i - 1]
        if any(ref[k] != case[k] for k in ("garment_id", "design_id", "images")):
            raise ValueError("Design drift")
        name = f"case_{i:03d}.json"
        tasks.append(
            (
                i,
                [f[name] for f in files],
                [path for path, _, _ in sources],
                ref,
                {a: texts[a][i - 1] for a in HOSTS},
            )
        )
    with ProcessPoolExecutor(max_workers=2) as pool:
        stream = pool.map(one, tasks)

        def evaluate(i, name):
            r = next(stream)
            if r["input"] != [f[name] for f in files]:
                raise ValueError("Task order")
            return r

        rows = archive(root / "contact_grade", stamp, first, evaluate)
    print("Assessed", len(rows), "designs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "val", "lookup", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
