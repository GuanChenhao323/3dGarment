"""Verify all pairs of regional count equalities on training-novel panel multigraphs."""

import argparse
import json
from itertools import combinations
from pathlib import Path

from audit_design_cues import target_counts
from boundary_bundles import encode
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_caption_blocks import sparse
from plan_conditional_links import private
from plan_known_counts import Constrained, score, sources
from predict_stitch_program import digest, read, record_json
from probe_design_cues import WIDTH, counts
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.stitch_program import compact

KNOWN = "be27da60b6e2c17a19aad35d15dc6e7741dd67145d4d45eeca1f924ea4bf4f1a"
AUDIT = "34407ab29b6ba18f8d701436a7df78a11e39e8d385367afb3a09e8ff411ddcc2"
SPEC = Path("docs/paired-counts.md")
PAIRS = tuple(combinations(range(WIDTH), 2))


def reuse(a, b, truth, measures):
    if all(measures["joint"][i] == truth[i] for i in (a, b)):
        return "joint"
    for j, i in ((a, b), (b, a)):
        if str(j) in measures and measures[str(j)][i] == truth[i]:
            return str(j)
    return None


def named(d):
    return {k: (1 if len(k) == 1 else len(v)) for k, v in d.items() if v}


def ambiguity(model, truth, plan):
    p = sparse(model.table, plan)
    a, b = named(p), named(truth)

    def support(k, v):
        return v in model.table.get(k, ())

    return {
        "target_menu": int(all(support(k, v) for k, v in truth.items())),
        "named": int(a == b),
        "panels": int({k for k in a if len(k) == 1} == {k for k in b if len(k) == 1}),
        "incidence_changes": sum(
            a.get(k, 0) != b.get(k, 0) for k in a.keys() | b.keys() if len(k) == 2
        ),
    }


def execute(model, src, old, ref, baseline, saved=None):
    obj = json.loads(ref["geometry_text"])
    t = structure(obj)
    d = encode({"panels": obj["panels"], "stitches": t[1]})
    y = target_counts(t)
    if old["outcomes"] != baseline["outcomes"] or baseline["failures"]:
        raise ValueError("Wrong previous optima")
    base = src["plans"]["joint"]
    z = model.costs(src["joint"])
    joint = model.unpack(model.offsets[:-1] + base["picks"], *z)
    if joint["actions"] != base["actions"]:
        raise ValueError("Old optimum changed")
    variants = {"joint": joint, **old["assignments"]}
    values = {k: counts(sparse(model.table, v)) for k, v in variants.items()}
    complete = variants.get("all", joint)
    if values.get("all", values["joint"]) != y:
        raise ValueError("Incomplete upper bound")
    proof = ambiguity(model, d, complete)
    if proof["named"] and not baseline["outcomes"]["all"]["incidence"]:
        raise ValueError("Isomorphism mismatch")
    results = []
    new = {}
    for n, (a, b) in enumerate(PAIRS):
        k = reuse(a, b, y, values)
        if k is None:
            v = model.fixed(z, (a, b), y) if saved is None else saved[str(n)]
            new[str(n)] = v
            if "failure" in v:
                if v["failure"] not in ("limit", "compile"):
                    raise ValueError("All-count feasibility contradicted")
            elif v != model.unpack(model.offsets[:-1] + v["picks"], *z):
                raise ValueError("Changed optimum")
            scores = score(v, t, base["actions"])
            val = counts(sparse(model.table, v)) if "actions" in v else None
        else:
            v = variants[k]
            scores = baseline["outcomes"][k]
            val = values[k]
        if val is not None:
            lower = max(variants.get(str(i), joint)["fine"] for i in (a, b))
            if not (
                val[a] == y[a]
                and val[b] == y[b]
                and lower - 1.0e-5 <= v["fine"] <= complete["fine"] + 1.0e-5
            ):
                raise ValueError("Invalid paired optimum")
        results.append(
            [
                k,
                scores["valid"],
                scores["incidence"],
                scores["oriented"],
                scores["exact"],
            ]
        )
    return {
        "answers": y,
        "original": values["joint"],
        "ambiguity": proof,
        "results": results,
        "new": new,
        "single": baseline["wins"],
        "singles": [baseline["outcomes"][str(i)]["exact"] for i in range(WIDTH)],
        "base": baseline["outcomes"]["joint"],
        "together": baseline["outcomes"]["all"],
        "miss": bool(old["available"] and not old["any_graph"]),
    }


def run(root, paired, refs, first, verify):
    private(root)
    p, _, _, _, f, _, _, vocab = sources(root)
    q = root / "known_counts"
    v = root / "known_counts_grade"
    m, g = inputs(q, "all", "plan_known_counts")
    old, h = inputs(v, "all", "audit_known_counts")
    if not (
        old["plans"] == digest(q / "all/done.json") == KNOWN
        and digest(v / "all/done.json") == AUDIT
        and digest(refs) == m["refs"]
        and digest(paired / "paired.json")
        == inputs(p, "all", "plan_silent_caption")[0]["paired"]
    ):
        raise ValueError("Mismatched evidence")
    out = root / "paired_counts"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plans": KNOWN,
        "grade": AUDIT,
        "helpers": {
            **old["helpers"],
            **signature(
                ("audit_known_counts", "plan_known_counts", "direct_gather_mode")
            ),
        },
        "spec": digest(SPEC),
    }
    if verify:
        existing, files = inputs(out, "all", Path(__file__).stem)
        if existing != meta:
            raise ValueError("Changed study")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
        files = {}
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    model = Constrained(vocab)
    truth = cohort(paired, refs)
    count = 0
    num = 0
    for i in range(1, 501):
        grade = checked(v, h, i)
        if grade["tag"] != "novel":
            continue
        count += 1
        name = f"case_{i:03d}.json"
        row = checked(q, g, i)
        if (
            row["input"][0] != f[name]
            or grade["input"] != g[name]
            or row["tag"] != "novel"
        ):
            raise ValueError("Rank drift")
        path = out / name
        prev = (
            checked(out, files, i)
            if verify
            else read(path)
            if count > 3 and path.exists()
            else None
        )
        d = execute(
            model,
            checked(p, f, i),
            row,
            truth[i - 1],
            grade,
            None if prev is None else prev["new"],
        )
        case = json.loads(
            compact(
                dict(
                    rank=i,
                    input=[f[name], g[name], h[name]],
                    source=digest(out / "protocol.json"),
                    **d,
                )
            )
        )
        if prev is not None and prev != case:
            raise ValueError("Changed case")
        if count <= 3 and pilot and checked(out, pilot, i) != case:
            raise ValueError("Pilot mismatch")
        if not verify:
            record_json(path, case)
            files[name] = digest(path)
        num += len(d["new"])
        if first and count == 3:
            break
    if count != (3 if first else 42):
        raise ValueError("Incomplete split")
    part = "first" if first else "all"
    if not verify:
        finish(out, part, files)
    print(count, num, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
