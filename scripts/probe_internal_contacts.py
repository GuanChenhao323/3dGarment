"""Diagnose internal lengths versus prediction errors on complete replacement matches."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_swap_contacts import origin
from bound_contact_contours import DOC, REGIONS
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from form_contact_contours import BUDGET, canonical, fit_ring, target, transport
from grade_contact_contours import EXEC, FORM, LOCK, PRED
from paired_program_peers import archive
from predict_stitch_program import digest
from score_coupled_images import cohort, displacement
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from seam_reach import impossible
from solve_local_seam_graph import residual, solve_local
from trace_paired_policy_disagreement import operations

from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

REACH = "a1c6e1622b93202d5b331b08065898ff871c5158b288e18ddd85c766312aa000"
SPEC = Path("docs/contact-internal.md")
CONDITIONS = ("none", "crossing", "inside", "both")
LABELS = ("equal", "length", "emitted", "reference")
POST = ("emitted", "reference")


def closest(op, a, b):
    if op[0] == "ease":
        if b <= a <= b * (1 + op[3]):
            return a, b
        r = 1 if a < b else 1 + op[3]
    elif op[0] == "gather":
        r = op[3]
    elif op[0] == "seam_equal":
        r = 1.0
    else:
        raise ValueError("Unknown type")
    x = (r * a + b) / (1 + r * r)
    return r * x, x


def form(text, p, new, ops, condition):
    ratios = {}
    for op in ops:
        kind = origin(op, new)
        if kind == "retained" or condition not in ("both", kind):
            continue
        a, b = (p.edge(tuple(x)).length() for x in op[1:3])
        if kind == "inside":
            goals = closest(op, a, b)
        else:
            goals = target(op, True, a, b), target(op, False, b, a)
        for (k, i), current, want in zip(op[1:3], (a, b), goals, strict=True):
            if k in new:
                ratios.setdefault(k, {})[i] = want / current if current > 1e-9 else 1.0
    obj = json.loads(text)
    for panel in obj["panels"]:
        n = panel["name"]
        if n in ratios:
            v = p.panels[n].vertices
            ends = p.panels[n].endpoints
            w, _ = fit_ring(v, ends, ratios[n])
            if not np.array_equal(v, w):
                panel["verts"] = w.tolist()
                panel["edges"] = [
                    transport(e, v[j] - v[i], w[j] - w[i])
                    for e, (i, j) in zip(panel["edges"], ends, strict=True)
                ]
    return compact(obj)


def trial(raw, text, ops):
    q = parse_output(text, "program")[0]
    if displacement(raw, q) > BUDGET + 1e-7:
        raise ValueError("Construction cap")
    gt = ops["reference"]
    excluded = impossible(q, gt)
    out = {"text": text, "excluded": sorted(excluded), "final": {}}
    for m in POST:
        z = solve_local(q, ops[m])
        bad = {i for i, op in enumerate(gt) if residual(z, op) > 3}
        if not excluded <= bad or displacement(q, z) > 10.00001:
            raise ValueError("Projection inconsistency")
        out["final"][m] = {
            "bad": sorted(bad),
            "vertices": {k: v.vertices.tolist() for k, v in z.panels.items()},
        }
    return out


def run(root, data, refs, first):
    sources = [
        ("contact_swap", "plan_contact_swap", PRED),
        ("contact_execute", "execute_contact_swap", EXEC),
        ("contact_grade", "grade_contact_swap", LOCK),
        ("contact_contours", "form_contact_contours", FORM),
        ("contour_reach", "bound_contact_contours", REACH),
    ]
    files = []
    helpers = {}
    for name, code, h in sources:
        path = root / name
        meta, f = inputs(path, "all", code)
        if (
            digest(path / "all/done.json") != h
            or (h == LOCK and meta["refs"] != digest(refs))
            or (h == REACH and meta["plan"] != digest(DOC))
        ):
            raise ValueError("Source changed")
        files.append(f)
        helpers.update(meta["helpers"])
    truth = cohort(data, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **helpers,
            **signature(
                tuple(c for _, c, _ in sources)
                + (
                    "trace_paired_policy_disagreement",
                    "seam_reach",
                    "solve_local_seam_graph",
                )
            ),
        },
        "plan": digest(SPEC),
        "refs": digest(refs),
        "sources": [h for _, _, h in sources],
    }

    def evaluate(i, name):
        sig = [f[name] for f in files]
        out = {"input": sig}
        r = checked(root / "contour_reach", files[-1], i)
        if r["input"] != [sig[j] for j in (0, 2, 3)]:
            raise ValueError("Changed input")
        if "blocked" not in r:
            return out
        a, e, base, b = [
            checked(root / k, f, i)
            for (k, _, _), f in zip(sources[:4], files[:4], strict=True)
        ]
        if (
            base["input"][:2] != sig[:2]
            or b["input"] != sig[:2]
            or e["input"] != sig[0]
        ):
            raise ValueError("Wrong sample")
        rec = a["hosts"]["program"]
        entry = rec["edits"][rec["choices"]["free"]]
        text = entry["text"]
        new = set(entry["new"])
        item = e["draws"][e["owners"]["free"]]
        p, emitted, _ = parse_output(text, "program")
        mapping, _ = intent_transfer(p, *reference(truth[i - 1]))
        ops = {k: operations(item, k) for k in LABELS[:-1]}
        ops["reference"] = matched_ops(mapping)
        if len(ops["reference"]) != len(emitted) or canonical(
            ops["emitted"]
        ) != canonical(emitted):
            raise ValueError("Stale matching")
        cache = {}
        owners = {}
        trials = {}
        for k in LABELS:
            owners[k] = {}
            for mode in CONDITIONS:
                raw = form(text, p, new, ops[k], mode)
                if mode == "crossing" and k == "emitted":
                    owner = b["owners"]["emitted"]
                    old = text if owner == "free" else b["results"][owner]["text"]
                    if json.loads(old) != json.loads(raw):
                        raise ValueError("Construction replay")
                if raw not in cache:
                    cache[raw] = str(len(cache))
                    trials[cache[raw]] = trial(p, raw, ops)
                owners[k][mode] = cache[raw]
        for m, key in (("none", REGIONS[0]), ("crossing", REGIONS[-1])):
            if (
                sorted(j for v in r["blocked"][key].values() for j in v)
                != trials[owners["emitted"][m]]["excluded"]
            ):
                raise ValueError("Different bound")
        out.update(
            owners=owners,
            trials=trials,
            where=[origin(op, new) for op in ops["reference"]],
            lost=r["lost"],
            gain=r["gain"],
        )
        return out

    rows = archive(root / "contour_internal", stamp, first, evaluate)
    print("Unique", sum(len(r.get("trials", {})) for r in rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "refs"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
