"""Compare paired, frozen edit responses on two raw generator cohorts."""

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import matched_ops, reference
from screen_panel_edits import failures, keys
from solve_local_seam_graph import residual

from experiments.structure import evaluate_walk as base
from experiments.structure import grade_envelope_projection as prior
from experiments.structure import grade_resize_guard as guard
from experiments.structure import predict_resize_transfer as src
from sewable.eval.sewability import intent_transfer

orig = src.orig
prev = src.pre.prev
SPEC = src.SPEC
STUDY = "grade_resize_transfer"
ARCHIVES = {
    src.STUDY: "1c448b4017193f19d828e1abfe9b0a1a3f6bf18c1c8c75c8796d3ae65923e60f",
    src.pre.STUDY: "6b9907a0c9581fd73d9ed34ec58175bd9a3bf032866e3d01b4f4e521f5d1d2b7",
    prior.STUDY: "6ec75b5cc5e162679f1e58700daabe0591772cdcc4322b576446696712303318",
    guard.STUDY: "e24c33ed82e233aa92353fbcaf0a4ae865c81739c674957cc6701735f8dd1c7b",
}
MAIN = "robust_equal_band"
ALSO = "robust_envelope_band"
RULES = ("fallback", "robust")
NAMES = (
    *src.MODES,
    *(m + "_" + a + "_" + b for m in RULES for a, b in src.PAIRS),
    "declared",
)


def mix(scores, choices, diagnostic):
    out = {k: scores[k] for k in src.MODES}
    for a, b in src.PAIRS:
        name = a + "_" + b
        for m in RULES:
            out[m + "_" + name] = scores[(a, b)[choices[name][m]]]
    if any(x["cert"] > x["ok"] for x in out.values()):
        raise ValueError("False certificate")
    out["declared"] = {k: diagnostic[k] for k in ("ok", "motion", "cut")}
    return out


def program(raw, old, control):
    out = []
    for r, y, d in zip(raw, old, control, strict=True):
        scores = r["scores"]
        pick = (
            src.pre.select(scores["envelope"], scores["band"])
            if scores
            else dict.fromkeys(RULES, 0)
        )
        choices = {"equal_" + k: y["choices"][k] for k in src.MODES[1:]}
        choices["envelope_band"] = pick
        out.append(mix(y["solutions"], choices, d["declared"]))
    return out


def geometry(p, lookup, target, data):
    gt, truth = reference(target)
    mapping, info = intent_transfer(p, gt, truth)
    ops = matched_ops(mapping)
    graph = sorted(prev.pair(s.a, s.b) for s in p.stitches)
    if (
        not (len(set(graph)) == len(graph) == len(gt.stitches) > 0)
        or info["n_declared"]
        or keys(ops) != graph
        or failures(p)
        or any(residual(p, x) > 3 for x in ops)
    ):
        raise ValueError("Invalid parent")
    declared = [(op, 3.0) for op in ops]
    diag = orig.predict(p, {"declared": declared})
    rules = src.rules(p, lookup)
    bands = src.solver.envelope(p)
    result = []
    for (meta, q), r, d in zip(orig.attempts(p), data, diag, strict=True):
        if (
            any(r[k] != v or d[k] != v for k, v in meta.items())
            or bool(r["scores"]) != (q is not None)
            or src.choices(r["scores"]) != r["choices"]
        ):
            raise ValueError("Changed response")
        if q is None:
            diagnostic = {"ok": 0, "motion": 0, "cut": 0}
            scores = {k: {**diagnostic, "cert": 0, "zero": 1} for k in src.MODES}
        else:
            pin = meta["panel"]
            diagnostic = guard.metrics(
                q, pin, d["solutions"]["declared"], declared, ops
            )
            scores = {}
            for k, x in r["scores"].items():
                out, motion, _ = prev.unpinned(q, pin, x)
                cut = int(bool(failures(out, {pin, *x["vertices"].keys()})))
                errors = src.solver.violations(out, bands)
                risk = sum(errors)
                bad = (
                    sum(t > 0 for t in errors)
                    if k == "envelope"
                    else int(np.count_nonzero(orig.engine.excess(out, rules[k])))
                )
                if (bad, cut, motion, risk) != (
                    x["bad"],
                    x["cut"],
                    x["motion"],
                    Fraction(x["risk"]),
                ):
                    raise ValueError("Changed measurements")
                ok = int(not cut and all(residual(out, op) <= 3 for op in ops))
                cert = int(not risk and not cut)
                if x["cert"] != cert:
                    raise ValueError("Certificate drift")
                scores[k] = {
                    "ok": ok,
                    "motion": motion,
                    "cut": cut,
                    "cert": cert,
                    "zero": 0,
                }
        result.append(mix(scores, r["choices"], diagnostic))
    return result, diag


def summary(rows, arm, name):
    seq = [r for r in rows if r[arm]]
    data = [e for r in seq for e in r[arm]]
    means = [np.mean([e[name]["ok"] for e in r[arm]]) if r[arm] else 0 for r in rows]
    common = [
        v for v, r in zip(means, rows, strict=True) if r["geometry"] and r["program"]
    ]
    a, b = name.split("_")[1:] if "_" in name else (name, name)
    hits = sum(e[name]["ok"] for e in data)
    union = sum(max(e[a]["ok"], e[b]["ok"]) for e in data)
    return {
        "generator": arm,
        "strategy": name,
        "inputs": len(rows),
        "parents": len(seq),
        "common": len(common),
        "attempts": len(data),
        "ok": hits,
        "zero": sum(e["equal"]["zero"] for e in data),
        "cut": sum(e[name]["cut"] for e in data),
        "cert": sum(e[name]["cert"] for e in data) if name != "declared" else "na",
        "missed": union - hits,
        "ok_ppm": round(sum(means) * 1e6 / len(seq)),
        "all_ppm": round(np.mean(means) * 1e6),
        "common_ppm": round(np.mean(common) * 1e6),
        "motion_um": round(
            np.mean([np.mean([e[name]["motion"] for e in r[arm]]) for r in seq])
        ),
    }


def compare(rows, arm, k, c):
    seq = [r for r in rows if r[arm]]
    stats = [prev.compare(r[arm], k, c) for r in seq]
    same = sum(e[k]["motion"] == e[c]["motion"] for r in seq for e in r[arm])
    for t in ("rank", "graph"):
        labels = [r["groups"][arm] if t == "graph" else r["rank"] for r in seq]
        fields = {}
        for key, unit in (("ok", 1e6), ("shared", 1), ("motion", 1)):
            bounds = prev.bootstrap(
                [x[key] * unit if x[key] is not None else None for x in stats], labels
            )
            fields.update(
                {key + a: v for a, v in zip(("", "_lo", "_hi"), bounds, strict=True)}
            )
        yield {
            "generator": arm,
            "strategy": k,
            "control": c,
            "grouping": t,
            "groups": len(set(labels)),
            **{f: sum(v[f] for v in stats) for f in ("gain", "loss", "common")},
            "same_motion": same,
            **fields,
        }


def tables(rows):
    totals = []
    pairs = []
    for arm in ("geometry", "program"):
        totals.extend(summary(rows, arm, k) for k in NAMES)
        for c in (
            *src.MODES,
            "declared",
            "robust_equal_lookup",
            "robust_equal_envelope",
            "fallback_equal_band",
        ):
            pairs.extend(compare(rows, arm, MAIN, c))
        pairs.extend(compare(rows, arm, ALSO, MAIN))
    return {"resize_transfer.csv": totals, "resize_transfer_pairs.csv": pairs}


def run(root, validation, draw, refs, published):
    private(root)
    mask = src.membership(root)
    idx, cases, parent = src.inputs(validation, draw)
    archives = [(root / n, orig.bind(root / n, h)) for n, h in ARCHIVES.items()]
    if read(root / src.STUDY / "protocol.json")["spec"] != digest(SPEC):
        raise ValueError("Changed protocol")
    targets = cohort(validation.parent / "paired", refs)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "refs": digest(refs),
        "helpers": [
            digest(Path(x.__file__))
            for x in (src, guard, prev, orig, src.pre, src.solver)
        ],
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    pilot = [i for i, v in mask.items() if v[0]][:8]
    for part, ids in (("first", pilot), ("all", range(1, 501))):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        rows = []
        for i in ids:
            f = out / f"case_{i:03d}.json"
            raw, replay, old, control = [checked(d, ff, i) for d, ff in archives]
            if (
                raw["input"] != idx[f.name]
                or replay["input"] != raw["input"]
                or old["graph"] != control["graph"]
                or any(
                    cases[i - 1][k] != targets[i - 1][k]
                    for k in ("design_id", "garment_id", "images")
                )
            ):
                raise ValueError("Different inputs")
            if (bool(raw["edits"]), bool(old["edits"])) != mask[i]:
                raise ValueError("Eligibility mismatch")
            edits, diag = [], []
            if raw["edits"]:
                p, lookup, key = parent(i)
                if key != raw["graph"]:
                    raise ValueError("Graph changed")
                edits, diag = geometry(p, lookup, targets[i - 1], raw["edits"])
            before = program(replay["edits"], old["edits"], control["edits"])
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "groups": {"geometry": raw["graph"], "program": old["graph"]},
                "geometry": edits,
                "program": before,
                "diagnostic": diag,
            }
            if not published and (part == "first" or i not in pilot):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different score")
            files[f.name] = digest(f)
            rows.append(obj)
            if i % 100 == 0:
                print(i, flush=True)
        reports = tables(rows) if part == "all" else {}
        if reports:
            t = next(
                v
                for v in reports["resize_transfer_pairs.csv"]
                if v["generator"] == "program"
                and v["strategy"] == MAIN
                and v["control"] == "declared"
            )
            if [t[k] for k in ("common", "gain", "loss", "same_motion")] != [
                753,
                0,
                0,
                550,
            ]:
                raise ValueError("S114 agreement changed")
        if not published:
            finish(out, part, files, reports)
        base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "validation", "draw", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
