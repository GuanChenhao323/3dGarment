"""Independent comparison of geometric and predicted-command edit strategies."""

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from program_ease_edits import oracle
from screen_panel_edits import failures
from solve_local_seam_graph import residual

from experiments.structure import evaluate_walk as base
from experiments.structure import grade_resize_choice as old
from experiments.structure import predict_envelope_projection as src

SPEC = src.SPEC
STUDY = "grade_envelope_projection"
CHOICES = "784b89f85d480b36f923897729d0063e911615a5d76d7217a35e7ed788435d2e"
MODES = ("equal", "loose", "band", "envelope", "emitted", "lookup")
OPTIONS = MODES[1:]
RULES = ("fallback", "robust")


def audit(p, programs, requests, data, prior, earlier):
    truth = oracle(requests)
    if any(residual(p, x) > 3 for x in truth) or failures(p):
        raise ValueError("Invalid parent")
    if not all(src.orig.engine.excess(p, x).sum() == 0 for x in programs.values()):
        raise ValueError("Missing parent support")
    rules = src.solver.rules(p)
    bands = src.solver.envelope(p)
    result = []
    for (meta, q), r, replay, baseline in zip(
        src.orig.attempts(p), data, prior, earlier, strict=True
    ):
        if any(meta[k] != r[k] for k in meta):
            raise ValueError("Different edit")
        v = replay["solutions"].copy()
        decisions = {
            k: {m: replay["choices"][k][m] for m in RULES}
            for k in ("emitted", "lookup")
        }
        for k in ("equal", *src.NEW):
            if q is None:
                z = {"ok": 0, "motion": 0, "cut": 0, "cert": 0, "zero": 1}
            else:
                x = r["scores"][k]
                out, motion, _ = src.prev.unpinned(q, meta["panel"], x)
                cut = int(bool(failures(out, {meta["panel"], *x["vertices"].keys()})))
                errors = src.solver.violations(out, bands)
                risk = sum(errors)
                bad = (
                    sum(t > 0 for t in errors)
                    if k == "envelope"
                    else int(np.count_nonzero(src.orig.engine.excess(out, rules[k])))
                )
                if (bad, cut, motion, risk) != (
                    x["bad"],
                    x["cut"],
                    x["motion"],
                    Fraction(x["risk"]),
                ):
                    raise ValueError("Changed measurements")
                ok = int(not cut and all(residual(out, op) <= 3 for op in truth))
                cert = int(not risk and not cut)
                if x["cert"] != cert or cert > ok:
                    raise ValueError("False certificate")
                z = {"ok": ok, "motion": motion, "cut": cut, "cert": cert, "zero": 0}
            if k in baseline and any(
                z[a] != baseline[k][a] for a in ("ok", "motion", "cut", "zero")
            ):
                raise ValueError("Different S111 result")
            if k == "equal" and v[k] != z:
                raise ValueError("Changed guard")
            v[k] = z
            if k != "equal":
                choices = (
                    dict.fromkeys(RULES, 0)
                    if q is None
                    else src.select(r["scores"]["equal"], r["scores"][k])
                )
                if choices != r["choices"][k]:
                    raise ValueError("Choice drift")
                decisions[k] = choices
        result.append({"solutions": v, "choices": decisions})
    return result


def picked(e, k):
    if k in MODES:
        return e["solutions"][k]
    m, z = k.split("_")
    return old.select(e, z, m)


def summary(seq, name):
    data = [picked(e, name) for r in seq for e in r["edits"]]
    mode = name.split("_")[-1]
    pairs = [
        (e["solutions"]["equal"], e["solutions"][mode]) for r in seq for e in r["edits"]
    ]

    def avg(k, f):
        return round(
            f
            * np.mean([np.mean([picked(e, name)[k] for e in r["edits"]]) for r in seq])
        )

    return {
        "strategy": name,
        "parents": len(seq),
        "attempts": len(data),
        **{k: sum(x[k] for x in data) for k in ("ok", "zero", "cut", "cert")},
        "ok_ppm": avg("ok", 1e6),
        "motion_um": avg("motion", 1),
        "union_g": sum(max(a["ok"], b["ok"]) for a, b in pairs),
        "guard_only": sum(a["ok"] > b["ok"] for a, b in pairs),
        "guard_only_cert": sum(a["ok"] > b["ok"] and a["cert"] for a, b in pairs),
        "other_only": sum(a["ok"] < b["ok"] for a, b in pairs),
    }


def compare(seq, k, c):
    stats = [
        src.prev.compare([{0: picked(e, k), 1: picked(e, c)} for e in r["edits"]], 0, 1)
        for r in seq
    ]
    result = []
    for t in ("rank", "graph"):
        labels = [r[t] for r in seq]
        fields = {}
        for key, unit in (("ok", 1e6), ("shared", 1), ("motion", 1)):
            bounds = src.prev.bootstrap(
                [x[key] * unit if x[key] is not None else None for x in stats], labels
            )
            fields.update(
                {key + a: v for a, v in zip(("", "_lo", "_hi"), bounds, strict=True)}
            )
        result.append(
            {
                "strategy": k,
                "control": c,
                "grouping": t,
                "groups": len(set(labels)),
                **{f: sum(v[f] for v in stats) for f in ("gain", "loss", "common")},
                "shared_parents": sum(v["common"] is not None for v in stats),
                **fields,
            }
        )
    return result


def tables(rows):
    seq = [r for r in rows if r["edits"]]
    policies = [*MODES, *(m + "_" + k for m in RULES for k in OPTIONS)]
    totals = [summary(seq, k) for k in policies]
    pairs = []
    for k in policies:
        if k != "equal":
            pairs.extend(compare(seq, k, "equal"))
        if k != "robust_emitted":
            pairs.extend(compare(seq, k, "robust_emitted"))
    return {"envelope_projection.csv": totals, "envelope_projection_pairs.csv": pairs}


PRED = "6b9907a0c9581fd73d9ed34ec58175bd9a3bf032866e3d01b4f4e521f5d1d2b7"


def run(root, validation, draw, peers, published):
    private(root)
    mask = src.src.src.membership(root)
    idx, parents = src.src.src.inputs(validation, draw)
    archives = []
    for d, h in (
        (root / src.STUDY, PRED),
        (peers / "grade", src.orig.MASK),
        (root / old.STUDY, CHOICES),
        (root / "grade_resize_parents", old.EARLY),
    ):
        archives.append((d, src.orig.bind(d, h)))
    if read(root / src.STUDY / "protocol.json")["spec"] != digest(SPEC):
        raise ValueError("Changed protocol")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prediction": PRED,
        "mask": src.orig.MASK,
        "earlier": old.EARLY,
        "choices": CHOICES,
        "evaluation": digest(Path(old.__file__)),
        "src": digest(Path(src.__file__)),
        "engine": digest(Path(src.solver.__file__)),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    pilot = [i for i, v in mask.items() if "raw" in v][:8]
    for part, ids in (("first", pilot), ("all", range(1, 501))):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        rows = []
        for i in ids:
            f = out / f"case_{i:03d}.json"
            raw, grade, prior, early = [checked(d, ff, i) for d, ff in archives]
            if (
                raw["input"] != idx[f.name]
                or raw["input"] != grade["input"][0]
                or prior["graph"] != grade["key"]
                or early["graph"] != grade["key"]
            ):
                raise ValueError("Changed input")
            if bool(raw["edits"]) != ("raw" in mask[i]) or set(
                early["by_parent"]
            ) != set(mask[i]):
                raise ValueError("Wrong parent")
            edits = []
            if raw["edits"]:
                edits = audit(
                    *parents(i, ["raw"])["raw"],
                    grade["requests"],
                    raw["edits"],
                    prior["edits"],
                    early["by_parent"]["raw"]["outcomes"],
                )
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "graph": grade["key"],
                "edits": edits,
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
            z = {x["strategy"]: x["ok"] for x in reports["envelope_projection.csv"]}
            if [
                z[k]
                for k in (
                    "equal",
                    "loose",
                    "emitted",
                    "lookup",
                    "robust_emitted",
                    "robust_lookup",
                )
            ] != [728, 503, 718, 705, 748, 748]:
                raise ValueError("Changed baseline")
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
    for name in ("root", "validation", "draw", "peers"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
