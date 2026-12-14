"""Measure execution of generated instructions separately from reference checks."""

import argparse
from pathlib import Path

from check_paired_constant import substitute
from continue_generated_geometry import sha
from direct_gather_mode import finish
from predict_stitch_program import batches, collect, digest, read, record_json
from read_paired_amounts import infer
from score_coupled_images import displacement
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact


def measure(p, ops, scores, proof, method):
    r = {
        k: scores[k]
        for k in (
            "generation_rejected",
            "relation_rejected",
            "solver_failed",
            "no_match",
            "ok",
            "t2",
            "complete",
            "verified",
            "joint",
        )
    }
    if (
        sum(
            r[k]
            for k in (
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
                "no_match",
                "ok",
            )
        )
        != 1
    ):
        raise ValueError("Bad status")
    r.update(
        evaluated=0,
        requests=0,
        over_before=0,
        over_after=0,
        fixed=0,
        harmed=0,
        self=0,
        self_complete=0,
        self_verified=0,
        self_joint=0,
    )
    if not (r["ok"] or r["no_match"]):
        return {"scores": r}
    methods = proof["methods"]
    data = methods[method]
    if compact(ops) != compact(data["ops"]) or len(ops) != scores["n_pred"]:
        raise ValueError("Changed request")
    q = p.copy()
    points = methods[data["owner"]]["vertices"]
    if set(points) != set(q.panels):
        raise ValueError("Missing panel")
    for name, vs in points.items():
        q.panels[name].vertices[:] = vs
        q.panels[name].sync_edges()
    radius = displacement(p, q)
    if not radius <= 10.00001 or abs(radius - data["max_l1_mm"]) > 1e-6:
        raise ValueError("Wrong motion")

    def bad(drawing):
        return {i for i, op in enumerate(ops) if residual(drawing, op) > 3}

    before, after = bad(p), bad(q)
    ok = int(bool(ops) and not after)
    r.update(
        evaluated=1,
        requests=len(ops),
        over_before=len(before),
        over_after=len(after),
        fixed=len(before - after),
        harmed=len(after - before),
        self=ok,
        self_complete=ok * r["complete"],
        self_verified=ok * r["verified"],
        self_joint=ok * r["joint"],
    )
    return {"scores": r, "before": sorted(before), "after": sorted(after)}


def compute(texts, old, constant):
    z = {}
    for arm, text in texts.items():
        p, requests = infer(text, arm)
        for method, scores in old["rows"][arm].items():
            if scores["generation_rejected"] != int(p is None):
                raise ValueError("Generation status drift")
            z[arm + "_" + method] = measure(
                p, requests.get(method), scores, old["proof"][arm], method
            )
    if constant["changes"]:
        alt, n = substitute(texts["program"])
        if n != constant["changes"]:
            raise ValueError("Different replacement")
        p, requests = infer(alt, "program")
        z["program_constant"] = measure(
            p, requests["original"], constant["constant"], constant["trace"], "original"
        )
    else:
        if constant["constant"] != old["rows"]["program"]["original"]:
            raise ValueError("Changed unchanged program")
        z["program_constant"] = z["program_original"]
    return z


def run(pred, prior, constant, out, first, smoke):
    inputs = read(pred / "inputs.json")
    cfg = read(prior / "protocol.json")
    source = prior / ("first.json" if smoke else "all.json")
    seal = read(source)
    ctrl = constant / ("first/done.json" if smoke else "all/done.json")
    cc = read(constant / "protocol.json")
    cs = read(ctrl)
    cases = inputs["cases"]
    if (
        inputs["split"] != "val"
        or len(cases) != (8 if smoke else 500)
        or (smoke and not first)
        or not out.resolve().is_relative_to(Path.home().resolve())
        or not cfg["paired"]["inputs"] == cc["inputs"] == digest(pred / "inputs.json")
        or cfg["paired"]["short"] != smoke
        or signature(cfg["helpers"]) != cfg["helpers"]
        or cc["cases"] != digest(source)
        or cc["code"] != digest(Path(__file__).with_name("check_paired_constant.py"))
        or cs["source"] != digest(constant / "protocol.json")
        or not cc["source"] == seal["protocol"] == digest(prior / "protocol.json")
    ):
        raise ValueError("Changed development sources")
    texts = {}
    for arm in ("geometry", "program"):
        spec, values = collect(pred, arm, inputs)
        if cfg["paired"]["adapters"][arm] != digest(pred / arm / "protocol.json"):
            raise ValueError("Different adapters")
        if arm == "geometry":
            if sha(compact(values)) != cfg["paired"]["texts"]:
                raise ValueError("Different geometry")
        elif cfg["program_batches"] != [
            digest(pred / arm / f"batch_{b[0]['rank']:04d}.json")
            for b in batches(cases, spec["batch"])
        ]:
            raise ValueError("Different programs")
        texts[arm] = values
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(source),
            "constant": digest(ctrl),
            "helpers": signature(
                (
                    "read_paired_amounts",
                    "check_paired_constant",
                    "score_coupled_images",
                    "solve_local_seam_graph",
                    "repair_rectangular_panels",
                    "score_stitch_program",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    rows = []
    files = {}
    for i, case in enumerate(cases, 1):
        if first and i > 8:
            break
        name = f"case_{i:04d}.json"
        a, b = read(prior / name), read(constant / name)
        if (
            digest(prior / name) != seal["files"][name]
            or digest(constant / name) != cs["files"][name]
            or not a["rank"] == b["rank"] == case["rank"] == i
            or a["design"] != case["design_id"]
            or a["protocol"] != seal["protocol"]
            or b["source"] != cs["source"]
            or b["input"] != seal["files"][name]
        ):
            raise ValueError("Unpaired result")
        if pilot and i <= 8:
            if pilot["source"] != stamp or digest(out / name) != pilot["files"][name]:
                raise ValueError("Pilot drift")
            row = read(out / name)
        else:
            result = compute({k: v[i - 1] for k, v in texts.items()}, a, b)
            row = {"rank": i, "source": stamp, "result": result}
            record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row["result"])
    scores = []
    for m in rows[0]:
        scores.append(
            dict(
                method=m,
                n=len(rows),
                **{
                    k: sum(t[m]["scores"][k] for t in rows)
                    for k in rows[0][m]["scores"]
                },
            )
        )
    finish(out, "first" if first else "all", files, {"scores.csv": scores})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "prior", "constant", "out"):
        ap.add_argument(k, type=Path)
    for flag in ("--first", "--smoke"):
        ap.add_argument(flag, action="store_true")
    run(**vars(ap.parse_args()))
