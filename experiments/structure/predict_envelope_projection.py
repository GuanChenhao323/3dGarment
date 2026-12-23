"""Generate pinned responses from raw geometry and pairings alone."""

import argparse
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from screen_panel_edits import failures

from experiments.structure import envelope_projection as solver
from experiments.structure import evaluate_walk as base
from experiments.structure import predict_resize_choice as src
from sewable.gen.stitch_program import compact

SPEC = Path("docs/envelope-projection.md")
STUDY = "predict_envelope_projection"
orig = src.src.src
prev = src.src.prev
NEW = ("loose", "band", "envelope")


def response(q, pin, r, bands, ops):
    vertices = {
        k: v.vertices.tolist()
        for k, v in r.panels.items()
        if not np.array_equal(v.vertices, q.panels[k].vertices)
    }
    p, cost, _ = prev.unpinned(q, pin, {"vertices": vertices})
    risk = solver.violations(p, bands)
    bad = (
        sum(x > 0 for x in risk)
        if ops is None
        else int(np.count_nonzero(solver.local.excess(p, ops)))
    )
    cut = int(bool(failures(p, {pin, *vertices.keys()})))
    return {
        "vertices": vertices,
        "risk": str(sum(risk)),
        "bad": bad,
        "motion": cost,
        "cut": cut,
        "cert": int(not any(risk) and not cut),
    }


def predict(p, records):
    ops = solver.rules(p)
    bands = solver.envelope(p)
    out = []
    for (meta, q), item in zip(orig.attempts(p), records, strict=True):
        if any(meta[k] != item[k] for k in meta):
            raise ValueError("Different edit")
        vals = {}
        choices = {}
        if q is None:
            choices = {k: {"fallback": 0, "robust": 0} for k in NEW}
        else:
            pin = meta["panel"]
            for k in ("equal", "loose"):
                # Only the two geometry-only policies are reused here.
                r, _, s = src.restore(q, pin, item, ops, k)
                vals[k] = response(q, pin, r, bands, ops[k])
                if vals[k]["bad"] != s["bad"]:
                    raise ValueError("Different policy")
            if compact(ops["band"]) == compact(ops["equal"]):
                vals["band"] = vals["equal"]
            elif compact(ops["band"]) == compact(ops["loose"]):
                vals["band"] = vals["loose"]
            else:
                r = solver.local.propagate(p, q, pin, ops["band"])
                vals["band"] = response(q, pin, r, bands, ops["band"])
            r = solver.solve(p, q, pin, bands)
            vals["envelope"] = response(q, pin, r, bands, None)
            for k in NEW:
                choices[k] = select(vals["equal"], vals[k])
        out.append({**meta, "scores": vals, "choices": choices})
    return out


def select(g, r):
    from fractions import Fraction

    def key(x, method):
        if method == "fallback":
            return (x["cut"], bool(x["bad"]))
        return x["cut"], Fraction(x["risk"]), x["motion"]

    return {m: int(key(r, m) < key(g, m)) for m in ("fallback", "robust")}


def run(root, validation, draw, published):
    private(root)
    mask = src.src.membership(root)
    idx, inputs = src.src.inputs(validation, draw)
    get = src.archive(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": digest(Path(src.__file__)),
        "engine": digest(Path(solver.__file__)),
        "prior": src.PRIOR,
        "older": src.OLDER,
        "pool": src.src.POOL,
        "helpers": [
            digest(Path(x.__file__)) for x in (orig, prev, solver.local, solver.bounds)
        ],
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
        count = 0
        for i in ids:
            f = out / f"case_{i:03d}.json"
            data = []
            if "raw" in mask[i]:
                par = inputs(i, [k for k in mask[i] if k in ("equal", "raw")])
                raw = par["raw"]
                geo = solver.rules(raw[0])
                if any(
                    compact(geo[k]) != compact(raw[1][k]) for k in ("equal", "loose")
                ):
                    raise ValueError("Different geometry rule")
                records = get(i, idx[f.name], par)
                data = predict(raw[0], records)
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "input": idx[f.name],
                "edits": data,
            }
            if not published and (part == "first" or i not in pilot):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different prediction")
            files[f.name] = digest(f)
            count += len(data)
            if i % 100 == 0:
                print(i, flush=True)
        if part == "all" and count != 888:
            raise ValueError("Wrong count")
        if not published:
            finish(out, part, files)
        base.check(out, part)
        print(part, count, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "validation", "draw"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
