"""Attribute the verified edit differences to guarding, roles and shared scalar values."""

import argparse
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
from experiments.structure import grade_resize_parents as prior
from experiments.structure import predict_resize_guard as src
from sewable.gen.stitch_program import compact

orig = prior.orig
prev = prior.prev
SPEC = src.SPEC
STUDY = "grade_resize_guard"
EARLY = "462df1383d0aa7b6c34a63b4d60879021e60ea19270a1abdacf369a86651fa53"
MODES = ("hold", "equal", "emitted", "lookup", *src.NEW, "declared")
PAIRS = (
    ("equal", "strict"),
    ("emitted", "strict"),
    ("emitted", "equal"),
    ("emitted", "plain"),
    ("emitted", "lookup"),
    ("numbers", "lookup"),
    ("roles", "lookup"),
    ("emitted", "numbers"),
    ("emitted", "roles"),
    ("plain", "equal"),
    ("declared", "emitted"),
    ("declared", "equal"),
)


def metrics(q, pin, row, ops, truth):
    answer, cost, _ = prev.unpinned(q, pin, row)
    count = int(np.count_nonzero(orig.engine.excess(answer, ops)))
    if count != row["bad"]:
        raise ValueError("Own request mismatch")
    cut = int(bool(failures(answer, {pin, *row["vertices"].keys()})))
    good = int(not cut and all(residual(answer, op) <= 3 for op in truth))
    return {"ok": good, "motion": cost, "own_fail": int(count > 0), "cut": cut}


def subset(data):
    return {k: data[k] for k in ("ok", "motion", "own_fail", "cut")}


def assess(q, ops, req, v, early):
    truth = oracle(req)
    screen = prior.raw_screen(q, req)
    new = src.variants(ops)
    for k, m in v["owners"].items():
        if compact(new[k]) != compact(ops[m]):
            raise ValueError("Changed owner")
    active = set(new) - set(v["owners"])
    if bool(v["edits"]) != bool(active):
        raise ValueError("Missing edits")
    edits = v["edits"] if active else [None] * len(early)
    # Only the diagnostic below has access to declarations.
    declared = [(op, 3.0) for op in sorted(truth, key=lambda o: prev.pair(*o[1:3]))]
    diag = orig.predict(q, {"declared": declared})
    result = []
    for (meta, p), item, d, b, s in zip(
        orig.attempts(q), edits, diag, early, screen, strict=True
    ):
        if any(d[k] != v0 or (active and item[k] != v0) for k, v0 in meta.items()):
            raise ValueError("Different intervention")
        scores = {k: subset(b[k]) for k in MODES[:4]}
        if s["allowed"] != scores["hold"]["ok"] or s["cut"] != scores["hold"]["cut"]:
            raise ValueError("Hold mismatch")
        for k, l in v["owners"].items():
            scores[k] = subset(b[l])
        if p is None:
            for k in (*active, "declared"):
                scores[k] = scores["hold"]
        else:
            for k in sorted(active):
                row = item["solutions"][k]
                if "owner" in row:
                    name = row["owner"]
                    if compact(new[name]) != compact(new[k]):
                        raise ValueError("Different programs")
                    row = item["solutions"][name]
                scores[k] = metrics(p, meta["panel"], row, new[k], truth)
            scores["declared"] = metrics(
                p, meta["panel"], d["solutions"]["declared"], declared, truth
            )
        result.append(scores)
    return result, diag


def tables(rows):
    parents = [r for r in rows if r["edits"]]
    all_edits = [e for r in parents for e in r["edits"]]
    scores = []
    contrasts = []
    for k in MODES:

        def avg(f, k=k):
            return np.mean([np.mean([e[k][f] for e in r["edits"]]) for r in parents])

        scores.append(
            {
                "mode": k,
                "n": len(rows),
                "parents": len(parents),
                "attempts": len(all_edits),
                "reused": sum(k in r["owners"] for r in parents),
                **{
                    f: sum(e[k][f] for e in all_edits)
                    for f in ("ok", "cut", "own_fail")
                },
                "ok_ppm": round(avg("ok") * 1e6),
                "mean_um": round(avg("motion")),
            }
        )
    for k, c in PAIRS:
        seq = [prev.compare(r["edits"], k, c) for r in parents]
        for t in ("rank", "graph"):
            labels = [r[t] for r in parents]
            groups = sorted(set(labels))
            net = [
                sum(
                    v["gain"] - v["loss"]
                    for v, l in zip(seq, labels, strict=True)
                    if l != a
                )
                for a in groups
            ]
            changed = {
                l for v, l in zip(seq, labels, strict=True) if v["gain"] + v["loss"]
            }
            fields = {}
            for metric, unit in (("ok", 1e6), ("shared", 1)):
                bounds = prev.bootstrap(
                    [v[metric] * unit if v[metric] is not None else None for v in seq],
                    labels,
                )
                fields.update(
                    {
                        metric + b: v
                        for b, v in zip(("", "_lo", "_hi"), bounds, strict=True)
                    }
                )
            contrasts.append(
                {
                    "method": k,
                    "control": c,
                    "grouping": t,
                    "groups": len(groups),
                    "changed": len(changed),
                    "leave_min": min(net),
                    "leave_max": max(net),
                    **{f: sum(v[f] for v in seq) for f in ("gain", "loss", "common")},
                    **fields,
                }
            )
    return {"resize_guard.csv": scores, "resize_guard_pairs.csv": contrasts}


PRED = "1de18aea9b9bf15af1898568c1a8d457853c1bbbcaa9b4b8e796b54659472c36"


def run(root, validation, draw, peers, published):
    private(root)
    mask = src.src.membership(root)
    idx, parents = src.src.inputs(validation, draw)
    archives = []
    for d, h in (
        (root / src.STUDY, PRED),
        (peers / "grade", orig.MASK),
        (root / prior.STUDY, EARLY),
    ):
        archives.append((d, orig.bind(d, h)))
    if read(root / src.STUDY / "protocol.json")["spec"] != digest(SPEC):
        raise ValueError("Changed protocol")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prediction": PRED,
        "mask": orig.MASK,
        "earlier": EARLY,
        "evaluation": digest(Path(prev.__file__)),
        "src": digest(Path(src.__file__)),
        "engine": digest(Path(orig.engine.__file__)),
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
            raw, grade, early = [checked(d, ff, i) for d, ff in archives]
            if (
                raw["input"] != idx[f.name]
                or raw["input"] != grade["input"][0]
                or early["graph"] != grade["key"]
            ):
                raise ValueError("Changed inputs")
            v = raw["variants"]
            if (v is not None) != ("raw" in mask[i]) or set(early["by_parent"]) != set(
                mask[i]
            ):
                raise ValueError("Selection changed")
            edits, diagnostic = [], []
            if v is not None:
                edits, diagnostic = assess(
                    *parents(i, ["raw"])["raw"],
                    grade["requests"],
                    v,
                    early["by_parent"]["raw"]["outcomes"],
                )
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "graph": grade["key"],
                "owners": v["owners"] if v else {},
                "edits": edits,
                "diagnostic": diagnostic,
            }
            if not published and (part == "first" or i not in pilot):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different result")
            files[f.name] = digest(f)
            rows.append(obj)
            if i % 100 == 0:
                print(i, flush=True)
        reports = tables(rows) if part == "all" else {}
        if reports and [v["ok"] for v in reports["resize_guard.csv"][:4]] != [
            225,
            728,
            718,
            705,
        ]:
            raise ValueError("Changed original scores")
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
