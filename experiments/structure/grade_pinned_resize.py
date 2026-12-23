"""Grade fixed-panel propagation on all pre-registered edits and matched seam directions."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from program_ease_edits import oracle
from project_stitch_addresses import pair
from screen_panel_edits import failures, keys
from seam_fragments import signature
from solve_local_seam_graph import residual

from experiments.structure import evaluate_walk as base
from experiments.structure import pinned_resize as engine
from experiments.structure import predict_pinned_resize as src
from sewable.gen.stitch_program import compact

SCREEN = "6af3a36b9b41b0a1c499c7e699b61ecb5597637cec9873e3cf8bfff3dd6be27d"
STUDY = "grade_pinned_resize"
SPEC = src.SPEC
MODES = ("hold", *engine.MODES)
MEASURES = (
    "ok",
    "zero",
    "cut",
    "own_fail",
    "violated",
    "released_bad",
    "other_bad",
    "new_bad",
    "moved",
    "still",
    "motion",
    "max_motion",
)
PAIRS = [("release", m) for m in MODES if m != "release"] + [
    ("ratio", "hold"),
    ("ratio", "loose"),
    ("emitted", "lookup"),
    ("emitted", "equal"),
    ("emitted", "ratio"),
    ("retrieved", "ratio"),
]


def unpinned(q, pin, s):
    if pin in s["vertices"] or not set(s["vertices"]) <= set(q.panels):
        raise ValueError("Changed pin or panel set")
    result = q.copy()
    cost = cap = 0.0
    for k, v in s["vertices"].items():
        a = np.asarray(v, float)
        panel = result.panels[k]
        if panel.vertices.shape != a.shape or not np.isfinite(a).all():
            raise ValueError("Invalid vertices")
        d = np.abs(a - panel.vertices).sum(axis=1)
        cost += float(d.sum())
        cap = max(cap, float(d.max()))
        panel.vertices[:] = a
        panel.sync_edges()
    if cap > 10.00001 or not np.array_equal(
        result.panels[pin].vertices, q.panels[pin].vertices
    ):
        raise ValueError("Budget")
    return result, round(1000 * cost), round(1000 * cap)


def assess(meta, q, data, old, truth, programs):
    if any(old[k] != v or data[k] != v for k, v in meta.items()):
        raise ValueError("Changed edit")
    if q is None:
        if not meta["zero"] or data["solutions"] or old["allowed"]:
            raise ValueError("Invalid exception")
        return {k: {**dict.fromkeys(MEASURES, 0), "zero": 1} for k in MODES}
    cache = {}
    out = {}
    pin = meta["panel"]
    for k in MODES:
        vals = data["solutions"]
        item = vals[k] if k != "hold" else {"vertices": {}}
        if "owner" in item:
            if compact(programs[k]) != compact(programs[item["owner"]]):
                raise ValueError("Different program")
            item = vals[item["owner"]]
        token = compact(item["vertices"])
        if token not in cache:
            r, cost, cap = unpinned(q, pin, item)
            bad = {pair(*op[1:3]) for op in truth if residual(r, op) > 3}
            cut = int(bool(failures(r, {pin, *item["vertices"].keys()})))
            cache[token] = (r, cost, cap, bad, cut)
        r, cost, cap, bad, cut = cache[token]
        own = 0
        released = set()
        if k == "hold":
            initial = bad
            if old["cut"] != cut or old["allowed"] != int(not bad and not cut):
                raise ValueError("Changed screen")
        else:
            own = int(np.count_nonzero(engine.excess(r, programs[k])))
            if own != item["bad"]:
                raise ValueError("Wrong own compliance")
            released = {pair(*op[1:3]) for op, t in programs[k] if op[0] == "ease"}
        good = int(not cut and not bad)
        out[k] = {
            "ok": good,
            "zero": 0,
            "cut": cut,
            "own_fail": int(own > 0),
            "violated": len(bad),
            "released_bad": len(bad & released),
            "other_bad": len(bad - released),
            "new_bad": len(bad - initial),
            "moved": int(cost > 0),
            "still": int(good and cost == 0),
            "motion": cost,
            "max_motion": cap,
        }
    return out


def grade(p, programs, requests, data, old):
    truth = oracle(requests)
    if (
        failures(p)
        or any(residual(p, op) > 3 for op in truth)
        or keys(truth) != keys([o for o, t in programs["ratio"]])
    ):
        raise ValueError("Wrong parent")
    return [
        assess(meta, q, d, v, truth, programs)
        for (meta, q), d, v in zip(src.attempts(p), data, old, strict=True)
    ]


def compare(edits, k, c):
    pairs = [(e[k], e[c]) for e in edits]
    common = [a["motion"] - b["motion"] for a, b in pairs if a["ok"] and b["ok"]]
    return {
        "gain": sum(a["ok"] > b["ok"] for a, b in pairs),
        "loss": sum(a["ok"] < b["ok"] for a, b in pairs),
        "common": len(common),
        "ok": np.mean([a["ok"] - b["ok"] for a, b in pairs]),
        "motion": np.mean([a["motion"] - b["motion"] for a, b in pairs]),
        "shared": np.mean(common) if common else None,
    }


def bootstrap(seq, labels):
    tags, idx = np.unique(labels, return_inverse=True)
    groups = len(tags)
    w = np.random.default_rng(1212).multinomial(
        groups, np.full(groups, 1 / groups), size=10000
    )
    vals = np.array([r if r is not None else np.nan for r in seq])
    den = np.bincount(idx, weights=np.isfinite(vals))
    summed = np.bincount(idx, weights=np.nan_to_num(vals))
    size = w @ den
    valid = size > 0
    if not valid.any():
        return ["na"] * 3
    low, high = np.quantile((w @ summed)[valid] / size[valid], [0.025, 0.975])
    return [round(x) for x in (np.nanmean(vals), low, high)]


PRED = "c1adb6ef2958d95e83bffa82b0e61da4a0d90f9ef5d0eeede17a135d4b567616"


def tables(rows):
    parents = [r for r in rows if r["outcomes"]]
    all_edits = [e for r in parents for e in r["outcomes"]]
    scores = []
    pairs = []
    for m in MODES:
        ss = {k: sum(e[m][k] for e in all_edits) for k in MEASURES}
        gain = sum(e[m]["ok"] > e["hold"]["ok"] for e in all_edits)
        loss = sum(e[m]["ok"] < e["hold"]["ok"] for e in all_edits)

        def avg(field, m=m):
            return np.mean(
                [np.mean([e[m][field] for e in r["outcomes"]]) for r in parents]
            )

        scores.append(
            {
                "mode": m,
                "inputs": len(rows),
                "parents": len(parents),
                "attempts": len(all_edits),
                **ss,
                "gain": gain,
                "loss": loss,
                "ok_ppm": round(avg("ok") * 1e6),
                "mean_um": round(avg("motion")),
                "still_ppm": round(avg("still") * 1e6),
            }
        )
    for k, c in PAIRS:
        changes = [compare(r["outcomes"], k, c) for r in parents]
        info = {t: sum(v[t] for v in changes) for t in ("gain", "loss", "common")}
        for grouping in ("rank", "graph"):
            labels = [r[grouping] for r in parents]
            fields = {}
            for metric, unit in (("ok", 1e6), ("motion", 1), ("shared", 1)):
                seq = [
                    v[metric] * unit if v[metric] is not None else None for v in changes
                ]
                stats = bootstrap(seq, labels)
                fields.update(
                    {
                        metric + suffix: v
                        for suffix, v in zip(("", "_lo", "_hi"), stats, strict=True)
                    }
                )
            pairs.append(
                {
                    "mode": k,
                    "control": c,
                    "grouping": grouping,
                    "groups": len(set(labels)),
                    **info,
                    "shared_parents": sum(v["common"] > 0 for v in changes),
                    **fields,
                }
            )
    return {"pinned_resize.csv": scores, "pinned_resize_pairs.csv": pairs}


def run(root, validation, draw, peers, published):
    private(root)
    archive = root / src.STUDY
    predictions = src.bind(archive, PRED)
    screen = peers / "ease_edits_v2"
    labels = src.bind(screen, SCREEN)
    grade_dir = peers / "grade"
    requests = src.bind(grade_dir, src.MASK)
    idx, parent = src.inputs(validation, draw)
    selected = src.eligibility(peers, idx)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    if read(archive / "protocol.json")["spec"] != digest(SPEC):
        raise ValueError("Changed plan")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "engine": digest(Path(engine.__file__)),
        "source": digest(Path(src.__file__)),
        "prediction": PRED,
        "screen": SCREEN,
        "mask": src.MASK,
        "helpers": signature(
            (
                "screen_panel_edits",
                "program_ease_edits",
                "guard_cut_geometry",
                "solve_local_seam_graph",
            )
        ),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, ids in (("first", selected[:8]), ("all", range(1, 501))):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        rows = []
        for i in ids:
            f = out / f"case_{i:03d}.json"
            raw = checked(archive, predictions, i)
            old = checked(screen, labels, i)
            prior = checked(grade_dir, requests, i)
            expected = old["parents"].get("equal", [])
            if (
                raw["input"] != old["input"][0]
                or old["input"][2] != requests[f.name]
                or old["graph"] != prior["key"]
                or bool(expected) != (i in selected)
                or len(raw["attempts"]) != len(expected)
            ):
                raise ValueError("Wrong selection")
            outc = (
                grade(*parent(i), prior["requests"], raw["attempts"], expected)
                if expected
                else []
            )
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "graph": old["graph"],
                "outcomes": outc,
            }
            if not published and (part == "first" or i not in selected[:8]):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different scores")
            files[f.name] = digest(f)
            rows.append(obj)
            if i % 100 == 0:
                print(i, flush=True)
        reports = tables(rows) if part == "all" else {}
        if reports:
            hold = reports["pinned_resize.csv"][0]
            if [
                hold[k] for k in ("inputs", "parents", "attempts", "ok", "zero", "cut")
            ] != [500, 59, 888, 242, 28, 1]:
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
