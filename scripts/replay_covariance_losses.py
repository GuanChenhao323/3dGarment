"""Selected failure diagnostic. Frozen Full assignments are used only after drawing."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from compare_contour_covariance import reason
from compare_vertex_transfer import inputs
from contour_covariance import (
    FILES,
    compact,
    draw,
    parse_output,
    prior,
    residual,
    restore,
    stats,
    system,
)
from diagnose_covariance_lengths import GRADE, LOCK
from direct_gather_mode import finish
from draw_port_stream import checked
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from scipy.linalg import block_diag
from score_stitch_vertex import compare
from seam_fragments import signature


def optimize(a, h, precision, sys, mult):
    variance = 9 / mult

    def cost(x):
        r = residual(x, sys)
        d = x - a
        return float(d @ precision @ d + r @ r / variance)

    x = a.copy()
    values = [cost(x)]
    active = True
    for i in range(1, 21):
        if active:
            r, j = residual(x, sys, False, True)
            b = h @ j.T
            prop = a + b @ np.linalg.solve(
                j @ b + variance * np.eye(len(r)), j @ (x - a) - r
            )
            steps = [x + t * (prop - x) for t in (1.0, 0.5, 0.25)]
            trial = list(map(cost, steps))
            if not np.isfinite(trial).all():
                raise ValueError("Nonfinite trial")
            k = int(np.argmin(trial))
            active = trial[k] < values[-1]
            if active:
                x = steps[k]
                values.append(trial[k])
        if i in (4, 20):
            yield i, x, values.copy()


def candidates(fit, bank, plan, free, rules):
    slots, _ = restore(fit, plan, False)
    keys = [(a[0], t) for a, t in sorted(slots.items())]
    arrays = [
        prior(np.asarray(p["verts"], float), bank[k], "full")
        for p, k in zip(free["panels"], keys, strict=True)
    ]
    aa, hh, pp = zip(*arrays, strict=True)
    args = np.concatenate(aa), block_diag(*hh), block_diag(*pp), system(free, rules)
    out = {}
    for mult in (1, 16):
        for n, x, history in optimize(*args, mult):
            out[f"w{mult}_n{n}"] = {"drawing": draw(free, x), "costs": history}
    return out


def assess(item, trace):
    d = item["drawing"]
    before = set(trace["bad"])
    if d["status"] != "ok":
        return {"invalid": 1, "clean": 0, "over": 0, "gained": 0, "lost": 0, "cut": 0}
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    cut = int(bool(failures(p)))
    after = compare(p, trace["ops"])
    item["bad"] = sorted(after)
    return {
        "invalid": 0,
        "clean": int(not cut and not after),
        "over": len(after),
        "gained": len(before - after),
        "lost": len(after - before),
        "cut": cut,
    }


def tables(rows):
    out = []
    for arm in rows[0]["arms"]:
        v = [r["arms"][arm] for r in rows]
        out.append(
            {
                "arm": arm,
                "n": len(v),
                **{k: sum(e["counts"][k] for e in v) for k in v[0]["counts"]},
                "steps": sum(len(e["costs"]) - 1 for e in v),
            }
        )
    return {"covariance_replay.csv": out}


def run(root, paired, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sources = {
        "covariance_grade": "grade_contour_covariance",
        "contour_covariance": "contour_covariance",
        **{k: FILES[k] for k in ("draw", "plans")},
    }
    parent = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    m = parent["contour_covariance"][0]
    h = {k: digest(root / k / "all/done.json") for k in sources}
    fit = root.parent / "fit/all/done.json"
    file = paired / "geometry.train.jsonl"
    if not (
        h["covariance_grade"] == GRADE
        and h["contour_covariance"] == LOCK["contour_covariance"]
        and all(h[k] == m["sources"][k] for k in ("draw", "plans"))
        and digest(fit) == m["fit"]
        and m["paired"] == digest(paired / "paired.json")
        and digest(file) == read(paired / "paired.json")["train"]["geometry"]["sha256"]
    ):
        raise ValueError("Source drift")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(Path("docs/contour-covariance-results.md")),
        "helpers": {
            **parent["covariance_grade"][0]["helpers"],
            **signature(
                (
                    *sources.values(),
                    "compare_contour_covariance",
                    "diagnose_covariance_lengths",
                    "check_plan_evidence",
                )
            ),
        },
    }

    def get(k, i):
        return checked(root / k, parent[k][1], i)

    ids = []
    for i in range(1, 501):
        z = get("covariance_grade", i)["scores"]
        if z["no_ease"]["clean"] and reason(z["full"]) == "length":
            ids.append(i)
    if len(ids) != 14:
        raise ValueError("Wrong selection")
    out = root / "covariance_replay"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        data = tables([checked(out, f, i) for i in ids])
        if old != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Wrong published results")
        print("Verified selected losses")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    model = stats(file)
    rows = []
    files = {}
    for i in ids[:2] if first else ids:
        name = f"case_{i:03d}.json"
        z, c, b, p = [get(k, i) for k in sources]
        if z["input"]["contour_covariance"] != parent["contour_covariance"][1][
            name
        ] or any(c["input"][k] != parent[k][1][name] for k in ("plans", "draw")):
            raise ValueError("Wrong parent")
        free = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]["geometry"]
        entries = candidates(read(fit), model, p["plans"]["joint"], free, c["rules"])
        orig = entries["w1_n4"]
        if (
            compact(orig["drawing"]) != compact(c["drawings"]["full"])
            or orig["costs"] != c["costs"]["full"]
        ):
            raise ValueError("Original reconstruction drift")
        for entry in entries.values():
            entry["counts"] = assess(entry, z["traces"]["full"])
        if orig["bad"] != z["traces"]["full"]["bad"] or orig["counts"]["cut"]:
            raise ValueError("Original score drift")
        row = json.loads(
            compact(
                {"source": digest(out / "protocol.json"), "rank": i, "arms": entries}
            )
        )
        if pilot and i in ids[:2] and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("paired", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
