"""Compare blind assignment and a separate intervention using reference position classes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_prefix_addresses import analyze
from beam_prefix import archive
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_joint_assignment import PLANS, helpers, infer, load, select
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import structure
from summarize_visual_mates import interval
from train_joint_assignment import MODES, labels, strip

ARMS = ("original", *MODES)
SOURCES = (*PLANS, "reference")
METRICS = (
    "valid",
    "degrees",
    "incidence",
    "sewn_order",
    "oriented",
    "rings",
    "collapsed",
    "exact",
)
TESTS = (("joint", "separate"), ("joint", "original"), ("separate", "original"))


def positional(t, a):
    if strip(t) != strip(a):
        raise ValueError("Position classes differ")
    p, _, u = labels(t).unbind(-1)
    q, _, v = labels(a).unbind(-1)
    match = p == q
    flip = u % 2 == v % 2
    return {
        "seams": len(p),
        "partner": int(match.sum()),
        "flip": int(flip.sum()),
        "partner_flip": int((match & flip).sum()),
        "full": int((match & (u == v)).sum()),
    }


def compare(t, target, choices):
    base = choices["original"]
    values = {}
    for m in ARMS:
        a = choices[m]
        if (a is None) != (base is None) or (a is not None and strip(a) != strip(base)):
            raise ValueError("Position mismatch")
        r = analyze(a, t, target)
        values[m] = {k: r[k] for k in METRICS}
        values[m]["changed"] = int(a != base)
    for k in ("valid", "degrees", "rings"):
        if len({v[k] for v in values.values()}) != 1:
            raise ValueError("Capacity changed")
    return values


def summarize(rows):
    table = []
    tests = []
    local = []
    for name, g in [*groups(rows), ("new_order", [r for r in rows if r["novel"]])]:
        if not g:
            continue
        for s in SOURCES:
            for m in ARMS:
                table.append(
                    {
                        "support": name,
                        "method": s + "_" + m,
                        "n": len(g),
                        **{
                            k: sum(r[s][m][k] for r in g) for k in (*METRICS, "changed")
                        },
                    }
                )
            for m, b in TESTS:
                keys = ("incidence", "sewn_order", "oriented", "exact")
                d = np.array([[r[s][m][k] - r[s][b][k] for k in keys] for r in g])
                for k, col, ci in zip(keys, d.T, interval(d), strict=True):
                    tests.append(effect(name, s + "_" + m, s + "_" + b, k, col, ci))
        for m in ARMS:
            local.append(
                {
                    "support": name,
                    "method": m,
                    "n": len(g),
                    **{
                        k: sum(r["position"][m][k] for r in g)
                        for k in g[0]["position"][m]
                    },
                }
            )
    return {"summary.csv": table, "pairs.csv": tests, "position.csv": local}


def run(
    features,
    data,
    serial,
    plain,
    fit,
    beam,
    pred,
    paired,
    refs,
    probe,
    audit,
    out,
    first,
):
    part = "first" if first else "all"
    n = 8 if first else 500
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models, x, cfg = load(features, data, serial, plain, fit, first)
    pm = read(pred / "protocol.json")
    bm, paths = archive(beam, part)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not bm["paired"]
        == cfg["paired"]
        == pm["paired"]
        == digest(paired / "paired.json")
        or pm["helpers"] != helpers()
        or pm["fit"] != digest(fit / "done.json")
        or pm["beam"] != digest(beam / "protocol.json")
        or read(pred / f"input_{part}.json")
        != {
            "source": digest(pred / "protocol.json"),
            "beam": digest(beam / part / "done.json"),
        }
    ):
        raise ValueError("Changed inputs")
    pf = sealed(pred, part)
    blind = [checked(pred, pf, i + 1) for i in range(n)]
    for row, item in zip(blind, paths, strict=True):
        for s, a in select(item).items():
            if row[s]["original"] != a:
                raise ValueError("Changed plan")
    # Only now read privileged information.
    for folder, src in (
        (probe, "probe_panel_order.py"),
        (audit, "audit_prefix_addresses.py"),
    ):
        if read(folder / "protocol.json")["code"] != digest(
            Path(__file__).with_name(src)
        ):
            raise ValueError("Changed archive")
    if (
        read(probe / "protocol.json")["refs"] != digest(refs)
        or read(audit / "protocol.json")["paired"] != cfg["paired"]
    ):
        raise ValueError("Changed references")
    gf = sealed(probe, part)
    af = sealed(audit, part)
    cases = cohort(paired, refs)
    prev = [checked(probe, gf, i + 1) for i in range(n)]
    tokens = [r["actions"]["all"] for r in prev]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_prefix_addresses",
                    "predict_joint_assignment",
                    "train_joint_assignment",
                    "score_coupled_images",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "score_prefix_beam",
                )
            ),
            "pred": digest(pred / "protocol.json"),
            "probe": digest(probe / "protocol.json"),
            "audit": digest(audit / "protocol.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {
            "source": stamp,
            "pred": digest(pred / part / "done.json"),
            "probe": digest(probe / part / "done.json"),
            "audit": digest(audit / part / "done.json"),
        },
    )
    rows = []
    files = {}
    for start in range(0, n, 8):
        outputs = infer(models, x[start : start + 8], tokens[start : start + 8])
        for i, extra in enumerate(outputs, start):
            t = tokens[i]
            target = structure(json.loads(cases[i]["geometry_text"]))
            old = checked(audit, af, i + 1)
            if not analyze(t, t, target)["exact"] or any(
                old[k] != prev[i][k] for k in ("unseen", "novel")
            ):
                raise ValueError("Reference mismatch")
            known = {"original": prev[i]["actions"]["order"], **extra}
            row = {
                "rank": i + 1,
                "source": stamp,
                "novel": old["novel"],
                "unseen": old["unseen"],
                "actions": known,
                "reference": compare(t, target, known),
                "position": {k: positional(t, a) for k, a in known.items()},
            }
            for s in PLANS:
                row[s] = compare(t, target, blind[i][s])
                a = blind[i][s]["original"]
                if (
                    a is not None
                    and strip(a) == strip(t)
                    and any(blind[i][s][k] != extra[k] for k in MODES)
                ):
                    raise ValueError("Failed class replay")
            for s, base in (
                ("prefix", old["prefix"]),
                ("mean", old["mean"]),
                ("reference", prev[i]["order"]),
            ):
                if any(row[s]["original"][k] != base[k] for k in METRICS):
                    raise ValueError("Baseline replay failed")
            f = out / f"case_{i + 1:03d}.json"
            record_json(f, row)
            files[f.name] = digest(f)
            rows.append(row)
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "fit",
        "beam",
        "pred",
        "paired",
        "refs",
        "probe",
        "audit",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
