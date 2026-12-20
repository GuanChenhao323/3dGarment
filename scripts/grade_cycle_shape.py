"""Compare graph and panel features under supplied and independently sampled drawings."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_panel_inventory import SUBSETS
from ordered_correspondence import PARENT
from ordered_drawings import FIELDS, grade
from paired8_transfer import load_sources
from paired_program_peers import archive
from predict_cycle_shape import MODELS, PLAN
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from visual_gather_votes import PAIRING

SEALED = "26f047e826b499e42fb6d669e91beaa80c0c79fc1c5dbdda7a2dceb94acbc503"
PRECISION = "09293f0b5c4d76850ef46805531c0aff91a7aebc3e9a37f082de3c1b8679fd2a"
MODES = {
    "supplied": MODELS,
    "geometry": (*MODELS, "procedure"),
    "program": (*MODELS, "procedure", "emitted"),
}
COLS = ("valid", *FIELDS)


def evaluate(i, r, p, h, precision, texts):
    target = structure(json.loads(r["geometry_text"]))
    truth = annotated(target, truth=expected(*reference(r)))
    goal = {v: rings(truth, v) for v in (True, False)}
    if (
        p["design"] != r["design_id"]
        or p["pred"]["supplied"]["graph"] != precision["commands"]
    ):
        raise ValueError("Different supplied input")
    result = {}
    for src, methods in MODES.items():
        ops = p["pred"][src]
        if src == "supplied":
            data = target
        else:
            if (ops is not None) != bool(h["results"][src + "_procedure"]["valid"]):
                raise ValueError("Rejection drift")
            data = None if ops is None else structure(json.loads(texts[src][i - 1]))
        values = {}
        for k in methods:
            if k not in MODELS:
                old = h["results"][src + "_" + k]
                values[k] = {f: old[f] for f in COLS}
            elif data is None:
                values[k] = dict.fromkeys(COLS, 0)
            else:
                values[k] = grade(data, ops[k], target, goal)
        for f in ("valid", "sewn_order", "exact_order"):
            if len({x[f] for x in values.values()}) != 1:
                raise ValueError("Changed drawing")
        result[src] = values
    for src in ("geometry", "program"):
        if (
            result[src]["graph"]["exact_order"]
            and result[src]["graph"] != result["supplied"]["graph"]
        ):
            raise ValueError("Graph equivalence failed")
    return {"unseen": h["unseen"], "novel": h["novel"], "scores": result}


def gate(idx, k):
    a = idx["all", "geometry", k]
    b = idx["all", "geometry", "graph"]
    c = idx["all", "geometry", "procedure"]
    donor = (
        idx["novel", "supplied", k]["sewn_donor"]
        - idx["novel", "supplied", "graph"]["sewn_donor"]
    )
    advance = (
        a["sewn_full"] >= b["sewn_full"] + 5
        and a["sewn_full"] >= c["sewn_full"]
        and a["sewn_donor"] >= c["sewn_donor"]
    )
    return {
        "method": k,
        "novel_gain": donor,
        "full_gain_graph": a["sewn_full"] - b["sewn_full"],
        "full_gain_procedure": a["sewn_full"] - c["sewn_full"],
        "donor_gain_procedure": a["sewn_donor"] - c["sewn_donor"],
        "advance": int(advance),
        "diagnose": int(not advance and donor >= 5),
    }


def tables(rows):
    rng = np.random.default_rng(1212)
    counts = []
    effects = []
    transfer = []
    for sub, n in SUBSETS:
        g = [r["scores"] for r in rows if sub == "all" or r[sub]]
        if n != len(g):
            raise ValueError("Subset drift")
        w = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
        for src, ms in MODES.items():
            common = {"subset": sub, "source": src}
            vals = {m: np.array([[r[src][m][f] for f in COLS] for r in g]) for m in ms}
            for m, a in vals.items():
                counts.append(
                    {
                        **common,
                        "method": m,
                        "n": n,
                        **dict(zip(COLS, map(int, a.sum(0)), strict=True)),
                    }
                )
                if src != "supplied" and m in MODELS:
                    same = [r for r in g if r[src][m]["exact_order"]]
                    for f in ("exact_kind", "exact_donor", "exact_full"):
                        pairs = [(r["supplied"][m][f], r[src][m][f]) for r in same]
                        transfer.append(
                            {
                                **common,
                                "method": m,
                                "metric": f,
                                "n": len(pairs),
                                "supplied": sum(x for x, y in pairs),
                                "generated": sum(y for x, y in pairs),
                                "gains": sum(x < y for x, y in pairs),
                                "losses": sum(x > y for x, y in pairs),
                            }
                        )
            for k in ("shape", "metric"):
                for m in ms:
                    if m in ("shape", "metric"):
                        continue
                    delta = vals[k] - vals[m]
                    lo, hi = np.percentile(w @ delta, [2.5, 97.5], axis=0)
                    for j, f in enumerate(COLS):
                        if f not in (
                            "sewn_kind",
                            "sewn_donor",
                            "sewn_full",
                            "exact_full",
                        ):
                            continue
                        d = delta[:, j]
                        effects.append(
                            {
                                **common,
                                "method": k,
                                "control": m,
                                "metric": f,
                                "gain": int(sum(d > 0)),
                                "loss": int(sum(d < 0)),
                                "delta": int(d.sum()),
                                "lo": round(float(lo[j]), 3),
                                "hi": round(float(hi[j]), 3),
                            }
                        )
    idx = {(r["subset"], r["source"], r["method"]): r for r in counts}
    return {
        "shape_cycles.csv": counts,
        "shape_pairs.csv": effects,
        "shape_transfer.csv": transfer,
        "shape_gate.csv": [gate(idx, k) for k in ("shape", "metric")],
    }


def run(val, adr, paired, refs, root, first, published):
    hashes, source, _, cases, texts, truth = load_sources(val, adr, refs)
    peers = cohort(paired, refs)
    src = root / "shape_predictions"
    prev = root / "ordered_drawings"
    prec = root / "cycle_precision"
    out = root / "shape_scores"
    m, pf = inputs(src, "all", "predict_cycle_shape")
    history, of = inputs(prev, "all", "ordered_drawings")
    _, cf = inputs(prec, "all", "replay_cycle_precision")
    if (
        digest(src / "all/done.json") != SEALED
        or digest(prev / "all/done.json") != PARENT
        or digest(prec / "all/done.json") != PRECISION
        or digest(PLAN) != m["plan"]
        or digest(refs) != history["refs"]
        or digest(paired / "paired.json") != PAIRING
    ):
        raise ValueError("Wrong cohort")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "pred": SEALED,
        "prev": PARENT,
        "replay": PRECISION,
        "refs": digest(refs),
        "drawings": hashes,
        "helpers": {
            **history["helpers"],
            **signature(
                (
                    "ordered_drawings",
                    "predict_cycle_shape",
                    "grade_panel_inventory",
                    "replay_cycle_precision",
                    "train_cycle_shape",
                )
            ),
        },
    }

    def sig(name):
        return [pf[name], of[name], cf[name]]

    if published:
        record, index = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, index, i) for i in range(1, 501)]
        if record != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Archive mismatch")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced shape comparisons")
        return

    def one(i, name):
        p = checked(src, pf, i)
        h = checked(prev, of, i)
        r = truth[i - 1]
        if (
            r != peers[i - 1]
            or r["design_id"] != cases[i - 1]["design_id"]
            or p["input"] != h["input"][0]["draw8"]
            or source(i)[2] != h["input"][0]
        ):
            raise ValueError("Input mismatch")
        return {"input": sig(name), **evaluate(i, r, p, h, checked(prec, cf, i), texts)}

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "paired", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
