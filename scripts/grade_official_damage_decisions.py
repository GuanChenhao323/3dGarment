"""Score frozen v2 damage decisions and intent preservation on all program seams."""

import argparse
import json
from collections import Counter
from pathlib import Path

from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import length_relation, pair
from evaluate_contextual_seam_lengths import selected_rows
from evaluate_frozen_repair import load_completed
from fit_bilateral_sleeve_factors import posterior_factors
from infer_shared_construction_factors import oriented_lengths, view_identity
from learn_panel_seam_context import predict
from localize_sleeve_damage import digest, predict_damage
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from sewable.check.seamline import seam_line_residual
from sewable.core.constraints import GATHER_MIN
from transfer_sleeve_witnesses import cap_edges, held_out_models

ARMS = (
    "equal",
    "length",
    "paired",
    "generator",
    "paired_bilateral",
    "generator_bilateral",
)


def attempts(geo, labels, fit, cut):
    sizes = oriented_lengths(geo)
    result = {}
    for a, b, _, la, lb in geo["stitches"]:
        k = pair(a, b)
        cons = labels.get(k, [])
        if len(cons) != 1:
            continue
        c = cons[0]
        e = (tuple(c[1]), tuple(c[2]))
        if e not in sizes:
            continue
        x, y = sizes[e]
        result[k] = (
            c,
            seam_line_residual(c[0], x, y, c[3] if len(c) > 3 else None) > 3,
        )
    amended = dict(result)
    group = cap_edges(geo)
    if len(group) != 4:
        return result, amended, False
    es = list(group.values())
    ks = [pair(*e) for e in es]
    if not all(
        k in result and result[k][0][:3] == ["gather", list(e[0]), list(e[1])]
        for k, e in zip(ks, es)
    ):
        return result, amended, False
    ls = [sizes[e] for e in es]
    obs = [x / y for x, y in ls]
    scores = predict_damage(ls, [result[k][0][3] for k in ks], fit)["mixture"]
    for i, k in enumerate(ks):
        c = result[k][0]
        factor = posterior_factors(obs, i, fit)[0]["mixture_model"]
        amended[k] = (
            [*c[:3], factor] if factor >= 1 + GATHER_MIN else c,
            scores[i] > cut,
        )
    return result, amended, True


def grade(program, clean_valid, raw_valid, outcomes):
    counts = Counter()
    mixed_ok = True
    all_ok = True
    compact = []
    for k in sorted(clean_valid):
        cs = program.get(k, [])
        if len(cs) != 1:
            counts["ambiguous_program"] += 1
            continue
        op = cs[0]
        kind = op[0]
        bad = k not in raw_valid
        guess, flag = outcomes.get(k, ([], False))
        same = bool(
            guess and guess[0] == kind and (kind == "seam_equal" or guess[:3] == op[:3])
        )
        label = "missing" if not guess else guess[0]
        counts["eligible"] += 1
        counts["broken"] += int(bad)
        counts["missing"] += int(not guess)
        counts["tp" if bad and flag else "fn" if bad else "fp" if flag else "tn"] += 1
        counts["type_direction_correct"] += int(same)
        if bad and kind == "seam_equal":
            counts["broken_equal"] += 1
            counts["equal_as_gather"] += int(label == "gather")
            counts["equal_as_ease"] += int(label == "ease")
            counts["broken_equal_correct"] += int(flag and same)
            mixed_ok = mixed_ok and same and flag
        if not bad and kind == "gather":
            counts["valid_gather"] += 1
            counts["gather_as_equal"] += int(label == "seam_equal")
            counts["valid_gather_correct"] += int(not flag and same)
            mixed_ok = mixed_ok and same and not flag
        all_ok = all_ok and bool(guess) and flag == bad
        compact.append((k, kind, bad, label, same, flag))
    mixed = bool(counts["valid_gather"] and counts["broken_equal"])
    return {
        "counts": dict(counts),
        "mixed": mixed,
        "mixed_ok": bool(mixed and mixed_ok),
        "exact_damage": bool(counts["eligible"] and all_ok),
        "seams": compact,
    }


def run(a):
    m, pred = load_completed(a.decoded)
    cm, _ = load_completed(a.clean)
    if any(m[k] != cm[k] for k in ("ids", "revision", "config_sha256")):
        raise ValueError("Different official view")
    fit = json.loads(a.fit.read_text())
    det = json.loads((a.detection / "results.json").read_text())
    cal = json.loads((a.risk / "calibration.json").read_text())
    reg = json.loads((a.risk / "protocol.json").read_text())
    if (
        reg["detector"] != digest(a.detection / "results.json")
        or reg["limit"] is not None
    ):
        raise ValueError("Invalid calibration protocol")
    source = json.loads((a.detection / "registration.json").read_text())
    if (
        source["fit"] != digest(a.fit)
        or source["predictor"] != digest(a.archive / "paired.pt")
        or det["registration"] != digest(a.detection / "registration.json")
    ):
        raise ValueError("Different fit or predictor")
    selected = cal["selected"]["0.1"]["mixture"]
    cut = 1.0 if selected == "untreated" else reg["grid"][selected][1]
    ids = set(m["ids"])
    clean = selected_rows(cm["records"], None, ids)
    raw = selected_rows(m["records"], None, ids)
    designs = {r["design_id"] for r in clean.values()}
    if designs & (set(fit["designs"]) | {r["design"] for r in det["rows"]}):
        raise ValueError(
            "Official roster overlaps factor, calibration, or detector test designs"
        )
    net = held_out_models(a.archive, a.training_clean, designs)["paired"]
    a.out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "source": digest(Path(__file__)),
        "decoder": digest(a.decoded / "batch_protocol.json"),
        "prediction": digest(a.decoded / "raw.jsonl"),
        "adapter": m["adapter_sha256"],
        "view": view_identity(raw),
        "risk": digest(a.risk / "calibration.json"),
        "fit": digest(a.fit),
        "cut": cut,
        "ids": m["ids"],
        "limit": a.limit,
    }
    record_json(a.out / "protocol.json", protocol)
    reference = None
    if a.match:
        ref = json.loads((a.match / "protocol.json").read_text())
        if any(
            protocol[k] != ref[k]
            for k in ("source", "risk", "fit", "cut", "ids", "view", "limit")
        ):
            raise ValueError("Mismatched final/checkpoint evaluation")
        reference = json.loads((a.match / "summary.json").read_text())["designs"]
    counts = {n: Counter() for n in ARMS}
    coverage = Counter()
    design_rows = {}
    for rid in m["ids"][: a.limit]:
        stem = rid.split("__")[-1].split(":")[0]
        path = a.out / (stem + ".json")
        if not path.exists():
            cr, dr = clean[rid], raw[rid]
            g = json.loads(dr["geometry_text"])
            if (
                cr["messages"][-1] != dr["messages"][-1]
                or cr["design_id"] != dr["design_id"]
            ):
                raise ValueError("Different program or design")
            try:
                gen = relations(pred[rid]["text"])
            except (KeyError, IndexError, TypeError, ValueError):
                gen = {}
            paired = relations(json.dumps({"constraints": predict(net, g)}))
            outcomes = {}
            outcomes["generator"], outcomes["generator_bilateral"], ga = attempts(
                g, gen, fit, cut
            )
            outcomes["paired"], outcomes["paired_bilateral"], pa = attempts(
                g, paired, fit, cut
            )
            for name in ("equal", "length"):
                ans = {}
                for x, y, _, u, v in g["stitches"]:
                    op = (
                        ["seam_equal", x, y]
                        if name == "equal"
                        else length_relation(x, y, u, v)
                    )
                    k = pair(x, y)
                    s, t = (u, v) if op[1] == x else (v, u)
                    ans[k] = (
                        op,
                        seam_line_residual(op[0], s, t, op[3] if len(op) > 3 else None)
                        > 3,
                    )
                outcomes[name] = ans
            truth = cr["messages"][-1]["content"][0]["text"]
            program = relations(truth)
            cp, graph = decode(truth, cr["geometry_text"])
            dp, _ = decode(truth, dr["geometry_text"])
            cv = valid_seams(cp, graph)[0]
            dv = valid_seams(dp, graph)[0]
            saved = {
                "id": rid,
                "coverage": {"generator": ga, "paired": pa},
                "arms": {n: grade(program, cv, dv, v) for n, v in outcomes.items()},
            }
            record_json(path, saved)
        rr = json.loads(path.read_text())
        if rr["id"] != rid:
            raise ValueError("Mismatched cached design")
        coverage.update(rr["coverage"])
        design_rows[rid] = {}
        for name, row in rr["arms"].items():
            counts[name].update(row["counts"])
            for k in ("mixed", "mixed_ok", "exact_damage"):
                counts[name][k] += row[k]
            design_rows[rid][name] = {
                k: row[k] for k in ("mixed", "mixed_ok", "exact_damage")
            }
            if reference:
                for k in ("mixed_ok", "exact_damage"):
                    old = reference[rid][name][k]
                    counts[name][k + "_gain_vs_final"] += int(row[k] and not old)
                    counts[name][k + "_loss_vs_final"] += int(old and not row[k])
    record_json(
        a.out / "summary.json",
        {
            "coverage": dict(coverage),
            "designs": design_rows,
            "counts": {n: dict(c) for n, c in counts.items()},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "decoded",
        "clean",
        "fit",
        "archive",
        "training-clean",
        "detection",
        "risk",
        "out",
    ):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--match", type=Path)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
