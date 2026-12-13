"""Hold the generated drawing fixed and switch only the lookup training labels."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from add_ease_instructions import READERS, attach, fit, infer
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from grade_added_ease import measure
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import SCRIPT_NAMES, expected, materialize, score
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

SOURCES = ("geometry", "program")
KEYS = (
    "ease_pred",
    "ease_kind",
    "ease_side",
    "ease_one",
    "ease_three",
    "ease_longer",
    "side",
    "amount",
    "full_rule",
    "joint",
    "joint_exact",
)


def labels(data):
    cfg = read(data / "protocol.json")
    if cfg["pilot"] or any(
        digest(data / k) != cfg["files"][k]
        for k in ("geometry.npy", "program.npy", "shapes.npz")
    ):
        raise ValueError("Training data changed")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        tokens = z["steps"][:, 0]
        pos = z["offsets"]
    if (
        len(pos) != 10001
        or pos[0] != 0
        or pos[-1] != len(tokens)
        or np.any(np.diff(pos) <= 0)
    ):
        raise ValueError("Wrong training cohort")
    models = {}
    for name in SOURCES:
        y = np.load(data / f"{name}.npy", allow_pickle=False)
        if len(y) != len(tokens):
            raise ValueError("Wrong label count")
        models[name] = fit((tokens[i:j].tolist(), y[i:j]) for i, j in pairwise(pos))
    return models


def prepare(data, pred, lookup, out, first):
    p, ph = inputs(pred, "all", "predict_completed_pairs")
    l, lh = inputs(lookup, "all", "project_action_lookup")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or l["training"] != digest(data / "protocol.json")
        or l["inputs"][0] != digest(pred / "all/done.json")
        or p["paired"] != l["paired"]
    ):
        raise ValueError("Unpaired sources")
    out.mkdir(parents=True, exist_ok=True)
    models = labels(data)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                ["add_ease_instructions", "action_lookup", "draw_live_address"]
            ),
            "lookup": digest(lookup / "all/done.json"),
            "training": l["training"],
            "paired": p["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        x = checked(pred, ph, i)
        l = checked(lookup, lh, i)
        f = f"case_{i:03d}.json"
        if l["input"][0] != ph[f]:
            raise ValueError("Unpaired action stream")
        codes = {}
        if l["stream"] is not None:
            t = selected(x["plain"])
            for name, model in models.items():
                _, c = infer(model, t, l)
                codes[name] = c
        record_json(
            out / f,
            {"source": stamp, "rank": i, "input": [ph[f], lh[f]], "codes": codes},
        )
        files[f] = digest(out / f)
    finish(out, "first" if first else "all", files)


def compare(ref, records):
    _, _, _, _, struct, control, _, add, blind = records
    truth = expected(*reference(ref))
    if bool(add["entries"]) != bool(blind["codes"]):
        raise ValueError("Mismatched rejection")
    if add["entries"]:
        entries, traces = materialize(*records[:7])
    result = {}
    for m in READERS:
        ev = struct["scores"][m] if m in struct["scores"] else control["scores"][m]
        r = {}
        for name in SOURCES:
            if add["entries"]:
                e = entries[m]
                obj = e["drawing"]["geometry"]
                codes = attach(e["rules"], blind["codes"][name])
                if name == "program" and codes != add["entries"][m]["rules"]:
                    raise ValueError("Program prediction mismatch")
                z = score(
                    truth,
                    obj["stitches"],
                    expand(obj, codes),
                    traces[m]["correspondence"],
                )
            else:
                z = score(truth, [], [], [])
            r[name] = measure(ev, z)
            r[name].update(
                ease_false=z["ease"]["pred"] - z["ease"]["kind"],
                plain_lost=z["seam_equal"]["match"] - z["seam_equal"]["three"],
            )
        result[m] = r
    return result


def report(rows):
    table = []
    paired = []
    for tag, part in [("total", rows), ("unseen", [x for x in rows if x["unseen"]])]:
        if not part:
            continue
        for m in READERS:
            v = [x["scores"][m] for x in part]
            keys = (*KEYS, "ease_false", "plain_lost")
            for src in SOURCES:
                table.append(
                    {
                        "support": tag,
                        "n": len(part),
                        "method": m,
                        "labels": src,
                        **{
                            k: sum(x[src][k] for x in v)
                            for k in (
                                *keys,
                                "verified",
                                "matched",
                                "ease_target",
                                "ease_match",
                            )
                        },
                    }
                )
            d = np.array(
                [[x["program"][k] - x["geometry"][k] for k in keys] for x in v]
            )
            for k, vec, ci in zip(keys, d.T, interval(d), strict=True):
                paired.append(
                    {
                        "support": tag,
                        "n": len(part),
                        "method": m,
                        "metric": k,
                        "delta": int(vec.sum()),
                        "gain": int((vec > 0).sum()),
                        "loss": int((vec < 0).sum()),
                        "mean_ppm": ci[0],
                        "lo_ppm": ci[1],
                        "hi_ppm": ci[2],
                    }
                )
    return {"labels.csv": table, "labels_pairs.csv": paired}


def grade(paired, refs, roots, out, first):
    names = (*SCRIPT_NAMES, "add_ease_instructions", "compare_ease_labels")
    meta, locks = zip(
        *(
            inputs(p, "first" if first and n == names[-1] else "all", n)
            for p, n in zip(roots, names, strict=True)
        ),
        strict=True,
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[-1]["paired"] != digest(paired / "paired.json")
        or meta[4]["refs"] != digest(refs)
        or meta[-2]["training"] != meta[-1]["training"]
    ):
        raise ValueError("Wrong archive")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "score_rule_recovery",
                    "grade_added_ease",
                    "summarize_visual_mates",
                )
            ),
            "inputs": [digest(p / "protocol.json") for p in roots],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        seq = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if (
            [seq[-2]["input"][k] for k in (0, 4)] != seq[-1]["input"]
            or seq[-2]["input"][1:4] != [hh[j] for j in (1, 6, 3)]
            or seq[4]["input"] != [hh[k] for k in (0, 1, 2, 5, 3)]
        ):
            raise ValueError("Unpaired predictions")
        row = {
            "source": stamp,
            "rank": i,
            "input": hh,
            "unseen": seq[4]["unseen"],
            "scores": compare(ref, seq),
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        rows.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    blind = sub.add_parser("prepare")
    for k in ("data", "pred", "lookup", "out"):
        blind.add_argument(k, type=Path)
    blind.add_argument("--first", action="store_true")
    blind.set_defaults(fn=prepare)
    audit = sub.add_parser("grade")
    audit.add_argument("paired", type=Path)
    audit.add_argument("refs", type=Path)
    audit.add_argument("roots", type=Path, nargs=9)
    audit.add_argument("out", type=Path)
    audit.add_argument("--first", action="store_true")
    audit.set_defaults(fn=grade)
    args = vars(ap.parse_args())
    args.pop("fn")(**args)
