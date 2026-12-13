"""Post-hoc search audit. Targets can score a fixed replay but cannot change it."""

import argparse
import json
from pathlib import Path

import torch
from audit_stitch_novelty import records
from beam_prefix import choices
from compare_external_fronts import get
from direct_gather_mode import finish
from draw_external_fronts import FAMILIES, SAMPLE, N, images, roster
from draw_port_stream import checked
from measure_external_fronts import key, reference
from predict_part_aux import restore
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from seam_fragments import signature
from stitch_topology import decoded, structure
from trace_panel_search import END, ordered, survival, teacher, trace
from train_pair_readout import backbone

from sewable.gen.train import target_of

TOTAL = N * SAMPLE
ARMS = ("internal", "original", "foreground")
FLAGS = (
    "edges1",
    "panel1",
    "edges2",
    "panel2",
    "legal",
    "any_exact",
    "complete2",
    "beats",
    "stop_first",
    "stop_top8",
    "earlier_stop",
)
MEANS = ("tokens", "path_nll", "chosen_nll", "end_nll", "end_rank")


def measure(graph, root, beam, seq):
    path = [a[0] for a in seq]
    if key(shape(path)) != key(graph) or seq[-1][0] != END or not seq[-1][2]:
        raise ValueError("Reference mismatch")
    p = survival(graph, root)
    q = [survival(graph, linear(row["actions"])) for row in beam]
    any_exact = int(any(key(shape(row["actions"])) == key(graph) for row in beam))
    complete2 = int(any(z["panel2"] for z in q))
    if not any_exact <= complete2 <= p["panel2"]:
        raise ValueError("Trace lost a path")
    pick = choices(beam)["mean"]
    loss = -sum(t[1] for t in seq) / len(seq)
    baseline = (
        None if pick is None else -beam[pick]["logp"] / len(beam[pick]["actions"])
    )
    return {
        **p,
        "legal": 1,
        "any_exact": any_exact,
        "complete2": complete2,
        "beats": int(baseline is not None and loss < baseline),
        "stop_first": int(seq[-1][-1] == 1),
        "stop_top8": int(seq[-1][-1] <= 8),
        "earlier_stop": int(any(r[2] for r in seq[:-1])),
        "tokens": len(seq),
        "path_nll": round(loss * 1000000),
        "chosen_nll": None if baseline is None else round(baseline * 1000000),
        "end_nll": round(-seq[-1][1] * 1000000),
        "end_rank": seq[-1][-1],
    }


def linear(actions):
    from trace_panel_search import unsigned_token

    node = {}
    for t in reversed(actions):
        node = {unsigned_token(t): node}
    return node


def summarize(items):
    rows = []
    for arm in ARMS:
        for s in ("all",) if arm == "internal" else ("all", *FAMILIES):
            part = [
                z["scores"]
                for z in items
                if z["arm"] == arm and (s == "all" or z["family"] == s)
            ]
            n = len(part)
            row = {
                "support": s,
                "input": arm,
                "n": n,
                "completed": sum(v["chosen_nll"] is not None for v in part),
            }
            for k in FLAGS:
                row[k] = sum(v[k] for v in part)
            for k in MEANS:
                vals = [v[k] for v in part if v[k] is not None]
                row[k] = (
                    round(1000 * sum(vals) / len(vals))
                    if k in ("tokens", "end_rank")
                    else round(sum(vals) / len(vals))
                    if vals
                    else 0
                )
            rows.append(row)
    return rows


@torch.no_grad()
def run(features, data, serial, plain, prior, paired, base, raw, fg, grade, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    net = restore(prior, cfg, plain, x, False)["plain"]
    state = torch.load(plain / "final.pt", map_location="cpu", weights_only=True)
    val = paired / "geometry.val.jsonl"
    cases = roster()
    roots = (base, raw, fg)
    meta, files = zip(*(get(k) for k in roots), strict=True)
    gr, gfiles = get(grade)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg["pilot"]
        or len(x) != 500
        or digest(paired / "paired.json") != cfg["paired"]
        or read(paired / "paired.json")["val"]["geometry"]["sha256"] != digest(val)
        or any(v["paired"] != cfg["paired"] for v in meta)
        or any(
            v["cases"] != cases
            or v["models"][0] != digest(plain / "done.json")
            or v["models"][2] != digest(prior / "done.json")
            for v in meta[1:]
        )
        or meta[1].get("foreground", False)
        or not meta[2]["foreground"]
        or gr["pred"] != digest(raw / "protocol.json")
    ):
        raise ValueError("Different predictions or weights")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "trace_panel_search",
                    "draw_external_fronts",
                    "beam_anonymous",
                    "compare_external_fronts",
                    "measure_external_fronts",
                    "anonymous_pattern",
                    "stitch_topology",
                    "predict_part_aux",
                    "train_pair_readout",
                    "score_anonymous_beam",
                    "beam_prefix",
                    "draw_port_stream",
                )
            ),
            "paired": cfg["paired"],
            "source": [digest(d / "all/done.json") for d in (*roots, grade)],
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Changed pilot")
    internal = list(records(val))
    if len(internal) != 500 or any(v["split"] != "val" for v in internal):
        raise ValueError("Not development")
    items = []
    saved = {}
    for arm, folder, h in zip(ARMS, roots, files, strict=True):
        ext = arm != "internal"
        width = N if ext else 8
        for start in range(0, width if first else TOTAL, width):
            indices = range(start, start + width)
            rows = [checked(folder, h, j + 1) for j in indices]
            if ext:
                hashes, keep, img = images(
                    cases[start : start + width], state, arm == "foreground"
                )
                if hashes != [r["image"] for r in rows] or len(keep) != width:
                    raise ValueError("Changed front")
                beams = [r["beam"] for r in rows]
            else:
                img = x[start : start + width]
                beams = [r["plain"]["beam"] for r in rows]
            trees = trace(net, img, beams)
            targets = []
            labels = []
            for j in indices:
                if ext:
                    result = checked(grade, gfiles, j + 1)
                    gt, src, err = reference(cases[j])
                    if (
                        err
                        or src != result["input"]
                        or result["blind"] != files[1][f"case_{j + 1:03d}.json"]
                    ):
                        raise ValueError("Stale reference")
                    targets.append(decoded(gt))
                    labels.append(src)
                else:
                    targets.append(structure(json.loads(target_of(internal[j]))))
                    labels.append(internal[j]["design_id"])
            refs = [ordered(g, ext) for g in targets]
            steps = teacher(net, img, refs)
            for i, j in enumerate(indices):
                name = f"{arm}_{j + 1:03d}.json"
                row = {
                    "arm": arm,
                    "rank": j + 1,
                    "family": cases[j]["family"] if ext else "internal",
                    "source": stamp,
                    "label": labels[i],
                    "blind": h[f"case_{j + 1:03d}.json"],
                    "steps": steps[i],
                    "scores": measure(targets[i], trees[i], beams[i], steps[i]),
                }
                f = out / name
                if not first and start == 0:
                    if digest(f) != pilot["files"][name] or read(f) != row:
                        raise ValueError("Pilot changed")
                else:
                    record_json(f, row)
                saved[name] = digest(f)
                items.append(row)
            print(arm, start + width, flush=True)
    finish(out, "first" if first else "all", saved, {"search.csv": summarize(items)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "features",
        "data",
        "serial",
        "plain",
        "prior",
        "paired",
        "base",
        "raw",
        "fg",
        "grade",
        "out",
    ):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
