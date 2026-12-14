"""Cross two frozen candidate sets with base and terminal count scores."""

import argparse
import json
from pathlib import Path

import torch
from beam_prefix import choices
from compare_vertex_transfer import inputs
from contact_guided_search import pick, potentials
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from score_contact_counts import compare, joined, sources
from seam_fragments import signature
from stitch_topology import structure
from train_contact_counts import counts, predict
from train_pair_readout import backbone

ARMS = ("base", "terminal", "prefix", "both")
FIELDS = ("drawn", "count", "graph", "unsigned", "signed", "all_counts")


def rerank(beam, exact, check):
    result = []
    for item in beam:
        y = counts(shape(item["actions"])[1])
        weights = exact[torch.arange(len(y)), y]
        delta = sum(weights.tolist())
        joint = float(torch.tensor(item["logp"]) + weights.sum())
        if check and (
            abs(delta - item["bonus"]) > 1e-6 or abs(joint - item["score"]) > 1e-6
        ):
            raise ValueError("Terminal potential drift")
        result.append(dict(**{k: item[k] for k in ("actions", "logp")}, score=joint))
    return result


def evaluate(d, p, stats, exact, ref):
    target = structure(json.loads(ref["geometry_text"]))
    result = {}
    selected = {}
    for old, src, k, l in (
        ("original", d, "base", "terminal"),
        ("guided", p, "prefix", "both"),
    ):
        b = rerank(src["beam"], exact, old == "guided")
        for arm, j in ((k, choices(b)["mean"]), (l, pick(b))):
            m = compare(target, b, j)
            if arm in ("base", "both") and (
                j != src["pick"] or m != stats["metrics"][old]
            ):
                raise ValueError("Changed reference choice")
            result[arm] = {f: m[f] for f in FIELDS}
            selected[arm] = b[j]["actions"] if j is not None else None
    result["same"] = {
        a + "_" + b: int(selected[a] == selected[b])
        for a, b in (
            ("base", "terminal"),
            ("base", "prefix"),
            ("terminal", "both"),
            ("prefix", "both"),
        )
    }
    return result


def tables(rows):
    scores = []
    diffs = []
    for tag in ("all", "seen", "unseen"):
        seq = [r["result"] for r in rows if tag in ("all", r["support"])]
        if not seq:
            continue
        for m in ARMS:
            scores.append(
                dict(
                    support=tag,
                    method=m,
                    n=len(seq),
                    **{k: sum(r[m][k] for r in seq) for k in FIELDS},
                )
            )
        for a, b in (
            ("base", "terminal"),
            ("base", "prefix"),
            ("terminal", "both"),
            ("prefix", "both"),
        ):
            same = sum(r["same"][a + "_" + b] for r in seq)
            for k in FIELDS:
                delta = [r[b][k] - r[a][k] for r in seq]
                diffs.append(
                    {
                        "support": tag,
                        "control": a,
                        "method": b,
                        "metric": k,
                        "n": len(seq),
                        "same_choice": same,
                        "gain": delta.count(1),
                        "loss": delta.count(-1),
                    }
                )
    return {"scores.csv": scores, "pairs.csv": diffs}


def run(
    features,
    data,
    serial,
    plain,
    guide,
    paired,
    refs,
    draw,
    grade,
    proposal,
    struct,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    roots, files, hashes, cases = sources(paired, refs, draw, grade, proposal, out)
    sm, sf = inputs(struct, "all", "score_contact_counts")
    if sm["sources"] != hashes or read(proposal / "protocol.json")[
        "distribution"
    ] != digest(guide / "all/done.json"):
        raise ValueError("Inconsistent archives")
    _, x, _ = backbone(features, data, serial, plain, "val")
    values, prior = predict(guide, plain, data, x)
    exact = potentials(values, prior)[1]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "struct": digest(struct / "all/done.json"),
            "helpers": signature(
                (
                    "score_contact_counts",
                    "beam_prefix",
                    "contact_guided_search",
                    "train_contact_counts",
                    "score_anonymous_beam",
                    "train_pair_readout",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    output = {}
    rows = []
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            row = checked(out, pilot["files"], i)
        else:
            d, g, p, ref = joined(i, roots, files, cases)
            stats = checked(struct, sf, i)
            row = {
                "rank": i,
                "source": stamp,
                "support": g["support"],
                "result": evaluate(d, p, stats, exact[i - 1], ref),
            }
            record_json(out / name, row)
        rows.append(row)
        output[name] = digest(out / name)
    finish(out, "first" if first else "all", output, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "guide",
        "paired",
        "refs",
        "draw",
        "grade",
        "proposal",
        "struct",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
