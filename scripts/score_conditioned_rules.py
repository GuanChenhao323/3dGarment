"""Paired readout ablations with identical coarse drawings and topology exclusions."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from condition_rule_amount import MODES
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from read_seam_neighborhoods import SOURCES
from score_coupled_images import cohort
from score_rule_recovery import expected, materialize, score
from score_seam_neighborhoods import ROOTS, measure
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import expand

NAMES = (*ROOTS, "score_seam_neighborhoods", "condition_rule_amount")
POLICIES = ("unweighted", *MODES)


def assess(ref, data):
    truth = expected(*reference(ref))
    prior, old, blind = data[-3:]
    if bool(blind["rules"]) != bool(prior["result"]):
        raise ValueError("Rejection changed")
    if blind["rules"]:
        entries, traces = materialize(*data[:7])
        obj = entries["separate"]["drawing"]["geometry"]
        trace = traces["separate"]["correspondence"]
    scores = {}
    for mode in POLICIES:
        scores[mode] = {}
        for src in SOURCES:
            if blind["rules"]:
                codes = (
                    prior["result"]["excluded"]["neighbor"]["rules"][src]
                    if mode == "unweighted"
                    else blind["rules"][mode][src]
                )
                results = score(truth, obj["stitches"], expand(obj, codes), trace)
            else:
                results = score(truth, [], [], [])
            value = measure(results)
            previous = old["scores"]["excluded"]["neighbor"][src]
            if mode == "unweighted" and any(previous[k] != x for k, x in value.items()):
                raise ValueError("Unweighted baseline changed")
            if value["complete"] != previous["complete"] or (
                mode == "amount" and value["full_side"] != previous["full_side"]
            ):
                raise ValueError("Pairing or role changed")
            scores[mode][src] = value
    return scores


def report(rows):
    table = []
    changes = []
    keys = (
        "full",
        "full_side",
        "correct",
        "plain_correct",
        "ease_correct",
        "gather_correct",
        "other_correct",
    )
    for tag, seq in (
        ("total", rows),
        ("unseen", [r for r in rows if r["unseen"]]),
        ("new_output", [r for r in rows if r["new"]]),
    ):
        if not seq:
            continue
        data = {}
        for mode in POLICIES:
            for src in SOURCES:
                z = [r["scores"][mode][src] for r in seq]
                data[mode, src] = np.array([[r[k] for k in keys] for r in z])
                table.append(
                    {
                        "support": tag,
                        "n": len(seq),
                        "mode": mode,
                        "labels": src,
                        **{k: sum(r[k] for r in z) for k in z[0]},
                    }
                )
        for a, b in (
            (("joint", "program"), ("unweighted", "program")),
            (("amount", "program"), ("unweighted", "program")),
            (("joint", "program"), ("amount", "program")),
            (("joint", "program"), ("joint", "geometry")),
            (("joint", "program"), ("joint", "measured4")),
        ):
            delta = data[a] - data[b]
            for k, v, band in zip(keys, delta.T, interval(delta), strict=True):
                changes.append(
                    {
                        "support": tag,
                        "n": len(seq),
                        "mode": a[0],
                        "base": b[0],
                        "base_labels": b[1],
                        "metric": k,
                        "delta": int(v.sum()),
                        "gained": int((v > 0).sum()),
                        "lost": int((v < 0).sum()),
                        "low_micro": band[1],
                        "high_micro": band[2],
                    }
                )
    return {"weighted.csv": table, "contrasts.csv": changes}


def run(paired, refs, roots, out, first):
    meta, locks = zip(
        *(inputs(r, "all", s) for r, s in zip(roots, NAMES, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[-2]["refs"] != digest(refs)
        or meta[-3]["paired"] != digest(paired / "paired.json")
        or meta[-2]["inputs"] != hashes[:-2]
        or meta[-1]["inputs"][2:] != [hashes[6], hashes[-3]]
    ):
        raise ValueError("Unpaired source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**meta[-2]["helpers"], **signature(NAMES)},
            "inputs": hashes,
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "score_conditioned_rules")[1]
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        seq = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if (
            seq[-2]["input"] != hh[:-2]
            or seq[-1]["input"][2:] != [hh[6], hh[-3]]
            or seq[-1]["input"][:2] != seq[6]["input"][:2]
        ):
            raise ValueError("Wrong unclosed draft")
        row = {
            "source": stamp,
            "rank": i,
            "input": hh,
            "unseen": seq[-2]["unseen"],
            "new": seq[-2]["omitted"] == 0,
            "scores": assess(ref, seq),
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        if i <= 8 and not first and files[f] != pilot[f]:
            raise ValueError("Different results")
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired", type=Path)
    p.add_argument("refs", type=Path)
    p.add_argument("roots", type=Path, nargs=len(NAMES))
    p.add_argument("out", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
