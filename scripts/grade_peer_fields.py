"""Grade eight field combinations with the same independent address evaluation."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from exchange_peer_fields import LOCK, PLAN
from grade_program_peers import archive, grade, reference, references, study
from peer_field_tables import tables
from predict_stitch_program import digest
from seam_fragments import signature

PREVIOUS = "222e50f3f6e46e7e7b8f6ace6a38ef242458211f79782fcd58afd185996d0aa9"
PRED = "900ebc054b51135fd5245cbbd3025426981b3f541bbb646f4a98702d849baded"


def run(validation, refs, draw, lookup, peers, first, published):
    cases, texts, df, lf = study(validation, refs, draw, lookup)
    root = peers / "fields"
    pred, idx = inputs(root, "all", "exchange_peer_fields")
    base, f = inputs(peers / "grade", "all", "grade_program_peers")
    if not (
        digest(root / "all/done.json") == PRED
        and digest(peers / "grade/all/done.json") == PREVIOUS
        and base["prediction"] == pred["peer"] == LOCK
        and pred["plan"] == digest(PLAN)
        and base["refs"] == digest(refs)
    ):
        raise ValueError("Different experiment")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "previous": PREVIOUS,
        "pred": PRED,
        "plan": pred["plan"],
        "helpers": {
            **base["helpers"],
            **signature(
                ("exchange_peer_fields", "grade_program_peers", "peer_field_tables")
            ),
        },
    }
    out = root / "grade"
    if published:
        old, ii = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, ii, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different tables")
        print("Verified peer field effects")
        return
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        p = checked(root, idx, i)
        prev = checked(peers / "grade", f, i)
        if prev["input"] != [df[name], lf[name], p["input"]] or prev["owners"] != {
            k: v[0] for k, v in p["choices"].items()
        }:
            raise ValueError("Changed endpoint sources")
        scores = prev["scores"].copy()
        proofs = {}
        if p["solutions"] or i <= 8:
            target = reference(targets[cases[i - 1]["garment_id"]])
            d = checked(draw, df, i)
            old = checked(lookup, lf, i)
            z = grade(
                i,
                texts[i - 1],
                d["drawings"]["program"],
                old,
                {"owners": {}, "key": prev["key"], "solutions": p["solutions"]},
                target,
            )
            if z["requests"] != prev["requests"] or any(
                s != scores[k] for k, s in z["scores"].items() if k in scores
            ):
                raise ValueError("Grade replay changed")
            scores.update(z["scores"])
            proofs = z["proofs"]
        return {
            "input": [idx[name], f[name]],
            "key": prev["key"],
            "requests": prev["requests"],
            "scores": scores,
            "choices": p["choices"],
            "proofs": proofs,
        }

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "draw", "lookup", "peers"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
