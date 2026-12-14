"""Follow structural changes to verified drawings under both early policies."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from seam_fragments import signature


def classify(a, b):
    if a == b:
        return "retained" if a else "missing"
    return "gain" if b else "loss"


def changes(row, selection, method):
    a = row["methods"]["original"]
    b = row["methods"][method]
    levels = selection["result"]
    old = levels["base"]
    new = levels["both" if method == "guided" else "terminal"]
    eq = b["equal"]["verified"] - a["equal"]["verified"]
    pred = b["learned"]["verified"] - a["learned"]["verified"]
    return {
        "graph": classify(old["graph"], new["graph"]),
        "signed": new["signed"],
        "complete": b["learned"]["complete"],
        "verified": b["learned"]["verified"],
        "old_complete": a["learned"]["complete"],
        "old_verified": a["learned"]["verified"],
        "equal_gain": int(eq > 0),
        "equal_loss": int(eq < 0),
        "learned_gain": int(pred > 0),
        "learned_loss": int(pred < 0),
        "both_gain": int(eq == pred == 1),
        "both_loss": int(eq == pred == -1),
        "different": int(eq != pred),
        "rule_gain": int(b["learned"]["verified"] > b["equal"]["verified"]),
        "rule_loss": int(b["learned"]["verified"] < b["equal"]["verified"]),
        "self_joint": b["learned"]["self_joint"],
    }


def run(terminal, split, out):
    tm, tf = inputs(terminal, "all", "grade_terminal_counts")
    sm, sf = inputs(split, "all", "separate_count_guidance")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or tm["sources"][4] != digest(split / "all/done.json")
        or sm["sources"] != tm["sources"][:3]
    ):
        raise ValueError("Incompatible sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(terminal / "all/done.json"),
            "helpers": signature(("compare_vertex_transfer", "draw_port_stream")),
        },
    )
    items = []
    for i in range(113, 501):
        r = checked(terminal, tf, i)
        s = checked(split, sf, i)
        if s["support"] != r["support"]:
            raise ValueError("Unpaired support")
        items.append((r, s))
    scores = []
    for tag in ("all", "seen", "unseen", "none", "modal", "other"):
        for method in ("guided", "terminal"):
            rows = [
                changes(r, s, method)
                for r, s in items
                if tag in ("all", r["support"], r["gathers"])
            ]
            for k in ("all", "gain", "loss", "retained", "missing"):
                seq = [r for r in rows if k in ("all", r["graph"])]
                sums = {x: sum(r[x] for r in seq) for x in rows[0] if x != "graph"}
                scores.append(
                    dict(support=tag, method=method, stage=k, n=len(seq), **sums)
                )
    finish(out, "all", {}, {"scores.csv": scores})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("terminal", "split", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
