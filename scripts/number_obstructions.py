"""Attribute numerical hits and losses to independently archived correspondence failures."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest
from summarize_amount_selector import AUDIT
from train_amount_selector import POLICIES


def run(root, published):
    private(root)
    names = {
        "ordered_radius": "audit_neutral_order",
        "number_audit": "audit_amount_selector",
        "number_grade": "grade_amount_selector",
    }
    indices = {k: inputs(root / k, "all", s)[1] for k, s in names.items()}
    if (
        digest(root / "number_audit/all/done.json") != AUDIT
        or digest(root / "number_grade/all/done.json")
        != "dce860903f04817f765b67d56ff65791e1df6c0644defbefb206679026e7e031"
    ):
        raise ValueError("Changed cohort")
    out = defaultdict(Counter)
    for i in range(1, 501):
        o, a, g = [checked(root / k, idx, i) for k, idx in indices.items()]
        if not (
            g["input"] == a["input"]
            and all(
                a["input"][k] == o["input"][k]
                for k in ("draw", "neutral_grade", "topology")
            )
            and o["complete"] == g["complete"]
            and o["tags"] == g["tags"]
        ):
            raise ValueError("Different starting geometry")
        tag = (
            ("available" if a["available"] else "unavailable")
            if o["complete"]
            else o["reason"]
        )
        for k in POLICIES:
            s = a["summary"][k]
            fields = list(s["fields"].values())
            gain = sum(t["gain"] for t in fields)
            loss = sum(t["loss"] for t in fields)
            if gain - loss != s["hits"] - a["summary"]["median"]["hits"]:
                raise ValueError("Unexplained change")
            z = g["scores"][k]
            b = g["scores"]["median"]
            out[k, tag].update(
                n=1,
                unseen=int("unseen" in o["tags"]),
                ordered=o["oriented"],
                changed=sum(t["changed"] for t in fields),
                gain=gain,
                loss=loss,
                net=gain - loss,
                repaired_delta=z["fixed"] - b["fixed"],
                harmed_delta=z["harmed"] - b["harmed"],
                joint_delta=z["joint"] - b["joint"],
            )
    rows = [{"method": k, "stratum": s, **v} for (k, s), v in sorted(out.items())]
    data = render(rows)
    if published and data != Path("reports/number_obstructions.csv").read_bytes():
        raise ValueError("Changed attribution")
    print(data.decode(), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
