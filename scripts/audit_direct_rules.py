"""Locate the gap to reference declarations among complete repeat drawings."""

import argparse
from collections import Counter
from pathlib import Path

from direct_motion_control import (
    DRAW,
    SCORES,
    SEEDS,
    checked,
    cohort,
    digest,
    expand,
    expected,
    private,
    read,
    reference,
    save,
)
from score_rule_recovery import score

DIRECT = "57ff34d192b03952b0bd1280777711598a941bfc0528ac78dbb4ad6d409b5bd4"


def run(root, paired, refs, published):
    private(root)
    folders = []
    for name, h in (
        ("assignment_repeat", DRAW),
        ("assignment_repeat_grade", SCORES),
        ("direct_motion_control", DIRECT),
    ):
        path = root / name
        if digest(path / "all.json") != h:
            raise ValueError("Source")
        folders.append((path, read(path / "all.json")["files"]))
    meta = read(folders[0][0] / "protocol.json")
    if (
        digest(paired / "paired.json") != meta["paired"]
        or digest(refs) != read(folders[1][0] / "protocol.json")["refs"]
    ):
        raise ValueError("Truth")
    truth = cohort(paired, refs)
    bins = {}
    identities = Counter()
    for i in meta["schedule"]:
        d, g, c = [checked(path, idx, i) for path, idx in folders]
        for s in SEEDS:
            v = c["runs"][s]
            if not v:
                continue
            item = d["runs"][s]
            obj = item["drawing"]["geometry"]
            st = obj["stitches"]
            trace = g["runs"][s]["proof"]["initial"]["correspondence"]
            arms = v["arms"]
            y = {k: x["scores"]["joint"] for k, x in arms.items()}
            cat = (
                "shared"
                if y["declared"] and y["original"]
                else "declared_only"
                if y["declared"]
                else "pred_only"
                if y["original"]
                else "neither"
            )
            identities[s, cat] += 1
            for k in ("original", "mode", "equal"):
                pred = expand(obj, item["rules"][k])
                counts = score(expected(*reference(truth[i - 1])), st, pred, trace)
                z = arms[k]["scores"]
                if (
                    z["full_rule"] != counts["all"]["full_rule"]
                    or not counts["all"]["complete"]
                ):
                    raise ValueError("Grade mismatch")
                for group in ("all", "seam_equal", "ease", "gather"):
                    n = counts[group]
                    a = bins.setdefault((s, cat, k, group), Counter())
                    a.update(
                        target=n["target"],
                        wrong_kind=n["match"] - n["kind"],
                        wrong_side=n["kind"] - n["side"],
                        wrong_amount=n["side"] - n["three"],
                        within=n["three"],
                        exact=n["exact"],
                    )
                    if group == "all":
                        a.update(
                            joint=z["joint"],
                            verified=z["verified"],
                            correct=z["full_rule"],
                            same_commands=int(
                                item["rules"][k] == item["rules"]["original"]
                            ),
                            declared_outside=int(
                                arms["declared"]["reason"] == "infeasible"
                            ),
                            declared_fallback=arms["declared"]["scores"]["fallback"],
                        )
    out = []
    for (s, cat, k, group), v in sorted(bins.items()):
        out.append(
            {
                "fit": s,
                "subset": cat,
                "policy": k,
                "group": group,
                "drawings": identities[s, cat],
                **{
                    a: v[a] if group == "all" else ""
                    for a in (
                        "joint",
                        "verified",
                        "correct",
                        "same_commands",
                        "declared_outside",
                        "declared_fallback",
                    )
                },
                **{
                    a: v[a]
                    for a in (
                        "target",
                        "wrong_kind",
                        "wrong_side",
                        "wrong_amount",
                        "within",
                        "exact",
                    )
                },
            }
        )
    save(root / "assignment_grade/all", {"pdctrl_errors.csv": out}, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
