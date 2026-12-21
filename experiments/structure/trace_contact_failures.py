"""Separate gaps in cyclic recognition and failures after continuous matching."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from draw_port_stream import checked

from experiments.structure import check_contact_drawings as audit

previous = audit.replay.study.previous
REPORT = Path("reports/contact_failure_paths.csv")


def outcomes(score):
    r = score["program"]
    return (
        r["complete"],
        r["complete"] * r["full_rule"],
        r["complete"] * r["full_rule"] * r["t2"],
        r["verified"] * r["full_rule"],
        r["joint"],
    )


def tables(rows, variants):
    totals = {}
    for a, alternatives in zip(rows, variants, strict=True):
        if a["scores"]["coupled"] != alternatives["partners"]:
            raise ValueError("Mismatched plans")
        for arm in ("local", "coupled", "unconditional"):
            s = a["discrete"][arm]
            group = "exact" if s["common"] else "other" if s["full"] else "miss"
            control = a["scores"][arm]
            for option, choices in (
                ("fixed", [control]),
                ("pool", list(alternatives.values())),
            ):
                if option == "pool" and arm != "coupled":
                    continue
                x = [max(w) for w in zip(*(outcomes(c) for c in choices), strict=True)]
                if x != sorted(x, reverse=True):
                    raise ValueError("Non-nested events")
                for subset in ("all", group):
                    z = totals.setdefault(
                        (arm, subset, option),
                        dict.fromkeys(
                            (
                                "n",
                                "complete",
                                "aligned",
                                "t2_aligned",
                                "verified_aligned",
                                "joint",
                                "exact_joint",
                                "recovered",
                            ),
                            0,
                        ),
                    )
                    z["n"] += 1
                    for k, v in zip(
                        (
                            "complete",
                            "aligned",
                            "t2_aligned",
                            "verified_aligned",
                            "joint",
                        ),
                        x,
                        strict=True,
                    ):
                        z[k] += v
                    z["exact_joint"] += max(
                        c["program"]["exact_joint"] for c in choices
                    )
                    z["recovered"] += x[-1] - control["program"]["joint"]
    return [
        {"layout": a, "subset": s, "method": m, **z}
        for (a, s, m), z in sorted(totals.items())
    ]


def run(root, paired, refs, published):
    earlier = previous.combine(root, paired, refs)
    old = previous.verify(root / previous.grade.STUDY / "geometry", previous.ORIGINAL)

    def options():
        for i, r in enumerate(earlier, 1):
            source = checked(*old, i)
            yield {**source["scores"], **r["scores"]}

    result = render(tables(audit.validated(root, paired, refs), options()))
    if published:
        if REPORT.read_bytes() != result:
            raise ValueError("Report drift")
        print("500 matched layouts")
    else:
        print(result.decode("ascii"), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
