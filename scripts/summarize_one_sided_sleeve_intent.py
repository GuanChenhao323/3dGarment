"""Score unilateral damage by garment, requiring both corruption directions to pass."""

import argparse
from pathlib import Path

from summarize_complete_published_frozen import read
from trace_sleeve_decisions_to_edits import save

METHODS = (
    "unchanged",
    "trust_left",
    "trust_right",
    "received_ruler",
    "query_when_split",
    "source_model_bit",
    "source_ruler_bit",
    "source_model_packet",
    "declared_ratio",
)


def summarize(a):
    source = {
        (int(r["rank"]), r["history"]): r
        for r in read(a.trace)
        if r["policy"] == "model" and r["condition"] == "substituted"
    }
    rows = read(a.scores)
    data = {(int(r["rank"]), r["history"], r["damage"], r["method"]): r for r in rows}
    directions = ("intact", "left", "right", "both")
    if len(data) != len(rows) or set(data) != {
        (*k, d, m) for k in source for d in directions for m in METHODS
    }:
        raise ValueError("Unilateral test did not cover the registered roster")
    for key in source:
        for d in directions:
            ref = data[(*key, d, "unchanged")]
            for m in METHODS:
                r = data[(*key, d, m)]
                if any(
                    r[c] != ref[c]
                    for c in ("available", "left_reads_gather", "right_reads_gather")
                ) or int(r["joint"]) != int(r["repair"]) * int(r["edit"]):
                    raise ValueError(
                        "Input or recorded outcome changed between policies"
                    )
                if r["available"] == "0" and (r["joint"] != "0" or r["selected"]):
                    raise ValueError("Missing cut received an executed decision")
            query = data[(*key, d, "query_when_split")]
            if query["available"] == "1":
                split = query["left_reads_gather"] != query["right_reads_gather"]
                control = data[
                    (*key, d, "source_ruler_bit" if split else "received_ruler")
                ]
                if int(query["source_bits"]) != split or any(
                    query[c] != control[c]
                    for c in ("selected", "target_q", "repair", "edit")
                ):
                    raise ValueError("Query used undeclared information")
        if (
            data[(*key, "left", "unchanged")]["available"]
            != data[(*key, "right", "unchanged")]["available"]
        ):
            raise ValueError("Unpaired corruption directions")

    def paired(dirs, k, method, column):
        return all(data[(*k, d, method)][column] == "1" for d in dirs)

    out = []
    for mode, dirs in (
        ("intact", ["intact"]),
        ("unilateral", ["left", "right"]),
        ("bilateral", ["both"]),
    ):
        for sub in ("all", "gather", "plain", "available_outside"):
            keys = [
                k
                for k in source
                if sub == "all"
                or sub == k[1]
                or (
                    sub == "available_outside"
                    and all(
                        data[(*k, d, "unchanged")]["available"] == "1"
                        and data[(*k, d, "unchanged")]["repair"] == "0"
                        for d in dirs
                    )
                )
            ]
            for m in METHODS:
                cuts = [data[(*k, d, m)] for k in keys for d in dirs]

                joint = sum(paired(dirs, k, m, "joint") for k in keys)
                gains = sum(
                    paired(dirs, k, m, "joint")
                    and not paired(dirs, k, "received_ruler", "joint")
                    for k in keys
                )
                losses = sum(
                    not paired(dirs, k, m, "joint")
                    and paired(dirs, k, "received_ruler", "joint")
                    for k in keys
                )
                out.append(
                    {
                        "damage": mode,
                        "subset": sub,
                        "method": m,
                        "designs": len(keys),
                        "receipts": len(cuts),
                        "available": sum(r["available"] == "1" for r in cuts),
                        "correct": sum(
                            r["selected"] == str(int(r["history"] == "gather"))
                            for r in cuts
                        ),
                        "design_repair": sum(
                            paired(dirs, k, m, "repair") for k in keys
                        ),
                        "design_edit": sum(paired(dirs, k, m, "edit") for k in keys),
                        "design_joint": joint,
                        "gains_over_received": gains,
                        "losses_over_received": losses,
                        "emitted_bits": None
                        if m == "declared_ratio"
                        else sum(int(r["source_bits"] or 0) for r in cuts),
                    }
                )
    save(a.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "scores", "out"):
        p.add_argument(name, type=Path)
    summarize(p.parse_args())
