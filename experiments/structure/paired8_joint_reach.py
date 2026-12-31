"""Retrospective comparison of S198 raw endpoint bounds and S444 archived solutions."""

import argparse
import hashlib
import json
from pathlib import Path

STUDIES = {
    "signed_panel_reach": "fb1bd5458e6e69a5e2959db29bfea948139f43593be3ff3000395cc42841b1b1",
    "paired8_signed_residual": "4887d8aaa2de303b32569b1cc134b53200b18faca00b7a5a7255d5f05ed88c43",
}


def checked(path, signature):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != signature:
        raise ValueError("Unrecognized archive")
    return json.loads(data)


def records(path, signature, n):
    seal = checked(path / "all" / "done.json", signature)
    for i in range(1, n + 1):
        f = f"case_{i:03d}.json"
        case = checked(path / f, seal["files"][f])
        if case["rank"] != i or case["source"] != seal["source"]:
            raise ValueError("Rank or source")
        yield case


def classify(a, b):
    if a["group"] != (
        "complete" if b["complete"] else "edge" if b["panels"] else "panel"
    ):
        raise ValueError("Different initial maps")
    reach = bool(a["plans"]["both10"])
    if not b["together"] <= reach <= b["commands"]:
        raise ValueError("Solution outside bound")
    if not b["commands"]:
        return "wrong"
    if not reach:
        return "excluded"
    return "solved" if b["together"] else "unresolved"


def main(root, n):
    archives = [records(root / k, v, n) for k, v in STUDIES.items()]
    print("arm,group,n,wrong,excluded,unresolved,solved")
    rows = list(zip(*archives, strict=True))
    for k in ("geometry_procedure", "program_emitted"):
        arm = k.split("_")[0]
        for group in ("complete", "missing"):
            counts = dict.fromkeys(("wrong", "excluded", "unresolved", "solved"), 0)
            for left, right in rows:
                a, b = left[arm], right["scores"].get(k)
                if bool(a) != bool(b):
                    raise ValueError("Different order support")
                if a and bool(b["complete"]) == (group == "complete"):
                    counts[classify(a, b)] += 1
            print(k, group, sum(counts.values()), *counts.values(), sep=",")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    main(args.root, 500 if args.full else 8)
