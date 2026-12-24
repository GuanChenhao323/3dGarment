"""Cross-check the completed drawing, grade and feasibility studies without fitting."""

import argparse
from pathlib import Path

from experiments.structure import draw_shared_budget as draw
from experiments.structure import grade_shared_budget as grade
from experiments.structure import motion_stages as stages

old = draw.old
fit = draw.fit_frame
RECEIPTS = {
    draw: "e0d917700f8968170efa5467cb8f7dd1f29dc4aeba867d340e914ea29bd975a6",
    grade: "0fed6d4d2f357ddfe0be4cde05fd1f8726dc3a5a1b6a14e456d42c6685e5ec98",
    stages: "1f91d3eb75163713841a9107c3952a6ce4e97187fbf2e59255b836a91ee352e4",
}
FIT = {
    "small": "05d9e5caa902ecf999aecbad0a8a7eb7b773f357f84c3c8faf81c9c6b5f60c75",
    "full": "27f6bc228b568bc1d0bfee43414ad01dc83b877e663ef1f51ad72f3c84768df1",
}


def verify(root):
    for size, n, m in (("small", 2, 3971), ("full", 18, 301662)):
        d = root / fit.STUDY / size
        spec = old.read(d / "protocol.json")
        rec = old.read(d / "done.json")
        if (
            old.digest(d / "done.json") != FIT[size]
            or spec["code"] != old.digest(Path(fit.__file__))
            or spec["dual"] != old.digest(Path(fit.aux.__file__))
            or spec["spec"] != old.digest(fit.SPEC)
            or rec["source"] != old.digest(d / "protocol.json")
            or rec["replay"] != (n == 2)
            or len(rec["history"]) != n
            or any(z["seams"] != m for z in rec["history"])
            or any(old.digest(d / (k + ".pt")) != rec["weights"][k] for k in fit.MODES)
        ):
            raise ValueError("Training drift")
    data = {}
    for mod, h in RECEIPTS.items():
        d = root / mod.STUDY
        p = old.read(d / "protocol.json")
        if p["code"] != old.digest(Path(mod.__file__)) or p["spec"] != old.digest(
            mod.SPEC
        ):
            raise ValueError("Study changed")
        if mod is draw and p["fit"] != FIT["full"]:
            raise ValueError("Wrong fit")
        files = old.bind(d, h)
        for part in ("first", "all"):
            old.base.check(d, part)
        first = old.read(d / "first/done.json")["files"]
        if first != {
            f"case_{i:03d}.json": files[f"case_{i:03d}.json"] for i in range(1, 9)
        }:
            raise ValueError("Changed first eight")
        deps = [old.bind(root / k, v) for k, v in p["archives"].items()]
        cases = []
        for i in range(1, 501):
            row = old.checked(d, files, i)
            if row["input"] != [idx[f"case_{i:03d}.json"] for idx in deps]:
                raise ValueError("Parent mismatch")
            if mod is draw:
                if set(row["entries"]) != set(fit.MODES):
                    raise ValueError("Missing method")
            else:
                cases.append(row)
        if mod is draw:
            continue
        data[mod] = cases
        tables = mod.tables(cases)
        if {"all/" + f for f in tables} != {f for f in files if f.endswith(".csv")}:
            raise ValueError("Wrong report set")
        for name, rows in tables.items():
            if (
                not old.render(rows)
                == (d / "all" / name).read_bytes()
                == (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Report drift")
            print(name, len(rows))
    from collections import Counter

    from experiments.structure.audit_vector_correspondence import mismatch

    name = "audit_vector_correspondence"
    base = root / name
    idx = old.bind(base, grade.BASE[name])
    top = {}
    for r in data[grade]:
        i = r["rank"]
        if r["input"][-1] != idx[f"case_{i:03d}.json"]:
            raise ValueError("Changed topology parent")
        t = old.checked(base, idx, i)
        if t["failure"] != mismatch(t["levels"]) or t["levels"]["exact"] != r["exact"]:
            raise ValueError("Changed topology classification")
        top[i] = t["failure"]
    for k in draw.ARMS:
        tab = []
        failures = Counter()
        for a, b in zip(data[grade], data[stages], strict=True):
            s = a["scores"][k]
            v = b["scores"][k]["projected"]["pass"]
            if (
                a["input"][0] != b["input"][0]
                or a["rank"] != b["rank"]
                or s["self_pass"] != v
            ):
                raise ValueError("Different prediction or self-compliance")
            if v:
                tab.append(s)
                if not s["complete"]:
                    failures[top[a["rank"]]] += 1
        print(k, "first structural difference", dict(sorted(failures.items())))
        print(
            k,
            "own",
            len(tab),
            "missing complete",
            sum(1 - r["complete"] for r in tab),
            "signed",
            sum(r["signed_verified"] for r in tab),
            "joint",
            sum(r["signed_joint"] for r in tab),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    verify(**vars(cli.parse_args()))
