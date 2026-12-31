"""Verify the two archives by case and replay every transfer Joint discordance."""

import argparse
import csv
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import parallel_address_audit as audit

grade = audit.prev
pred = audit.pred
store = audit.store
src = audit.src
CHECK = "0cfe654a1b81505770c9476e5cdb647eadca91f02d24c80f329b4e93ebb43255"
GRADE = "62803e2180af630bb2904fe9834bdfebd1ef91a23bf546aa517ab568b4fd95f7"


def run(root, val, adr, refs):
    store.old.private(root)
    studies = {**grade.ARCHIVES, grade.STUDY: GRADE, audit.STUDY: CHECK}
    files = {k: store.old.bind(root / k, h) for k, h in studies.items()}
    hashes, get, _, cases, texts, truth = src.load_sources(val, adr, refs)
    for m in (audit, grade):
        meta = read(root / m.STUDY / "protocol.json")
        if (
            meta["code"] != digest(Path(m.__file__))
            or meta["refs"] != digest(refs)
            or meta["draw"] != hashes
        ):
            raise ValueError("Different inputs")
    rows = []
    audits = []
    changed = 0
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        data = {k: src.archive(root / k, v, i) for k, v in files.items()}
        r = data[grade.STUDY]
        z = data[audit.STUDY]
        for rec in (r, z):
            if any(files[k][name] != v for k, v in rec["input"].items()):
                raise ValueError("Unpaired archive")
        d, b, h = get(i)
        ref = truth[i - 1]
        if (
            z["grade"] != h["grade8"]
            or d["design"] != cases[i - 1]["design_id"]
            or d["design"] != ref["design_id"]
        ):
            raise ValueError("Different case")
        a = z["audit"]
        s = r["scores"]
        for k in ("transfer", "lookup", "continued"):
            full = int(bool(a and a["complete"] and not a["misses"][k]))
            correct = a["matched"] - a["misses"][k] if a else 0
            if (s[k]["correct"], s[k]["full_rule"]) != (correct, full):
                raise ValueError("Rule audit mismatch")
        discord = any(
            s[k]["joint"] != s["transfer"]["joint"]
            for k in ("lookup", "placebo", "continued")
        )
        if discord or i <= 8:
            out = grade.compare(
                {k: v[i - 1] for k, v in texts.items()},
                d,
                b,
                data[pred.STUDY]["result"],
                data["protection_transfer"]["plan"],
                data["grade_protection_transfer"]["result"],
                ref,
            )
            if src.compact(out) != src.compact({k: r[k] for k in out}):
                raise ValueError("Recheck mismatch")
            changed += int(discord)
        rows.append(r)
        audits.append(z)
    for m, records in ((grade, rows), (audit, audits)):
        # Rebuild public numbers using the sealed private rows.
        for name, table in m.tables(records).items():
            with (Path("reports") / name).open(encoding="ascii", newline="") as reader:
                if list(csv.DictReader(reader)) != [
                    {k: str(v) for k, v in row.items()} for row in table
                ]:
                    raise ValueError("Different totals")
            if digest(root / m.STUDY / "all" / name) != digest(Path("reports") / name):
                raise ValueError("Public file changed")
    # Sparse differences can make a percentile interval look overconfident.
    # Check the support before reporting the two-sided sign sensitivity.
    differences = [
        r
        for r in rows
        if r["scores"]["transfer"]["joint"] != r["scores"]["lookup"]["joint"]
    ]
    if any(
        r["bin"] != "full" or not r["scores"]["transfer"]["joint"] for r in differences
    ):
        raise ValueError("Unexpected discordant pattern")
    groups = len({r["group"] for r in differences})
    if (len(differences), groups) != (5, 4):
        raise ValueError("Different support")
    for arm, expected in (
        ("lookup", [3, 3, 3, 0, 0, 42]),
        ("transfer", [5, 5, 5, 5, 5, 50]),
        ("continued", [5, 5, 5, 4, 4, 46]),
    ):
        if [
            sum(r["scores"][arm][k] for r in differences)
            for k in (*grade.PASS, "correct")
        ] != expected:
            raise ValueError("Different source of gain")
    print(
        "Two-sided all-positive sign tails",
        2 ** (1 - len(differences)),
        2 ** (1 - groups),
    )
    print("500 paired rows and", changed, "discordant rechecks", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
