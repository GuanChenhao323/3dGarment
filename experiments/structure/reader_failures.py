"""Separate failures of generated coverage, execution and instruction recovery."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read, record_json

from experiments.structure import reader_coverage as parent

STUDY = "reader_failures"
SPEC = Path("docs/reader-failures.md")
CONTROL = "fe191c62a3d449ee34304ad472ef4dd71889796a3f9a214f6e1a4215912db3bb"
ARMS = ("program", "geometry")
LABELS = (
    "rejected",
    "under",
    "over",
    "incomplete",
    "unverified",
    "rules",
    "own",
    "joint",
)
base = parent.base


def classify(x, raw, own):
    t2, strict, verified, joint = x[:4]
    c = raw["complete"]
    if (
        strict != c * t2
        or joint != verified * own * raw["full_rule"]
        or verified > strict
    ):
        raise ValueError("Wrong joint or initial assignment")
    if raw["generation_rejected"]:
        if c or t2:
            raise ValueError("Rejected success")
        return "rejected"
    n, m = raw["n_pred"], raw["n_gt"]
    if c != int(n == m == raw["matched"] and n > 0):
        raise ValueError("Invalid counts")
    if n != m:
        return "under" if n < m else "over"
    if not c:
        return "incomplete"
    if not verified:
        return "unverified"
    if not raw["full_rule"]:
        return "rules"
    return "joint" if own else "own"


def build(z, x, p):
    current = z["outputs"]
    e = x["results"]["program_emitted"]
    g = x["results"]["geometry_procedure"]
    if bool(p) == bool(e["generation_rejected"]):
        raise ValueError("Different rejection")
    own = p["emitted"]["least"][parent.grade.FIELDS.index("own")] if p else 0
    levels = [
        classify(current["least_E"], e, own),
        classify(current["full_G"], g, g["own"]),
    ]
    out = {}
    for i, (key, alt, others) in enumerate(
        (
            ("program", "least_P", ("least_C", "least_G")),
            ("geometry", "least_C", ("least_E", "least_P")),
        )
    ):
        out[key] = {
            "stage": levels[i],
            "lost": int(levels[1 - i] == "joint"),
            "alternate": int(current[alt][3]),
            "other": int(any(current[o][3] for o in others)),
        }
    return out


def decide(cases):
    def enough(tag, vals):
        return 2 * sum(x["stage"] == tag for x in vals) > len(vals)

    a = [x for x in cases if x["stage"] in LABELS[:4]]
    b = [x for x in a if x["lost"]]
    targets = [k for k in LABELS[:4] if enough(k, a) and enough(k, b)]
    return {
        "incomplete": len(a),
        "lost_incomplete": len(b),
        "priority": targets[0] if targets else "mixed",
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    counts = []
    priority = []
    for arm, n, lost, complete in (
        ("program", 436, 10, 126),
        ("geometry", 437, 11, 141),
    ):
        allbad = [
            r["outcomes"][arm] for r in rows if r["outcomes"][arm]["stage"] != "joint"
        ]
        sub = [x for x in allbad if x["lost"]]
        if (len(allbad), len(sub)) != (n, lost):
            raise ValueError("Wrong contrasts")
        choice = decide(allbad)
        if choice["incomplete"] != 500 - complete:
            raise ValueError("Changed coverage")
        priority.append({"arm": arm, **choice})
        for name, data in (("all", allbad), ("lost", sub)):
            for tag in LABELS[:-1]:
                group = [x for x in data if x["stage"] == tag]
                counts.append(
                    {
                        "arm": arm,
                        "scope": name,
                        "stage": tag,
                        "n": len(group),
                        "alternate": sum(x["alternate"] for x in group),
                        "other": sum(x["other"] for x in group),
                    }
                )
    return {"reader_failures.csv": counts, "reader_missing.csv": priority}


def run(adr, root, published):
    base.private(root)
    a = root / parent.STUDY
    b = root / parent.grade.STUDY
    bind = parent.transfer.src.old.src.bind
    i = bind(a, CONTROL)
    j = bind(b, parent.PROGRAM)
    c = adr / "grade/generated"
    script, h = base.SOURCES["grade8"]
    if digest(c / "all/done.json") != h:
        raise ValueError("Different reference")
    _, k = base.inputs(c, "all", script)
    conf = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "sources": [CONTROL, parent.PROGRAM, h],
        "helpers": [digest(Path(mod.__file__)) for mod in (base, parent, parent.grade)],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", conf)
    if conf != read(out / "protocol.json"):
        raise ValueError("Configuration drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for r in range(1, n + 1):
            key = f"case_{r:03d}.json"
            z = base.archive(a, i, r)
            if z["input"][:2] != [k[key], j[key]]:
                raise ValueError("Unpaired")
            values = build(z, base.archive(c, k, r), base.archive(b, j, r)["result"])
            rows.append(
                {"rank": r, "input": [i[key], j[key], k[key]], "outcomes": values}
            )
        parent.transfer.src.old.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("adr", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
