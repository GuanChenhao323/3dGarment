"""Check the five mask disagreements against existing amount and semantic controls."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from measure_ease_sensitivity import restrict
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json

from experiments.structure import verified_policy_intersections as old

require = old.require
AMOUNT = "f0d6043885d93243359ef8b723c37960b87172ebcbd0fbfa6ab122310e177f00"
CONSTANT = "55dc70f4c2e7f126841559fc9af985d430d1d289ff67827cb54a6704d95ee2d4"
SEMANTIC = "ad39d7184ab01a85134d6cf66e07c77834ca440ac16a3b54dac750fed98e528d"
SPEC = Path("docs/paired8-instruction-channels.md")
STUDY = "program_channel_evidence"
GROUPS = ("all", "five", "ease", "gather", "others")
KEY = "program_emitted"


def scope(rows, group):
    return [
        r
        for r in rows
        if group == "all"
        or r["family"] == group
        or group == "five"
        and r["family"] != "others"
    ]


def label(z, m):
    require(
        all(
            m["scores"][k]["verified"] == z["program_" + k]["verified"]
            for k in ("equal", "procedure", "emitted")
        )
    )
    v = z[KEY]["verified"]
    gained = v and not m["scores"]["mask"]["verified"]
    require(
        bool(gained)
        == bool(
            v
            and not any(
                z["program_" + k]["verified"] for k in ("equal", "length", "procedure")
            )
        )
    )
    if gained:
        a, b = [m["scores"]["add_" + k]["verified"] for k in ("ease", "gather")]
        require(a + b == 1)
        return "ease" if a else "gather"
    return "others"


def joined(val, grade, amount, constant, root):
    mask = root / "exempt_grade"
    sensitivity = root / "ease_sensitivity"
    g = old.files(grade, old.paired.audit.VALID)
    m = old.files(mask, old.EXEMPT)
    s = old.files(sensitivity, SEMANTIC)
    c = old.files(constant, CONSTANT)
    a = old.paired.audit.endpoint.locked(amount / "all.json", AMOUNT)
    config = old.paired.audit.endpoint.locked(amount / "protocol.json", a["protocol"])
    stamp = old.paired.audit.endpoint.locked(
        val / "graded.json", old.paired.audit.endpoint.DEVELOPMENT
    )
    require(
        config["grade"] == stamp["protocol"]
        and config["scores"] == stamp["scores"]
        and config["program_batches"] == stamp["batches"]["program"]
        and config["paired"]["inputs"] == digest(val / "inputs.json")
    )
    cases = read(val / "inputs.json")["cases"]
    require(len(cases) == 500)
    for i, case in enumerate(cases, 1):
        short = f"case_{i:03d}.json"
        long = f"case_{i:04d}.json"
        base = old.item(grade, short, i, g)["results"]
        maskrow = old.item(mask, short, i, m)
        sens = old.item(sensitivity, short, i, s)
        require(maskrow["input"][1] == sens["input"]["grade8"] == g[short])
        r = old.item(amount, long, i, a["files"])
        h = old.item(constant, long, i, c)
        require(
            r["protocol"] == a["protocol"]
            and r["design"] == case["design_id"]
            and case["rank"] == i
            and h["input"] == a["files"][long]
        )
        scores = r["rows"]["program"]
        full = base[KEY]
        alt = sens["scores"][KEY]
        require(
            h["original"] == scores["original"]
            and all(alt[k] == full[k] for k in ("t2", "verified", "joint"))
        )
        require(
            all(full[k] == x for k, x in scores["original"].items() if k != "joint")
        )
        row = {
            "family": label(base, maskrow),
            "rank": i,
            "original": full["verified"],
            "joint": full["joint"],
            "full_rule": full["full_rule"],
            "own": full["own"],
            "joint_old": scores["original"]["joint"],
            "fixed": restrict(alt, "explicit")["verified"],
            "fixed_joint": restrict(alt, "explicit")["joint"],
            "constant": h["constant"]["verified"],
        }
        for k in ("typed", "read_ease", "read_gather", "measured"):
            row[k] = scores[k]["verified"]
        yield row


def tables(rows):
    results = []
    for k, n in zip(GROUPS, (500, 5, 4, 1, 495), strict=True):
        values = scope(rows, k)
        require(len(values) == n)
        results.append(
            {
                "support": k,
                "n": n,
                **{
                    t: sum(r[t] for r in values)
                    for t in values[0]
                    if t not in ("family", "rank")
                },
            }
        )
    changes = []
    for k in ("typed", "read_ease", "read_gather", "measured", "constant", "fixed"):
        for subset in ("all", "five", "others"):
            delta = [r["original"] - r[k] for r in scope(rows, subset)]
            changes.append(
                {
                    "support": subset,
                    "control": k,
                    "n": len(delta),
                    "gain": delta.count(1),
                    "loss": delta.count(-1),
                    "tie": delta.count(0),
                }
            )
    return {"channel_checks.csv": results, "channel_transitions.csv": changes}


def write(folder, rows, tables, sources, published):
    out = folder / "all"
    if not published:
        out.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for name, buf in [
        ("cases.json", None),
        *((k, render(v)) for k, v in tables.items()),
    ]:
        f = out / name
        if buf is None:
            if not published:
                record_json(f, rows)
            require(read(f) == rows)
        else:
            if not published and not f.exists():
                f.write_bytes(buf)
            require(
                f.read_bytes() == buf
                and (not published or Path("reports", name).read_bytes() == buf)
            )
        hashes[name] = digest(f)
    meta = {"files": hashes, "sources": sources, "spec": digest(SPEC)}
    if not published:
        record_json(out / "done.json", meta)
    require(read(out / "done.json") == meta)
    print(folder.name, len(rows), digest(out / "done.json"), flush=True)


def run(val, grade, amount, constant, root, published):
    private(root)
    rows = list(joined(val, grade, amount, constant, root))
    write(
        root / STUDY,
        rows,
        tables(rows),
        [
            digest(Path(__file__)),
            digest(Path(old.__file__)),
            AMOUNT,
            CONSTANT,
            SEMANTIC,
            old.EXEMPT,
            old.paired.audit.VALID,
        ],
        published,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "grade", "amount", "constant", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
