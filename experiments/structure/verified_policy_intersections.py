"""Intersection of independent verification outcomes on the same Program prediction."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from predict_stitch_program import digest, read, record_json

from experiments.structure import paired_reader_profiles as paired

require = paired.audit.require
EXEMPT = "6f74dc967360abf552edbf8e8e5c3adcadfae0eda884f579d612478569580032"
RAW = "27eb92c3b364dad3a83528eea475ba93425ea69516b7a8755697db0e182662a7"
POLICIES = (
    "raw",
    "equal",
    "length",
    "procedure",
    "ratio",
    "lookup_mask",
    "mask",
    "add_ease",
    "add_gather",
    "emitted",
)


def files(folder, receipt):
    manifest = paired.audit.endpoint.locked(folder / "all/done.json", receipt)
    require(digest(folder / "protocol.json") == manifest["source"])
    return manifest["files"]


def item(folder, name, rank, summary):
    require(digest(folder / name) == summary[name])
    r = read(folder / name)
    require(r["rank"] == rank)
    return r


def run(grade, root, published):
    require(root.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()))
    raw = root / "paired_fidelity"
    mask = root / "exempt_grade"
    group = root / "grouped_generation"
    a, b, c, d = [
        files(p, v)
        for p, v in (
            (raw, RAW),
            (mask, EXEMPT),
            (grade, paired.audit.VALID),
            (group, paired.GROUPS),
        )
    ]
    keys = []
    groups = []
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        before, ablate, prior, tag = [
            item(folder, name, i, f)
            for folder, f in ((raw, a), (mask, b), (grade, c), (group, d))
        ]
        require(
            ablate["input"][1:] == [c[name], a[name]]
            and before["input"][0] == tag["input"]["grade8"] == c[name]
        )
        v = {k: z["verified"] for k, z in ablate["scores"].items()}
        for k in ("equal", "procedure", "emitted"):
            require(v[k] == prior["results"]["program_" + k]["verified"])
        v["length"] = prior["results"]["program_length"]["verified"]
        v["raw"] = before["scores"]["program_raw"]["verified"]
        require(set(v) == set(POLICIES) and all(x in (0, 1) for x in v.values()))
        keys.append(tuple(v[k] for k in POLICIES))
        groups.append((tag["contour"], tag["sewn"]))
    profiles = [
        {**dict(zip(POLICIES, k, strict=True)), "n": n}
        for k, n in sorted(Counter(keys).items())
    ]
    with Path("reports/exempt_scores.csv").open() as f:
        for r in csv.DictReader(f):
            require(
                sum(t[r["method"]] * t["n"] for t in profiles) == int(r["verified"])
            )
    with Path("reports/reader_profiles.csv").open() as f:
        counts = Counter((t[1], t[2], t[3], t[-1]) for t in keys)
        for r in csv.DictReader(f):
            if r["metric"] == "verified":
                require(
                    counts[
                        tuple(
                            int(r[k])
                            for k in ("equal", "length", "procedure", "emitted")
                        )
                    ]
                    == int(r["n"])
                )

    def summary(k, func):
        indices = [i for i, t in enumerate(keys) if func(t)]
        return {
            "support": k,
            "n": len(indices),
            "contours": len({groups[i][0] for i in indices}),
            "sewn": len({groups[i][1] for i in indices}),
            **{
                name: sum(keys[i][j] for i in indices)
                for j, name in enumerate(POLICIES)
            },
        }

    table = [
        summary("all", lambda t: True),
        summary("four", lambda t: t[-1] and not any(t[1:4])),
        summary("mask_gain", lambda t: t[-1] and not t[6]),
        summary("survive", lambda t: t[-1] and not any(t[:7])),
        summary("reverse", lambda t: not t[-1] and any(t[:7])),
        summary("full_only", lambda t: t[-1] and not any(t[:-1])),
    ]
    require(table[1]["n"] == table[2]["n"] == 5 and table[0]["raw"] == 58)
    out = root / "verified_policy_intersections/all"
    if not published:
        out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, rows in (
        ("policy_intersections.csv", profiles),
        ("policy_survival.csv", table),
    ):
        f = out / name
        buf = render(rows)
        if not published and not f.exists():
            f.write_bytes(buf)
        require(
            f.read_bytes() == buf
            and (not published or Path("reports", name).read_bytes() == buf)
        )
        hashes[name] = digest(f)
    info = {
        "outputs": hashes,
        "sources": [RAW, EXEMPT, paired.audit.VALID, paired.GROUPS],
        "code": [
            digest(Path(k)) for k in (__file__, "docs/verified-policy-intersections.md")
        ],
    }
    if not published:
        record_json(out / "done.json", info)
    require(read(out / "done.json") == info)
    print("profiles", len(profiles), digest(out / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("grade", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
