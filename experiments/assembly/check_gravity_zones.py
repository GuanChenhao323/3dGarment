"""Independently pair full-gravity outcomes with the unmodified trajectories."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from direct_gather_mode import finish
from predict_stitch_program import digest, read, record_json

from experiments.assembly import gravity_zones as study


def flags(r, k):
    v = r[k]
    primary = (
        v["converged"]
        and v["retained"]
        and v["pairs"] == 0
        and (k == "base" or all(not s["whole"] for s in r["steps"]))
    )
    b = r["base"]
    safe = (
        primary
        and v["gap"] <= b["gap"] + 0.1
        and v["strain"] <= b["strain"] + 0.01
        and v["depth"] <= b["depth"] + 1
    )
    return {
        "converged": v["converged"],
        "clear": not v["pairs"],
        "retained": v["retained"],
        "fallen": v["below"],
        "peak_ok": v["peak"] <= 3,
        "primary": primary,
        "quality": safe,
        "closed": safe and v["peak"] <= 3,
    }


def compare(rows):
    stats = study.tables(rows)["gravity_zones.csv"]
    out = []
    for group in ("emitted", "procedure", "verified", "unverified"):
        keep = []
        for row in rows:
            index = {
                "verified": row["winner"],
                "unverified": "emitted"
                if row["winner"] == "procedure"
                else "procedure",
            }.get(group, group)
            r = row[index]
            if "final" in r:
                keep.append((flags(r, "base"), flags(r, "final")))
        for k in (
            "converged",
            "retained",
            "clear",
            "fallen",
            "peak_ok",
            "primary",
            "quality",
            "closed",
        ):
            n11 = sum(int(a[k] and b[k]) for a, b in keep)
            n10 = sum(int(a[k] and not b[k]) for a, b in keep)
            n01 = sum(int(b[k] and not a[k]) for a, b in keep)
            controls = {r["method"]: r[k] for r in stats if r["group"] == group}
            if controls != {"base": n11 + n10, "final": n11 + n01}:
                raise ValueError("Endpoint grade mismatch")
            out.append(
                {
                    "group": group,
                    "metric": k,
                    "cases": len(rows),
                    "excluded": len(rows) - len(keep),
                    "both": n11,
                    "original_only": n10,
                    "rigid_only": n01,
                    "neither": len(keep) - n11 - n10 - n01,
                }
            )
    return out


def run(root, first, published):
    source = root / "gravity_zones"
    parent = root / "generated_zones"
    part = "first" if first else "all"
    receipt = read(source / part / "done.json")
    meta = read(source / "protocol.json")
    if (
        receipt["source"] != digest(source / "protocol.json")
        or meta["spec"] != digest(study.PLAN)
        or meta["code"] != digest(Path(study.__file__))
        or meta["parent"] != digest(parent / "all/done.json")
        or any(digest(source / k) != h for k, h in receipt["files"].items())
    ):
        raise ValueError("Receipt mismatch")
    study.audit(root, True)
    records = read(parent / "results.json")
    rows = []
    for j, p in enumerate(records[:1] if first else records):
        row = {"rank": p["rank"], "winner": p["winner"]}
        for arm in study.g.ARMS:
            path = source / f"run_{j}_{arm}.json"
            r = read(path)
            if (
                r["study"] != receipt["source"]
                or r["initial"] != p[arm]["initial"]
                or path.name not in receipt["files"]
            ):
                raise ValueError("Initial drift")
            if r["initial"] or "failure" in r:
                if "final" in r:
                    raise ValueError("Invalid inclusion")
            else:
                archive = path.with_suffix(".npz")
                if (
                    receipt["files"][archive.name] != r["archive"]
                    or len(r["steps"]) != 2400
                    or len(r["frames"]) != 240
                ):
                    raise ValueError("Incomplete trial")
                short = p[arm]["rigid"]
                if r["steps"][:400] != short["steps"] or r["frames"][:40] != [
                    f["sha"] for f in short["frames"]
                ]:
                    raise ValueError("Prefix mismatch")
                if any(
                    s["after"] or bool(s["before"]) != bool(s["moved"])
                    for s in r["steps"]
                ):
                    raise ValueError("Invalid endpoint correction")
                with np.load(archive, allow_pickle=False) as z:
                    np.testing.assert_array_equal(
                        z["frames"], [*range(0, 240, 10), 239]
                    )
                    final = z["final"]
                    np.testing.assert_array_equal(
                        z["history"][-1], final.astype(z["history"].dtype)
                    )
                    if study.sha256(final.tobytes()).hexdigest() != r["frames"][-1]:
                        raise ValueError("Final snapshot mismatch")
            row[arm] = r
        rows.append(row)
    if first:
        print("verified gravity pilot")
        return
    out = root / "gravity_pairs"
    out.mkdir(exist_ok=True)
    tables = {"gravity_pairs.csv": compare(rows)}
    stamp = {"code": digest(Path(__file__)), "parent": digest(source / "all/done.json")}
    if not published:
        record_json(out / "protocol.json", stamp)
        finish(out, "all", {}, tables)
    elif stamp != read(out / "protocol.json"):
        raise ValueError("Audit changed")
    for k, vals in {**study.tables(rows), **tables}.items():
        f = (out if k in tables else source) / "all" / k
        if f.read_bytes() != render(vals) or (
            published and Path("reports", k).read_bytes() != render(vals)
        ):
            raise ValueError("Public table drift")
    print(digest(out / "all/done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    group = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        group.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
