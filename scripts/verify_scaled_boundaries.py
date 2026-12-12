"""Verify real files for every originally verified design after scaled correction."""

import argparse
from pathlib import Path

from audit_boundary_lengths import archive_data, dependencies, errors, failed, lengths
from free_boundary_lengths import restore
from predict_stitch_program import digest, read, record_json
from score_coupled_images import displacement
from seam_fragments import signature
from solve_boundary_guard import BASE
from summarize_visual_mates import write
from verify_boundary_lengths import one


def confirmed(v):
    return all(
        "failure" not in v[k]
        and not v[k]["issues"]
        and not v[k]["bad"]
        and not v[k]["threshold_changes"]
        for k in ("metric", "mesh25", "mesh10")
    )


def verify(raw, arm, truth, proposal, stats, out):
    p, ops, bad = arm
    if bad:
        raise ValueError("Original failed")
    step = proposal["step"]
    q = restore(raw, **step) if step else p
    shift = displacement(raw, q)
    if shift > 10.00001:
        raise ValueError("Exceeded original budget")
    before = failed(errors(lengths(q)["analytic"], truth))
    if before or not stats["retained"] or not stats["verified"]:
        raise ValueError("Inconsistent retained decision")
    values = one(q, ops, before, truth, out)
    return {
        "actual": values,
        "pass": int(confirmed(values)),
        "changed": int(bool(step)),
        "raw_um": round(shift * 1000),
        "matched": len(truth),
    }


def run(pred, rules, base, archive, draw, solutions, grade, guard, score, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    load = archive_data(pred, rules, base, archive, draw, solutions, grade)
    check = read(score / "all/done.json")
    gc = read(guard / "protocol.json")
    cfg = read(score / "protocol.json")
    lock = read(guard / "done.json")
    if (
        gc["source"] != digest(solutions / "done.json")
        or cfg["guard"] != digest(guard / "protocol.json")
        or gc["code"] != digest(Path(__file__).with_name("solve_boundary_guard.py"))
        or cfg["code"] != digest(Path(__file__).with_name("score_boundary_guard.py"))
        or cfg["guard"] != lock["source"]
        or check["source"] != digest(score / "protocol.json")
        or check["manifest"] != digest(guard / "done.json")
        or any(gc[k] != v for k, v in dependencies().items())
    ):
        raise ValueError("Changed parent")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(score / "all/done.json"),
            "helpers": signature(
                (
                    "verify_boundary_lengths",
                    "audit_boundary_lengths",
                    "score_coupled_images",
                )
            ),
            "dxf": digest(Path("sewable/compile/dxf.py")),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = {m: [] for m in BASE}
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        v = read(score / name)
        if (
            check["files"][name] != digest(score / name)
            or v["rank"] != i
            or v["guard"] != lock["files"][name]
            or v["source"] != check["source"]
        ):
            raise ValueError("Bad grade")
        selected = [m for m in BASE if v["data"][m]["original"]["stats"]["verified"]]
        if not selected:
            continue
        if not (out / name).exists():
            if digest(guard / name) != v["guard"]:
                raise ValueError("Changed solve")
            s, truth, arms = load(i)
            g = read(guard / name)
            values = {}
            for m in selected:
                if not s[m]["verified"]:
                    raise ValueError("Wrong selection")
                values[m] = verify(
                    arms["raw"][0],
                    arms[m],
                    truth,
                    g["arms"][m]["scaled"],
                    v["data"][m]["scaled"]["stats"],
                    out,
                )
            record_json(out / name, {"rank": i, "source": stamp, "values": values})
        row = read(out / name)
        if (
            row["source"] != stamp
            or row["rank"] != i
            or set(row["values"]) != set(selected)
        ):
            raise ValueError("Changed case")
        for m in selected:
            rows[m].append(row["values"][m])
        files[name] = digest(out / name)
        if first and len(files) == 8:
            break
        if len(files) % 10 == 0:
            print(len(files), flush=True)
    if not first and [len(rows[k]) for k in ("equal_count", "median_count")] != [
        43,
        60,
    ]:
        raise ValueError("Changed conditional sample")
    summary = []
    for m, items in rows.items():
        for k in ("metric", "mesh25", "mesh10"):
            valid = [a["actual"][k] for a in items if "failure" not in a["actual"][k]]
            summary.append(
                {
                    "method": m,
                    "stage": k,
                    "n": len(items),
                    "valid": len(valid),
                    "issues": sum(bool(a["issues"]) for a in valid),
                    "matched": sum(a["matched"] for a in valid),
                    "over": sum(a["over"] for a in valid),
                    "threshold_changes": sum(a["threshold_changes"] for a in valid),
                    "maximum_nm": max((a["max_nm"] for a in valid), default=0),
                    "warnings": sum(a["warnings"] for a in valid),
                    "changed": sum(a["changed"] for a in items),
                    "max_raw_um": max((a["raw_um"] for a in items), default=0),
                    "passed_all": sum(a["pass"] for a in items),
                }
            )
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    write(folder / "summary.csv", summary)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", len(files), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in [
        "pred",
        "rules",
        "base",
        "archive",
        "draw",
        "solutions",
        "grade",
        "guard",
        "score",
        "out",
    ]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
