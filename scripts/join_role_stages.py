"""Separate T2, cut-plus-seam success and stricter garment checks by stage."""

import argparse
from pathlib import Path

from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from draw_role_amount import LATE
from grade_role_amount import ALL, subsets
from predict_stitch_program import digest, read, record_json
from score_unprojected_roles import FIELDS, STAGES
from seam_fragments import signature

CHECKS = ("t2", "spr", "verified", "complete")


def join(before, after):
    result = {}
    for k in ALL:
        a = before["before"]["free" if k in LATE else k]
        raw = after["raw"][k]
        for name, x in raw.items():
            expected = (
                int(a["complete"] and not a["t1_fail"] and not a["over"])
                if name == "clean"
                else a["t1_fail" if name == "cut_fail" else name]
            )
            if x != expected:
                raise ValueError(f"Inconsistent {name} for {k}")
        v = after["scores"][k]
        row = {f: v[f] for f in FIELDS if f != "spr"}
        row["spr"] = row["t2"] * (1 - row["t1_fail"])
        result[k] = row
    for v in [*result.values(), *before["before"].values()]:
        if not 0 <= v["verified"] <= v["spr"] <= v["t2"] <= v["valid"] <= 1:
            raise ValueError("Invalid endpoints")
    return result


def tables(rows):
    totals = []
    paired = []
    for g, seq in subsets(rows):
        if not seq:
            continue
        meta = {"support": g, "n": len(seq)}
        series = {}
        for stage, names in (("before", STAGES), ("after", ALL)):
            for m in names:
                values = [r[stage][m] for r in seq]
                series[stage, m] = values
                v = {k: sum(z[k] for z in values) for k in FIELDS}
                for k in ("iou_ppm", "f1_ppm"):
                    v[k] = round(v[k] / len(values))
                totals.append({**meta, "stage": stage, "method": m, **v})
        for m in ALL:
            start = "free" if m in LATE else m
            for stage, k in (("before", start), ("before", "first"), ("after", "post")):
                for metric in CHECKS:
                    changes = [
                        a[metric] - b[metric]
                        for a, b in zip(
                            series["after", m], series[stage, k], strict=True
                        )
                    ]
                    paired.append(
                        {
                            **meta,
                            "method": m,
                            "base_stage": stage,
                            "base": k,
                            "metric": metric,
                            "gain": changes.count(1),
                            "loss": changes.count(-1),
                            "tie": changes.count(0),
                        }
                    )
    return {"stages.csv": totals, "stage_moves.csv": paired}


def run(before, after, out, first):
    roots = (before, after)
    p, q = [read(d / "protocol.json") for d in roots]
    part = "first" if first else "all"
    src = [read(d / part / "done.json") for d in roots]
    for d, m, s, name in zip(
        roots,
        (p, q),
        src,
        ("score_unprojected_roles", "grade_role_amount"),
        strict=True,
    ):
        if (
            s["source"] != digest(d / "protocol.json")
            or m["code"] != digest(Path(__file__).with_name(name + ".py"))
            or m["helpers"] != signature(m["helpers"])
        ):
            raise ValueError("Changed evaluation")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and p["source"] == q["source"]
        and p["refs"] == q["refs"]
    ):
        raise ValueError("Mixed studies")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": [digest(d / "protocol.json") for d in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot changed")
    files = {}
    rows = []
    for i in range(SIZE + 1, 1 + (SIZE + 8 if first else 500)):
        name = f"case_{i:03d}.json"
        a, b = [checked(d, s["files"], i) for d, s in zip(roots, src, strict=True)]
        if a["input"] != b["input"] or a["design"] != b["design"]:
            raise ValueError("Unpaired sample")
        v = {
            "source": stamp,
            "rank": i,
            "inputs": [s["files"][name] for s in src],
            "before": a["before"],
            "after": join(a, b),
            **{k: b[k] for k in ("gathers", "counts", "support")},
        }
        if not first and i <= SIZE + 8:
            if checked(out, pilot["files"], i) != v:
                raise ValueError("Pilot mismatch")
        else:
            record_json(out / name, v)
        files[name] = digest(out / name)
        rows.append(v)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("before", "after", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
