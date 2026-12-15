"""Separate losses due to ambiguous geometric correspondence from errors in a blind drawing."""

import argparse
from pathlib import Path

from assignment_envelope import envelope
from direct_gather_mode import finish
from draw_external_fronts import FAMILIES, SAMPLE, N
from draw_port_stream import checked
from external_8b_capacity import GRADES, archived, population
from measure_external_fronts import draw, reference
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.schema import geometry_text


def summarize(rows):
    out = []
    for support in ("all", *FAMILIES):
        for arm in ("codec", "separate"):
            sub = [r[arm] for r in rows if support == "all" or r["family"] == support]
            record = {"support": support, "method": arm, "n": len(sub)}
            for k in sub[0]:
                vals = [v[k] for v in sub]
                record[k] = (
                    round(sum(vals) / len(sub))
                    if k.endswith("_ppm")
                    else (max(vals) if k == "choices" else sum(vals))
                )
            out.append(record)
    return {"bounds.csv": out}


def run(pred, grade, codec, out, first):
    cases, pf = population(pred)
    _, gf = archived(grade, GRADES)
    cf = read(codec / "all/done.json")
    if (
        cf["source"] != digest(codec / "protocol.json")
        or read(codec / "protocol.json")["code"]
        != signature(("external_8b_capacity",))["external_8b_capacity"]
        or digest(codec / "all/capacity.csv") != cf["files"]["all/capacity.csv"]
        or digest(codec / "all/capacity.csv")
        != digest(Path("reports/external_8b_capacity.csv"))
        or not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
    ):
        raise ValueError("Wrong cohort or output")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "external_8b_capacity",
                    "assignment_envelope",
                    "measure_external_fronts",
                    "score_stitch_program",
                    "stitch_topology",
                )
            ),
            "codec": digest(codec / "all/done.json"),
            "metrics": digest(Path("sewable/eval/metrics.py")),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    pilot = None if first else read(out / "first/done.json")
    for i, c in enumerate(cases[: N if first else N * SAMPLE], 1):
        name = f"case_{i:03d}.json"
        base = checked(grade, gf, i)
        prev = checked(codec, cf["files"], i)
        if prev["reference"] != gf[name] or pf[name] != base["blind"]:
            raise ValueError("Archive mismatch")
        if pilot and i <= N:
            row = checked(out, pilot["files"], i)
        else:
            g, h, err = reference(c)
            if h != base["input"] or err:
                raise ValueError("Changed reference")
            q = parse_output(geometry_text(g), "geometry")[0]
            p, status, _ = draw(checked(pred, pf, i), "separate")
            if status != "ok":
                raise ValueError("Previously valid external prediction changed")
            row = {
                "source": stamp,
                "rank": i,
                "family": c["family"],
                "codec": envelope(q, g, prev["result"]["matched"]),
                "separate": envelope(p, g, base["scores"]["separate"]["matched"]),
            }
            record_json(out / name, row)
        rows.append(row)
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, summarize(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pred", "grade", "codec", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
