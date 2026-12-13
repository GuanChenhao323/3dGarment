"""Cross-check the training swap, contrastive search, geometry scores and fixed hard cohort."""

import argparse
import csv
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_exposed_vectors import report as shapes
from guide_openings import MODES
from predict_stitch_program import digest, read, record_json
from score_guided_openings import report as paths
from score_live_address import cohorts
from seam_fragments import signature


def tally(rows):
    table = []
    for tag, group in cohorts(rows):
        for m in MODES:
            for metric in ("stitches", "oriented", "exact"):
                seq = [
                    (
                        r["plain"]["mean"][metric],
                        r["plain"]["any"][metric],
                        r[m]["mean"][metric],
                        r[m]["any"][metric],
                    )
                    for r in group
                ]
                table.append(
                    {
                        "support": tag,
                        "method": m,
                        "metric": metric,
                        "n": len(group),
                        "old_selected": sum(a for a, _, _, _ in seq),
                        "new_selected": sum(c for _, _, c, _ in seq),
                        "gain_inside": sum(c and b and not a for a, b, c, _ in seq),
                        "gain_outside": sum(c and not b for _, b, c, _ in seq),
                        "loss": sum(a and not c for a, _, c, _ in seq),
                        "any_union": sum(b or d for _, b, _, d in seq),
                        "any_new": sum(d and not b for _, b, _, d in seq),
                    }
                )
    return table


def replay(root, tables):
    for k, table in tables.items():
        with (root / "all" / k).open() as f:
            if list(csv.DictReader(f)) != [
                {key: str(v) for key, v in r.items()} for r in table
            ]:
                raise ValueError(k)


def run(plans, train, prior, guide, structure, draw, grade, beam, audit, hard, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    a, b = read(plans / "done.json"), read(train / "done.json")
    config = read(train / "protocol.json")
    hist = read(prior / "done.json")["history"]
    if (
        config["small"]
        or config["exposure"] != digest(plans / "done.json")
        or config["prior"] != digest(prior / "done.json")
        or b["weights"] != digest(train / "free.pt")
        or a["plans"] != digest(plans / "plans.json")
        or b["source"] != digest(train / "protocol.json")
        or a["source"] != digest(plans / "protocol.json")
        or len(hist) != 18
    ):
        raise ValueError("Wrong weights")
    for j, (old, new) in enumerate(zip(hist, b["history"], strict=True)):
        if (
            new["steps"] != old["steps"]
            or new["seams"] != 301662
            or (j < 6 and new["loss"] != old["loss"]["free"])
            or new["vertices"] != (0 if j < 6 else a["counts"]["vertices"])
        ):
            raise ValueError("Wrong exposure")
    seq = read(plans / "plans.json")
    counts = {
        "panels": sum(v["panels"] for v in seq),
        "exact": sum(v["exact"] for v in seq),
        "valid": sum(bool(v["actions"]) for v in seq),
        "exposed": sum(bool(v["keep"]) for v in seq),
        "vertices": sum(v["vertices"] for v in seq),
        "replaced": sum(len(v["keep"]) for v in seq),
    }
    if (
        counts != a["counts"]
        or a["counts"] != b["counts"]
        or [r["i"] for r in seq] != list(range(10000))
    ):
        raise ValueError("Missing train images")
    sources = [
        (guide, "guide_openings"),
        (structure, "score_guided_openings"),
        (draw, "draw_exposed_vectors"),
        (grade, "grade_exposed_vectors"),
        (beam, "audit_unseen_beams"),
        (audit, "audit_exposed_paths"),
        (hard, "evaluate_open_guidance"),
    ]
    meta, files = zip(*(inputs(z, "all", m) for z, m in sources), strict=True)
    if not all(meta[k]["fit"] == digest(train / "done.json") for k in (2, 5, 6)):
        raise ValueError("Mixed fits")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                tuple(m for _, m in sources)
                + ("train_exposed_vectors", "expose_panel_context")
            ),
            "sources": [digest(z / "all/done.json") for z, _ in sources],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    geom = []
    sealed = {}
    for i in range(1, 501):
        f = out / f"case_{i:03d}.json"
        refs = [h.get(f.name) for h in files]
        p, s, d, g = [
            checked(z, h, i) for (z, _), h in zip(sources[:4], files[:4], strict=True)
        ]
        if not (
            s["input"] == refs[0]
            and g["input"] == refs[2]
            and p["input"] == d["input"]
            and all(s[k] == g[k] for k in ("population", "novel", "unseen"))
        ):
            raise ValueError("Mixed inputs")
        eligible = bool(s["unseen"] and s["population"] == "other")
        if any((v is not None) != eligible for v in refs[4:]):
            raise ValueError("Wrong hard cases")
        if eligible:
            h, e, l = [
                checked(z, h, i)
                for (z, _), h in zip(sources[4:], files[4:], strict=True)
            ]
            if not (
                h["input"][0] == d["input"]
                and e["input"] == refs[4]
                and l["pred"] == refs[0]
                and l["path"] == refs[1]
            ):
                raise ValueError("Candidate drift")
            for k in ("teacher", "exposed"):
                q = l["scores"][k]
                if (
                    q["valid"] != s["open"]["mean"]["valid"]
                    or q["complete"] > s["open"]["mean"]["stitches"]
                ):
                    raise ValueError("Wrong coverage")
        del g["proof"]
        rows.append(s)
        geom.append(g)
        record_json(f, {"rank": i, "source": stamp, "files": refs})
        sealed[f.name] = digest(f)
    replay(structure, paths(rows))
    replay(grade, shapes(geom))
    finish(
        out,
        "all",
        sealed,
        {
            "coverage.csv": tally(rows),
            "training.csv": [{"support": "train", "n": 10000, **counts}],
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "plans",
        "train",
        "prior",
        "guide",
        "structure",
        "draw",
        "grade",
        "beam",
        "audit",
        "hard",
        "out",
    ):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
