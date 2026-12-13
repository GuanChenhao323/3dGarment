"""Check model files, paired outputs and the failure stages on prior-complete drawings."""

import argparse
import math
from pathlib import Path

from audit_context_results import replay
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_signed_feed import NAMES, report
from predict_stitch_program import digest, read, record_json
from score_live_address import cohorts
from seam_fragments import signature
from train_signed_feed import MODES, helpers


def training(train):
    cfg = read(train / "protocol.json")
    done = read(train / "done.json")
    if (
        cfg["small"]
        or cfg["code"] != digest(Path(__file__).with_name("train_signed_feed.py"))
        or cfg["helpers"] != helpers()
        or done["source"] != digest(train / "protocol.json")
        or len(cfg["orders"]) != 18
        or len(set(cfg["orders"])) != 18
    ):
        raise ValueError("Training protocol")
    table = []
    for m in MODES:
        model = done["models"][m]
        if (
            model["weights"] != digest(train / (m + ".pt"))
            or len(model["history"]) != 18
        ):
            raise ValueError("Fit mismatch")
        for i, h in enumerate(model["history"]):
            if (
                h["epoch"] != i + 1
                or h["steps"] != 313
                or h["seams"] != 301662
                or h["gathers"] != (56552 if m == "measured" else 55096)
                or not all(math.isfinite(x) for x in h["loss"])
            ):
                raise ValueError("Training counts")
            table.append(
                {
                    "support": "train",
                    "n": 10000,
                    "method": m,
                    **{k: v for k, v in h.items() if k != "loss"},
                    **{
                        k: round(x * 1e6)
                        for k, x in zip(
                            ("role", "magnitude", "ordered"), h["loss"], strict=True
                        )
                    },
                }
            )
    return table


def stages(rows):
    table = []
    groups = [("plain", t, g) for t, g in cohorts(rows)]
    groups.append(("open", "unseen_other", [r for r in rows if "open" in r["scores"]]))
    for key, tag, g in groups:
        keep = [r["scores"][key] for r in g if r["scores"][key]["prior"]["complete"]]
        for m in NAMES:
            seq = [s[m] for s in keep]
            roles = [
                z for z in seq if not (z["fp"] or z["fn"]) and z["tp"] == z["donor"]
            ]
            usable = [z for z in roles if z["useful"] == z["tp"]]
            base = [s["prior"] for s in keep]
            table.append(
                {
                    "support": tag,
                    "policy": key,
                    "method": m,
                    "n": len(g),
                    "eligible": len(seq),
                    "reference_gather": sum(z["tp"] + z["fn"] for z in seq),
                    "missed": sum(z["fn"] for z in seq),
                    "extra": sum(z["fp"] for z in seq),
                    "reversed": sum(z["tp"] - z["donor"] for z in seq),
                    "donor_over": sum(z["donor"] - z["useful"] for z in seq),
                    "role_ok": len(roles),
                    "gather_ok": len(usable),
                    "all_pinned_ok": sum(z["pinned_over"] == 0 for z in usable),
                    "retained_complete": sum(z["complete"] for z in seq),
                    "verified": sum(z["verified"] for z in seq),
                    "gained": sum(
                        z["verified"] and not b["verified"]
                        for z, b in zip(seq, base, strict=True)
                    ),
                    "lost": sum(
                        b["verified"] and not z["verified"]
                        for z, b in zip(seq, base, strict=True)
                    ),
                }
            )
    return table


def run(train, draw, grade, out):
    fit = training(train)
    dm, df = inputs(draw, "all", "draw_signed_feed")
    gm, gf = inputs(grade, "all", "grade_signed_feed")
    if (
        dm["trained"] != digest(train / "done.json")
        or gm["inputs"][0] != digest(draw / "protocol.json")
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Archive linkage")
    for d, script, h in (
        (draw, "draw_signed_feed", df),
        (grade, "grade_signed_feed", gf),
    ):
        _, pilot = inputs(d, "first", script)
        names = {n for n in pilot if n.startswith("case_")}
        expected = {f"case_{i:03d}.json" for i in range(1, 9)} | set(
            sorted(dm["hard"])[:8]
        )
        if names != expected or any(h[n] != pilot[n] for n in names):
            raise ValueError("Pilot changed")
    rows = []
    for i in range(1, 501):
        d = checked(draw, df, i)
        r = checked(grade, gf, i)
        name = f"case_{i:03d}.json"
        if (
            df[name] != r["input"][0]
            or set(d["paths"]) != set(r["scores"])
            or ("open" in d["paths"]) != (r["unseen"] and r["population"] == "other")
        ):
            raise ValueError("Unpaired")
        for k, b in d["paths"].items():
            ref = r["scores"][k]["prior"]
            for m in NAMES:
                z = r["scores"][k][m]
                entry = b["entries"][b["owners"][m]]
                if (
                    z != r["scores"][k][b["owners"][m]]
                    or (m != "prior" and entry["rules"] != b["pred"][m][0])
                    or z["pinned"] != ref["matched"]
                    or z["nonmodal"] != ref["nonmodal"]
                    or z["tp"] + z["fn"] != ref["tp"] + ref["fn"]
                    or z["predicted"] != z["tp"] + z["fp"] + z["unmatched_called"]
                    or z["pinned_over"]
                    != ref["over"] + z["pinned_harm"] - z["pinned_fix"]
                    or not z["nonmodal_hit"] <= z["useful"] <= z["donor"] <= z["tp"]
                    or not z["nonmodal_hit"] <= z["nonmodal_donor"] <= z["nonmodal"]
                ):
                    raise ValueError("Seam accounting")
        r.pop("proof")
        rows.append(r)
    replay(grade, report(rows))
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_signed_feed",
                    "audit_context_results",
                    "train_signed_feed",
                    "draw_signed_feed",
                )
            ),
            "train": dm["trained"],
            "draw": digest(draw / "all/done.json"),
            "grade": digest(grade / "all/done.json"),
        },
    )
    finish(out, "all", {}, {"fit.csv": fit, "stages.csv": stages(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("train", "draw", "grade", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
