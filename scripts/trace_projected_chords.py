"""Trace the paired garment changes without redefining independent outcomes."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_projected_chords import GRADE, PROJECTION
from grade_redraw import BASE
from marginal_draw import seal
from panel_chord_transfer import METHODS
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from rematch_coupled_images import changes
from seam_fragments import signature

SOURCES = {
    "projected_chord_grade": "grade_projected_chords",
    "single_draft_grade": "grade_single_draft",
    "typed_construction_grade": "grade_typed_construction",
    "panel_source_audit": "audit_panel_sources",
}
AUDIT = "2a217a0c42320873529c4897743a2b00273409b03395934ae9ddfadc8972779a"


def stage(s, proof):
    if not s["valid"]:
        return "invalid"
    initial = proof["initial"]
    final = proof["final"]
    c = changes(initial["correspondence"], final["rematch"]["correspondence"])
    if (
        len(initial["bad"]) - s["fixed"] + s["harmed"] != s["over"]
        or len(final["over"]) != s["over"]
    ):
        raise ValueError("Wrong residual count")
    order = {
        "incomplete": not s["complete"],
        "residual": s["over"] > 0,
        "cut": s["t1_fail"],
        "t2": not s["t2"],
        "rematch": c["same_match"] != s["matched"] or bool(final["rematch"]["bad"]),
    }
    status = next((k for k, v in order.items() if v), "verified")
    if (status == "verified") != bool(s["verified"]):
        raise ValueError("Different verification")
    return status


def describe(v, g, t, a, sig):
    if (
        v["input"]["single_draft_grade"] != sig["single_draft_grade"]
        or g["input"]["typed_construction_grade"] != sig["typed_construction_grade"]
        or a["input"]["project_panel_chords"] != v["input"]["project_panel_chords"]
    ):
        raise ValueError("Wrong proof")
    old = g["proof"]["program"]
    if old.get("owner") == "joint":
        old = t["proof"]["separate"]
    if "initial" not in old:
        raise ValueError("No baseline trace")
    b = v["scores"]["original"]
    prev = stage(b, old)
    proofs = {"original": old}
    result = {}
    for m in METHODS[1:]:
        ev = v["proof"][m]
        if ev and "owner" in ev:
            ev = proofs[ev["owner"]]
        proofs[m] = ev
        s = v["scores"][m]
        end = stage(s, ev)
        stable = 0
        if s["valid"]:
            c = changes(
                old["initial"]["correspondence"], ev["initial"]["correspondence"]
            )
            stable = int(b["matched"] == s["matched"] == c["same_match"])
        result[m] = {
            "before": prev,
            "after": end,
            "same": stable,
            "cut_gain": int(s["t1_fail"] < b["t1_fail"]),
            "cut_loss": int(s["t1_fail"] > b["t1_fail"]),
            "joint_gain": int(s["joint"] > b["joint"]),
            "joint_loss": int(s["joint"] < b["joint"]),
            "complete_gain": int(s["complete"] > b["complete"]),
            "complete_loss": int(s["complete"] < b["complete"]),
            "self": s["self_pass"],
        }
    tags = ["all"]
    if a["stats"]["exposed"]:
        tags.append("spread" if a["stats"]["propagated"] else "direct_only")
    if a["stats"]["shared_solve"]:
        tags.append("duplicate")
    return {"results": result, "tags": tags}


def summarize(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Incomplete archive")
    out = []
    for m in METHODS[1:]:
        for tag, n in (
            ("all", 500),
            ("spread", 203),
            ("direct_only", 113),
            ("duplicate", 47),
        ):
            data = [r["results"][m] for r in rows if tag in r["tags"]]
            if len(data) != n:
                raise ValueError("Missing subset")
            for op in ("gain", "loss", "stay", "miss"):
                pattern = {
                    "gain": (False, True),
                    "loss": (True, False),
                    "stay": (True, True),
                    "miss": (False, False),
                }[op]
                subset = [
                    z
                    for z in data
                    if (z["before"] == "verified", z["after"] == "verified") == pattern
                ]
                if op in ("gain", "loss"):
                    field = "before" if op == "gain" else "after"
                else:
                    field = "after"
                out.append(
                    {
                        "method": m,
                        "subset": tag,
                        "transition": op,
                        "n": len(subset),
                        **{
                            k: sum(z[field] == k for z in subset)
                            for k in (
                                "invalid",
                                "incomplete",
                                "residual",
                                "cut",
                                "t2",
                                "rematch",
                                "verified",
                            )
                        },
                        **{
                            k: sum(z[k] for z in subset)
                            for k in (
                                "same",
                                "cut_gain",
                                "cut_loss",
                                "joint_gain",
                                "joint_loss",
                                "complete_gain",
                                "complete_loss",
                                "self",
                            )
                        },
                    }
                )
    return {"projected_chord_traces.csv": out}


def run(root, first, published):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    g = src["projected_chord_grade"][0]["sources"]
    if not (
        h["panel_source_audit"] == AUDIT
        and g["project_panel_chords"] == PROJECTION
        and h["single_draft_grade"] == g["single_draft_grade"] == GRADE
        and h["typed_construction_grade"] == BASE
    ):
        raise ValueError("Different archives")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": signature(
            (*SOURCES.values(), "rematch_coupled_images", "marginal_draw")
        ),
    }
    out = root / "projected_chord_trace"
    if published:
        meta, idx = inputs(out, "all", Path(__file__).stem)
        t = summarize([checked(out, idx, i) for i in range(1, 501)])
        if meta != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed totals")
        print("Verified transitions")
        return
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append({"rank": i, "input": sig, **describe(*items, sig)})
    seal(out, stamp, rows, first, {} if first else summarize(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
