"""Execute both eligible bundle policies without loading development references."""

import argparse
from pathlib import Path

from audit_amount_selector import PROJECTION
from bundle_neighbors import DRAW, TYPED
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_context_kernel import PRED
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature
from transfer_typed_links import transfer

SOURCES = {
    "context_kernel": "context_kernel",
    "typed_transfer": "transfer_typed_links",
    "number_projection": "apply_amount_selector",
    "draw": "draw_conditional_links",
}
ARMS = ("typed", "position", "frequency", "plan")
PLAN = Path("docs/context-execution.md")


def requests(b, t, p):
    rules = {
        "typed": t["rules"]["typed"],
        "position": p["rules"]["frequency"],
        **{k: b["rules"][k] for k in ("frequency", "plan")},
    }
    if b["rules"]["typed"] != rules["typed"]:
        raise ValueError("Different control")
    cache = {field: {**t[field], **p[field]} for field in ("rules", "solutions")}
    if set(t["rules"]) & set(p["rules"]):
        raise ValueError("Conflicting caches")
    return rules, cache


def run(root, first):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    if list(h.values()) != [PRED, TYPED, PROJECTION, DRAW]:
        raise ValueError("Different archives")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(PLAN),
        "helpers": {
            **src["typed_transfer"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "predict_receiver",
                    "grade_context_kernel",
                    "free_boundary_lengths",
                    "bundle_neighbors",
                    "audit_amount_selector",
                    "run_free_boundary",
                    "marginal_draw",
                )
            ),
        },
    }
    rows = []
    total = 0
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        b, t, p, d = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            b["input"]["typed_transfer"]
            == p["input"]["typed_transfer"]
            == sig["typed_transfer"]
            and b["input"]["draw"]
            == t["input"]["draw"]
            == p["input"]["draw"]
            == sig["draw"]
        ):
            raise ValueError("Changed geometry")
        rules, cache = requests(b, t, p)
        draw = d["drawings"][d["owners"]["joint"]]["free"]["drawing"]
        result = transfer(draw, cache, rules)
        if (
            result["solutions"]["typed"] != t["solutions"]["typed"]
            or result["solutions"]["position"] != p["solutions"]["frequency"]
        ):
            raise ValueError("Different reference-free controls")
        rows.append({"rank": i, "input": sig, **result})
        total += result["computed"]
        if i % 25 == 0:
            print("project", i, total, flush=True)
    seal(root / "context_projected", stamp, rows, first)
    print("new solves", total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
