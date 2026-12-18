"""Post hoc bridge from fixed-address exclusions to verified garments."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature

FILES = {
    "consensus_projection": "execute_bundle_consensus",
    "consensus_verification": "verify_bundle_consensus",
    "consensus_audit": "audit_bundle_consensus",
    "bundle_consensus": "construct_bundle_consensus",
}
VERIFY = "d4d73042b6b790fd12b708c3674fa87b8f15a9b107977202b41c0113db08d79b"
AUDIT = "e7cf6e6a68e2542f6aeccdf4b596d0fcf1ca1764e19b7d07ec1fc9110d165c1e"


def explain(draw, r, audit, raw):
    s = r["scores"]["final"]
    a, b = s["separate"], s["program"]
    tally = {
        "initial_complete": a["complete"],
        "other_complete": b["complete"],
        "verified": b["verified"],
        "joint": b["joint"],
        "base_verified": a["verified"],
    }
    moved = {k: sum(e[k] for e in audit["entries"]) for k in ("removed", "new")}
    reason = {}
    if a["verified"] and not b["verified"]:
        first, last = [r["proof"][k] for k in ("separate", "program")]
        obj = draw["entries"][draw["owners"]["program"]]["drawing"]["geometry"]
        edges = {pair(*s[:2]): j for j, s in enumerate(obj["stitches"])}
        p = last["initial"]
        bad = {edges[pair(*p["ops"][j][1:3])] for j in last["final"]["over"]}
        changed = {
            j
            for j, (x, y) in enumerate(
                zip(raw["rules"]["separate"], raw["rules"]["program"], strict=True)
            )
            if x != y
        }
        wrong = {
            j
            for j in changed
            if not raw["rules"]["separate"][j]
            and raw["rules"]["program"][j]
            and p["correspondence"][j]["type"] == "ease"
        }
        reason = {
            "same_mapping": int(
                first["initial"]["correspondence"] == p["correspondence"]
            ),
            "both_complete": a["complete"] * b["complete"],
            "still_complete": b["post_complete"],
            "unchanged": int(not b["lost"] and not b["reassigned"]),
            "cut_fail": b["t1_fail"],
            "self_pass": b["self_pass"],
            "t2_fail": 1 - b["t2"],
            "over": len(bad),
            "changed": len(changed),
            "false_gathers_on_ease": len(wrong),
            "same_errors": int(bad == wrong == changed),
            "base_joint": a["joint"],
            "base_full": a["full_rule"],
            "program_full": b["full_rule"],
        }
    return {"counts": tally, "moves": moved, "loss": reason}


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Wrong cohort")
    c = Counter()
    losses = Counter()
    for r in rows:
        v = r["counts"]
        for k, n in r["moves"].items():
            if n:
                c[
                    k,
                    v["initial_complete"],
                    v["other_complete"],
                    v["base_verified"],
                    v["verified"],
                    v["joint"],
                ] += n
        if r["loss"]:
            losses.update(r["loss"])
            losses["designs"] += 1
    return {
        "consensus_bridge.csv": [
            {
                "event": k,
                "complete_base": a,
                "complete_program": b,
                "verified_base": x,
                "verified_program": y,
                "joint_program": j,
                "seams": n,
            }
            for (k, a, b, x, y, j), n in sorted(c.items())
        ],
        "consensus_losses.csv": [{k: losses[k] for k in sorted(losses)}],
    }


def run(root, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m, v, a, _ = [p[0] for p in src.values()]
    if not (
        h["consensus_verification"] == VERIFY
        and h["consensus_audit"] == AUDIT
        and v["sources"]["consensus_projection"] == h["consensus_projection"]
        and m["sources"]["bundle_consensus"]
        == a["sources"]["bundle_consensus"]
        == h["bundle_consensus"]
    ):
        raise ValueError("Input drift")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": {
            **v["helpers"],
            **a["helpers"],
            **signature((*FILES.values(), "compare_visible_repairs")),
        },
    }
    out = root / "consensus_bridge"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different public results")
        print("Verified bridge")
        return
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        d, r, a, b = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if (
            r["input"]["consensus_projection"] != sig["consensus_projection"]
            or not a["input"]["bundle_consensus"]
            == d["input"]["bundle_consensus"]
            == sig["bundle_consensus"]
        ):
            raise ValueError("Different cases")
        rows.append({"rank": i, "input": sig, **explain(d, r, a, b)})
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
