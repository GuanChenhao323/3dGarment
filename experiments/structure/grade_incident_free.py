"""Grade name-free readers on archived independent 8B predictions."""

import argparse
import json
from pathlib import Path

from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_rooted_reader import FIELDS, PRED
from paired8_transfer import load_sources, reference
from predict_stitch_program import digest, read
from project_agreed_values import get
from score_rule_recovery import expected, score

from experiments.structure import incident_free as draw

STUDY = "incident_free_grade"
ROOTED = "a7da33026a7281ad5784ec3a4654545b4b8444504a89614f6d703bf124cf8e24"
FLAGS = "eb6f78c6ec387762bc54d179985cefb366da083294766c16cb4e55f0fbcec2d0"
TOTAL = (*FIELDS, "complete", "full_side", "full_rule")
METHODS = ("named", "root", "pair", "incident")


def evaluate(i, items, sig, source, texts, ref, rp, rg):
    pred, flags = items
    d, g, h = source(i)
    ro, old = rp(i), rg(i)
    if not (
        pred["drawing"] == h["draw8"] == ro["input"]
        and old["unseen"] == flags["unseen"]
        and i == pred["rank"] == flags["rank"] == ro["rank"] == old["rank"]
    ):
        raise ValueError("Different case order")
    labels = expected(*reference(ref))
    result = {k: flags[k] for k in ("group", "unseen", "novel")}
    for a in draw.ARMS:
        methods = METHODS + (("emitted",) if a == "program" else ())
        proposals = pred["outputs"][a]
        failed = proposals is None
        item = d["drawings"][a]
        previous = g["results"][a + "_procedure"]
        if failed != bool(previous["generation_rejected"]) or failed != (
            ro["readers"][a] is None
        ):
            raise ValueError("Changed rejection")
        links = [] if failed else g["proof"][a]["initial"]
        seams = [] if failed else json.loads(texts[a][i - 1])["stitches"]
        data = {}
        for m in methods:
            rejected = False
            if failed:
                ops = []
            elif m == "root":
                ops = ro["readers"][a]["root"]["ops"]
            elif m == "named":
                ops = get(item, "procedure")["operations"]
            elif m == "emitted":
                rejected = bool(g["results"]["program_emitted"]["relation_rejected"])
                ops = [] if rejected else get(item, m)["operations"]
            else:
                ops = proposals[m]
            if not rejected and len(ops) != len(seams):
                raise ValueError("Missing instructions")
            z = score(labels, seams, ops, links)
            v = z["all"]
            if (
                v["match"] != previous["matched"]
                or v["complete"] != previous["complete"]
            ):
                raise ValueError("Different stitch assignment")
            if m in ("root", "named") and any(
                v[k] != x for k, x in old[a][m]["all"].items()
            ):
                raise ValueError("Control does not reproduce")
            if m == "emitted" and not rejected and not failed:
                prior = g["results"]["program_emitted"]
                if any(
                    prior[k] != v[j]
                    for k, j in (
                        ("kind", "kind"),
                        ("side", "side"),
                        ("correct", "three"),
                        ("full_rule", "full_rule"),
                    )
                ):
                    raise ValueError("Emitted control changed")
            data[m] = {
                **{k: v[k] for k in TOTAL},
                "rejected": int(failed),
                "missing_ops": int(rejected),
                "no_match": int(not failed and not v["match"]),
                **{k: z[k]["three"] for k in ("seam_equal", "ease", "gather")},
            }
        result[a] = data
    return result


def tables(rows):
    totals = {}
    paired = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Changed cohort")
        for a in draw.ARMS:
            for m in sub[0][a]:
                totals[group, a, m] = {
                    "group": group,
                    "arm": a,
                    "method": m,
                    "n": n,
                    **{k: sum(r[a][m][k] for r in sub) for k in sub[0][a][m]},
                }
            keys = [
                (m, c, k)
                for m in ("pair", "incident")
                for c in sub[0][a]
                if c in ("root", "named", "emitted")
                for k in ("full_side", "full_rule", "side", "three")
            ]
            v = [[r[a][m][k] - r[a][c][k] for m, c, k in keys] for r in sub]
            stats = cluster([r["group"] for r in sub], v)
            for (m, c, k), vals, t in zip(
                keys, zip(*v, strict=True), stats, strict=True
            ):
                paired.append(
                    {
                        "group": group,
                        "arm": a,
                        "method": m,
                        "control": c,
                        "metric": k,
                        "up": sum(x > 0 for x in vals),
                        "down": sum(x < 0 for x in vals),
                        **{
                            j: t[j] for j in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    gate = []
    for a, joint in (("geometry", 63), ("program", 58)):
        b, c, r = [totals["all", a, m] for m in ("pair", "named", "root")]
        margin = b["full_rule"] - joint
        full = b["full_rule"] - c["full_rule"]
        side = b["side"] - r["side"]
        gate.append(
            {
                "arm": a,
                "margin": margin,
                "full": full,
                "side": side,
                "expand": int(margin > 0 and min(full, side) >= 0),
            }
        )
    return {
        "incident_free_" + k + ".csv": v
        for k, v in (
            ("scores", list(totals.values())),
            ("pairs", paired),
            ("gate", gate),
        )
    }


def run(root, val, adr, refs, receipt, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    hashes, source, _, _, texts, pop = load_sources(val, adr, refs)
    if not (
        cfg["code"] == digest(Path(draw.__file__))
        and cfg["spec"] == digest(draw.SPEC)
        and cfg["archive"] == hashes["draw8"]
    ):
        raise ValueError("Changed free drawings")

    def reader(name, code, h):
        folder = root / name
        if digest(folder / "all/done.json") != h:
            raise ValueError("Changed rooted archive")
        _, idx = inputs(folder, "all", code)
        return lambda i: checked(folder, idx, i)

    rp = reader("rooted_predictions", "predict_rooted_reader", PRED)
    rg = reader("rooted_grade", "grade_rooted_reader", ROOTED)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "inputs": hashes,
        "refs": digest(refs),
        "rooted": [PRED, ROOTED],
        "archives": {draw.STUDY: receipt, "incident_transfer_grade": FLAGS},
    }
    if full:
        draw.store.old.base.check(root / STUDY, "first")
    draw.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(
            i, items, sig, source, texts, pop[i - 1], rp, rg
        ),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
