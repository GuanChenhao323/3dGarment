"""Compare one fixed predicted sewing graph with three reference conventions."""

import argparse
import itertools
import json
from pathlib import Path

from audit_native_flip import cache_path
from audit_sewn_order import LEVELS, levels
from check_plan_evidence import render
from check_sewn_map import MENU
from compare_vertex_transfer import inputs
from contour_menu import HASHES
from draw_port_stream import checked
from grade_stronger import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.core.pattern import Pattern, Stitch
from sewable.gen.schema import pattern_to_obj

LOCK = "2471675b509cf9b03732cb9ced974ffb364a6e0147c93cb549d2a9097056c48c"
PLAN = Path("docs/replay-sewn-inventory.md")
SRC = {
    "native_flip_audit": "audit_native_flip",
    "contour_menu": "contour_menu",
    "contour_covariance": "contour_covariance",
}
VIEWS = ("archive", "common", "full")


def restored(sizes, old, changes, extra):
    flip = set(changes)
    if len(changes) != len(flip) or not flip.issubset(range(len(old))):
        raise ValueError("Invalid reversal list")
    shared = [(a, b, f ^ int(i in flip)) for i, (a, b, f) in enumerate(old)]
    full = shared + extra
    contour_key(sizes, full)
    return [(sizes, x) for x in (old, shared, full)]


def added(ref, audit, frozen):
    if not audit["extra"]:
        return []
    file = cache_path(ref["garment_id"])
    if digest(file) != audit["cache"]:
        raise ValueError("Changed source")
    p = Pattern.from_json(read(file))
    for a, b in audit["extra"]:
        x, y = (bool(p.panels[v[0]].meta.get("reversed")) for v in (a, b))
        p.stitches.append(
            Stitch(tuple(a), tuple(b), flip=x != y, flip_source="declared")
        )
    sizes, seams = structure(pattern_to_obj(p))
    old = set(frozen[1])
    extra = [t for t in seams if t not in old]
    if (
        sizes != frozen[0]
        or not old.issubset(seams)
        or len(extra) != len(audit["extra"])
    ):
        raise ValueError("Address drift")
    return extra


def assess(a, m, c, ref):
    frozen = structure(json.loads(ref["geometry_text"]))
    extra = added(ref, a, frozen)
    if (
        a["status"] not in ("close", "moved")
        or len(extra) != a["counts"]["omitted"]
        or len(a["different"]) != a["counts"]["diff"]
    ):
        raise ValueError("Incomplete replay")
    pred = structure(c["drawings"]["no_ease"]["geometry"])
    raw, shared, full = restored(*frozen, a["different"], extra)
    old = levels(pred, raw)
    common = levels(pred, shared) if a["different"] else old
    complete = levels(pred, full) if extra else common
    if any(old[k] != m["funnel"][k] for k in ("incidence", "exact")) or any(
        old[k] != common[k] for k in ("both", "incidence", "sewn_order")
    ):
        raise ValueError("Topology differs from archive")
    tags = m["tags"] + [a["status"]]
    if extra:
        tags.append("omitted")
    if "together" in a["support"]:
        tags.append("together")
    if bool(m["choices"]["vote"]["together"]) != ("together" in tags):
        raise ValueError("Vote drift")
    return {
        "tags": tags,
        "archive": old,
        "common": common,
        "full": complete,
        "extra": len(extra),
        "vote_old": int(not a["counts"].get("old_wrong", 1)),
        "vote_new": int(not a["counts"].get("native_wrong", 1) and not extra),
    }


def paired(a, b):
    return {
        "before": sum(a),
        "after": sum(b),
        "lost": sum(x > y for x, y in zip(a, b, strict=True)),
        "gained": sum(x < y for x, y in zip(a, b, strict=True)),
    }


def tables(rows):
    data = []
    for tag, n in {
        **SUPPORT,
        "close": 371,
        "moved": 129,
        "omitted": 34,
        "together": 94,
    }.items():
        part = [r for r in rows if tag in r["tags"]]
        if len(part) != n:
            raise ValueError("Wrong support")
        info = {
            "support": tag,
            "n": n,
            "affected": sum(bool(r["extra"]) for r in part),
            "added": sum(r["extra"] for r in part),
        }
        for x, y in itertools.pairwise(VIEWS):
            for level in LEVELS[1:]:
                data.append(
                    {
                        **info,
                        "reference": y,
                        "level": level,
                        **paired(*[[r[k][level] for r in part] for k in (x, y)]),
                    }
                )
        if tag == "together":
            data.append(
                {
                    **info,
                    "reference": "combined",
                    "level": "vote_map",
                    **paired(*[[r[k] for r in part] for k in ("vote_old", "vote_new")]),
                }
            )
    return {"replay_sewn_inventory.csv": data}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in SRC.items()}
    h = {k: digest(root / k / "all/done.json") for k in SRC}
    config = inputs(root / "cone_grade", "all", "grade_cone")[0]
    parent = src["native_flip_audit"][0]
    if not (
        list(h.values()) == [LOCK, MENU, HASHES["contour_covariance"]]
        and h["contour_covariance"] == parent["sources"]["contour_covariance"]
        and digest(refs) == config["refs"]
        and digest(paired / "paired.json")
        == config["paired"]
        == src["contour_covariance"][0]["paired"]
        and all(digest(Path(k)) == s for k, s in parent["modules"].items())
    ):
        raise ValueError("Changed parent")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "sources": h,
        "helpers": {
            **parent["helpers"],
            **signature(
                (*SRC.values(), "audit_sewn_order", "stitch_topology", "check_sewn_map")
            ),
        },
    }
    out = root / "replay_sewn_inventory"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        data = tables([checked(out, f, i) for i in range(1, 501)])
        if old != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed report")
        print("Verified inventory sensitivity")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(
            t["input"]["contour_covariance"] != sig["contour_covariance"]
            for t in items[:2]
        ):
            raise ValueError("Mismatched prediction")
        rows.append({"rank": i, "input": sig, **assess(*items, truth[i - 1])})
    seal(out, meta, rows, first, {} if first else tables(rows))
    print(
        "Verified drawings",
        len(rows),
        "with extra seams",
        sum(bool(r["extra"]) for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
