"""Ordered program availability at fixed training-only command budgets."""

import argparse
import json
from pathlib import Path

from audit_bundle_counts import vocabulary
from audit_contour_support import obtainable
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from dictionary_support import test_support
from draw_port_stream import checked
from fit_compact_commands import PLAN, POLICIES, WIDTHS
from grade_cover_votes import STRATA
from marginal_draw import seal
from ordered_dictionary import Library
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from read_bundle_roles import emit
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_panel_rebalance import ORIGINAL

from sewable.gen.stitch_program import compact

PARENT = "a8230c7a3b444a24f96ab38044b7bdfed8f1b2420f0f51184885306d8d206634"
LOCK = "442d3571b15c0f5070524b026836fb690ee40777f66e99b82e1199adf1761a6a"


class Menu:
    def __init__(self, entry, row):
        self.items = []
        types, med, _ = entry
        if row["logs"][0] != med or row["indices"][0] != -1:
            raise ValueError("Wrong first choice")
        for idx, logs in zip(row["indices"], row["logs"], strict=True):
            values = [
                emit((c - 2 if c > 4 else c, t), 0)[2] if c else None
                for c, t in zip(types, logs, strict=True)
            ]
            self.items.append((idx, logs, values))

    def choose(self, req):
        for pos, (idx, logs, values) in enumerate(self.items):
            if all(
                v is None or obtainable(v, r) for v, r in zip(values, req, strict=True)
            ):
                return (4 - pos.bit_length()), {"log": logs, "row": idx, "option": pos}
        return 0, None


def tables(rows, training):
    t = []
    for tag, n in STRATA.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Changed population")
        if not g:
            continue
        for mode in ("exact", "sewn"):
            for lev, w in zip((4, 3, 2, 1), WIDTHS, strict=True):
                a = [int(r["result"][mode]["cover"]["level"] >= lev) for r in g]
                b = [int(r["result"][mode]["popular"]["level"] >= lev) for r in g]
                t.append(
                    {
                        "support": tag,
                        "mode": mode,
                        "width": w,
                        "n": len(g),
                        "unknown": sum(
                            any(r["result"][mode][k]["level"] < 0 for k in POLICIES)
                            for r in g
                        ),
                        "median": sum(r["parent"][mode] == 4 for r in g),
                        "vector": sum(r["parent"][mode] >= 3 for r in g),
                        "cover": sum(a),
                        "popular": sum(b),
                        "gain": sum(x > y for x, y in zip(a, b, strict=True)),
                        "loss": sum(x < y for x, y in zip(a, b, strict=True)),
                    }
                )
    sizes = []
    for j, w in enumerate(WIDTHS):
        amount = {
            k: sum(min(w, len(r[k]["indices"])) for r in training) for k in POLICIES
        }
        if len(set(amount.values())) != 1:
            raise ValueError("Different budgets")
        sizes.append(
            {
                "width": w,
                "classes": len(training),
                "choices": amount["cover"],
                "n": sum(r["n"] for r in training),
                **{k: sum(r[k]["hits"][j] for r in training) for k in POLICIES},
            }
        )
    return {"compact_command_capacity.csv": t, "compact_command_training.csv": sizes}


def run(root, paired, refs, first, published):
    private(root)
    folder = root / "typed_dictionary_numbers"
    parent = root / "typed_vocabulary_limit"
    a, idx = inputs(folder, "all", "audit_dictionary_numbers")
    b, bx = inputs(parent, "all", "audit_dictionary_limit")
    fit = root / "typed_fit/all/done.json"
    bank = root / "compact_commands.json"
    if not (
        digest(fit) == ORIGINAL
        and digest(folder / "all/done.json") == PARENT
        and digest(parent / "all/done.json") == a["sources"][0]
        and digest(bank) == LOCK
        and digest(refs) == b["refs"]
        and digest(paired / "paired.json") == b["paired"]
    ):
        raise ValueError("Source drift")
    m = read(fit)
    lib = Library(Decoder(*vocabulary(m)), m["bank"])
    menu = read(bank)
    if (
        menu["code"] != digest(Path(__file__).with_name("fit_compact_commands.py"))
        or menu["helpers"] != signature(menu["helpers"])
        or menu["plan"] != digest(PLAN)
    ):
        raise ValueError("Menu drift")
    train = menu["rows"]
    options = {
        k: {
            (r["col"], r["class"]): Menu(m["bank"][r["col"]][r["class"]], r[k])
            for r in train
        }
        for k in POLICIES
    }
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(PLAN),
        "sources": [PARENT, LOCK],
        "helpers": {
            **a["helpers"],
            **menu["helpers"],
            **signature(
                (
                    "audit_dictionary_numbers",
                    "fit_compact_commands",
                    "audit_contour_support",
                )
            ),
        },
    }
    ref = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        old = checked(folder, idx, i)
        if old["input"] != bx[name]:
            raise ValueError("Unpaired input")
        r = ref[i - 1]
        graph = structure(json.loads(r["geometry_text"]))
        tgt = annotated(graph, truth=expected(*reference(r)))
        truth = rings(tgt, False), rings(tgt, True)
        result = {}
        previous = {}
        for mode in ("exact", "sewn"):
            z = previous[mode] = old["result"][mode]["level"]
            if z < 0:
                raise ValueError("Unknown parent")
            result[mode] = {
                k: test_support(lib, tgt, truth, mode, opt)
                if z == 3
                else {"level": 4 if z == 4 else 0}
                for k, opt in options.items()
            }
        for k in POLICIES:
            left, right = [result[mode][k]["level"] for mode in ("exact", "sewn")]
            if min(left, right) >= 0 and left > right:
                raise ValueError("Non-nested coverage")
        rows.append(
            json.loads(
                compact(
                    {
                        "rank": i,
                        "input": idx[name],
                        **{k: old[k] for k in STRATA if k != "all"},
                        "parent": previous,
                        "result": result,
                    }
                )
            )
        )
        if first or i % 50 == 0:
            print("checked", i, flush=True)
    out = root / "compact_command_grade"
    t = tables(rows, train)
    if not published:
        seal(out, stamp, rows, first, t)
    part = "first" if first else "all"
    meta, fs = inputs(out, part, Path(__file__).stem)
    if meta != stamp or any(
        checked(out, fs, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Audit drift")
    for k, v in t.items():
        path = out / part / k
        if (
            render(v) != path.read_bytes()
            or published
            and path.read_bytes() != (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Table drift")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    flag = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        flag.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
