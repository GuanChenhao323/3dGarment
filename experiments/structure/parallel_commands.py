"""Transplant commands between independent generated drafts before inspecting any target."""

import argparse
import json
from pathlib import Path

import paired8_transfer as src
from compare_visible_repairs import pair
from fit_stitch_address_table import addresses
from paired_program_peers import solve
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_supervision as store
from sewable.gen.stitch_program import compact

STUDY = "parallel_commands"
SPEC = Path("docs/parallel-commands.md")
MODES = ("transfer", "placebo")


def unwrap(item, key):
    v = item["variants"]
    row = v[key]
    return v[row["owner"]] if "owner" in row else row


def indexed(text, ops):
    g = json.loads(text)
    keys = {
        pair(a, b): x[1][0]
        for (a, b, _), x in zip(g["stitches"], addresses(g), strict=True)
    }
    idx = {keys[pair(*op[1:3])]: op for op in ops}
    if len(idx) != len(keys) or len(idx) != len(ops):
        raise ValueError("Incomplete command sequence")
    return idx


def transplant(base, donor):
    ops = []
    changed = 0
    for key, b in base.items():
        x = donor.get(key, b)
        if x[0] == b[0] == "seam_equal":
            x = b
        if pair(*x[1:3]) != pair(*b[1:3]):
            raise ValueError("Changed pair")
        changed += int(compact(x) != compact(b))
        ops.append(x)
    return ops, changed


def project(texts, draw):
    g = draw["geometry"]
    d = draw["program"]
    if "invalid" in g:
        return None
    t = texts["geometry"]
    raw = unwrap(g, "procedure")
    base = indexed(t, raw["operations"])
    valid = "invalid" not in d and "operations" in unwrap(d, "emitted")
    result = {"valid": int(valid), "count": len(base), "arms": {}}
    memo = {compact(raw["operations"]): "original"}
    for name, policy in zip(MODES, ("emitted", "procedure"), strict=True):
        donor = (
            indexed(texts["program"], unwrap(d, policy)["operations"]) if valid else {}
        )
        ops, n = transplant(base, donor)
        overlap = len(base.keys() & donor.keys())
        if overlap != result.setdefault("overlap", overlap):
            raise ValueError("Unpaired controls")
        h = compact(ops)
        if h in memo:
            v = {"reuse": memo[h]}
        else:
            p = src.parse_output(t, "geometry")[0]
            v = solve(p, ops)
            memo[h] = name
        result["arms"][name] = {"changed": n, "solution": v}
    return result


def run(root, val, adr, full, published):
    data = val.parent / "paired"
    path = adr / "inputs/generated"
    script, h = src.SOURCES["draw8"]
    meta, files = src.inputs(path, "all", script)
    cases, texts, source = src.answers(data, val, False)
    if not (
        digest(path / "all/done.json") == h
        and meta["paired"] == digest(data / "paired.json")
        and read(path / "all_source.json") == {"source": source}
        and digest(path / "all_source.json") == files["all_source.json"]
    ):
        raise ValueError("Unsealed draft")
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "archives": {},
        "draw": h,
        "source": source,
        "helpers": signature(
            (
                "paired8_transfer",
                "project_stitch_addresses",
                "fit_stitch_address_table",
                "paired_program_peers",
                "solve_local_seam_graph",
                "score_stitch_program",
                "compare_visible_repairs",
            )
        ),
    }

    def process(i, items, sig):
        a = src.archive(path, files, i)
        if a["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Design drift")
        return {
            "draw": files[f"case_{i:03d}.json"],
            "result": project({k: v[i - 1] for k, v in texts.items()}, a["drawings"]),
        }

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
