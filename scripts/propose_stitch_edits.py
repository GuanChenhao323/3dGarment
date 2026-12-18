"""Blind edits to generated stitch sets from address support, length reach and a second generator."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from exempt_seams import DRAW, VALID, archive
from fit_stitch_address_table import addresses, load
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from project_stitch_addresses import ARMS, answers
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from seam_reach import bound, locked

from sewable.gen.stitch_program import compact

SPEC = Path("docs/stitch-source.md")
COMMON = ("veto", "named", "interval", "sized", "peer", "intersection")


def policies(arm):
    return (*COMMON, "emitted") if arm == "program" else COMMON


def propose(host, other, arm):
    old = host["links"]
    named = host["named"]
    blocked = host["blocked"]
    transfer = other is not None and all(
        host["sizes"].get(p) == other["sizes"][p]
        for link in other["links"]
        for p, i in link
    )
    peer = other["links"] if transfer else old
    out = {
        "veto": old - (named & blocked),
        "named": old - named,
        "interval": old - blocked,
        "sized": old - (host["sized"] & blocked),
        "peer": peer,
        "intersection": peer & old,
    }
    if arm == "program":
        out["emitted"] = old - (host["emitted"] & named)
    return {
        "transfer": int(transfer),
        "original": sorted(old),
        "proposals": {k: sorted(s) for k, s in out.items()},
    }


def drawing(text, arm, item, tables):
    try:
        p, emitted, _ = parse_output(text, arm)
    except ERRORS as e:
        if item != {"invalid": str(e)}:
            raise ValueError("Changed rejection") from e
        return None
    obj = json.loads(text)
    unsupported = [set(), set()]
    links = set()
    for (u, v, _), (_, keys, _, _) in zip(obj["stitches"], addresses(obj), strict=True):
        k = pair(u, v)
        links.add(k)
        for j in range(2):
            if keys[j] not in tables[j]:
                unsupported[j].add(k)
    if links != {pair(s.a, s.b) for s in p.stitches}:
        raise ValueError("Invalid stitches")
    pins = locked(p)

    def impossible(ops):
        if [pair(*x[1:3]) for x in ops] != sorted(links):
            raise ValueError("Wrong addresses")
        return {pair(*x[1:3]) for x in ops if bound(p, x, pins) > 3.00001}

    procedure = archive(item["variants"], "procedure")["operations"]
    return {
        "sizes": {k: len(v.edges) for k, v in p.panels.items()},
        "links": links,
        "named": unsupported[1],
        "sized": unsupported[0],
        "blocked": impossible(procedure),
        "emitted": impossible(emitted) if arm == "program" else set(),
    }


def run(root, data, validation, draw, fit, first):
    private(root)
    dm, df = inputs(draw, "all", "project_stitch_addresses")
    cases, texts, h = answers(data, validation, False)
    tables = load(data, fit, "all")
    if (
        digest(draw / "all/done.json") != DRAW
        or h != VALID
        or dm["fit"] != digest(fit / "all/done.json")
        or dm["calibration"]
        or dm["paired"] != digest(data / "paired.json")
        or dm["codec"] != digest(Path("sewable/gen/stitch_program.py"))
    ):
        raise ValueError("Archive mismatch")
    out = root / "stitch_candidates"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "code_name": Path(__file__).name,
            "spec": digest(SPEC),
            "draw": DRAW,
            "valid": VALID,
            "fit": dm["fit"],
            "helpers": {
                **dm["helpers"],
                **signature(
                    (
                        "project_stitch_addresses",
                        "exempt_seams",
                        "seam_reach",
                        "score_stitch_program",
                        "direct_gather_mode",
                        "compare_vertex_transfer",
                        "fit_stitch_address_table",
                        "compare_visible_repairs",
                    )
                ),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        _, prev = inputs(out, "first", Path(__file__).stem)
    files = {}
    for i in range(1, 9 if first else 501):
        d = checked(draw, df, i)
        if cases[i - 1]["design_id"] != d["design"]:
            raise ValueError("Wrong case")
        designs = [drawing(texts[a][i - 1], a, d["drawings"][a], tables) for a in ARMS]
        arms = {
            a: propose(p, designs[1 - j], a) if p is not None else None
            for j, (a, p) in enumerate(zip(ARMS, designs, strict=True))
        }
        name = f"case_{i:03d}.json"
        r = {
            "source": stamp,
            "rank": i,
            "input": df[name],
            "arms": json.loads(compact(arms)),
        }
        if not first and i <= 8 and checked(out, prev, i) != r:
            raise ValueError("Pilot drift")
        record_json(out / name, r)
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "validation", "draw", "fit"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
