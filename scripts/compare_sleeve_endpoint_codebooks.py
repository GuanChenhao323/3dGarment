"""With eight archive messages, compare cell midpoints to equally spaced endpoint-inclusive reconstructions."""

import argparse
import itertools
import json
from bisect import bisect_right
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from archived_sleeve_ratio import bounds, decode, joins, measured_code
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from resolve_plain_sleeve_reach import table
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import passes_cut
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode


def decision(arch, lengths, endpoint):
    if endpoint:
        levels = [1 + i / 35 for i in range(8)]
        edges = [
            1,
            *[(l + r) / 2 for l, r in itertools.pairwise(levels)],
            1.2,
        ]
    else:
        edges = bounds(3)
        levels = [(l + r) / 2 for l, r in itertools.pairwise(edges)]
    code = min(7, bisect_right(edges, arch) - 1)
    return code, None if decode(edges, code, lengths) is None else levels[code]


def tolerance_grid(torso_mm):
    # The largest target arc has length 1.1 * torso_mm * q after the edit.
    radius = 3 / (1.1 * torso_mm)
    inset = min(0.2 / 16, max(0.0, 0.1 - 7 * radius))
    levels = [1 + inset + i * (0.2 - 2 * inset) / 7 for i in range(8)]
    edges = [1.0, *[(x + y) / 2 for x, y in itertools.pairwise(levels)], 1.2]
    return edges, levels


def run(a):
    reg = a.study / ("registration.json" if a.official else "protocol.json")
    data = read(reg)["cases"]
    roster = (
        [("official", n, c) for n, c in enumerate(data, 1)]
        if a.official
        else [(c["block"], c["rank"], c) for c in data.values()]
    )
    views = (
        ("released", "native_intact", "excess", "equalized")
        if a.official
        else ("archived", "redraft", "received", "equalized")
    )
    ref = {(r["block"], int(r["rank"]), r["view"]): r for r in table(a.replay)}
    if len(roster) != (24 if a.official else 43) or len(ref) != 4 * len(roster):
        raise ValueError("Wrong cohort")
    rules = (
        ("midpoint", "endpoints", "length_conditioned")
        if a.length_conditioned
        else ("midpoint", "endpoints")
    )
    if a.five_bits:
        rules = ("midpoint", "uniform5", "reserved5", "measured")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "study": digest(reg),
            "replay": digest(a.replay),
            "code": digest(Path(__file__)),
            "width": {
                "midpoint": 8,
                "uniform5": 32,
                "reserved5": 32,
                "measured": "continuous",
            }
            if a.five_bits
            else 8,
            "archiver": digest(Path(__file__).with_name("archived_sleeve_ratio.py")),
            "rules": list(rules),
            "endpoints": [1.0, 1.2],
        },
    )
    sig = digest(a.out / "protocol.json")
    allrows = []
    for b, n, c in roster:
        dest = a.out / f"{b}_{n}.json"
        if not dest.exists():
            gid = c["gid"]
            folder = a.dataset.joinpath(*gid.split("__"))
            sid = folder.name
            src = folder / (sid + "_specification.json")
            design = folder / (sid + "_design_params.yaml")
            if a.official and (
                digest(src) != c["spec"] or digest(design) != c["design"]
            ):
                raise ValueError("Registered input changed")
            target = load_garmentcode(read(src))
            archive = ratio(canonical(target))
            _, original_joins = joins(target)
            source_torso = max(
                target.edge(t).length() for _, t in original_joins.values()
            )
            source_arcs = [
                (target.edge(s).length(), target.edge(t).length())
                for s, t in original_joins.values()
            ]
            source_edges, _ = tolerance_grid(source_torso)
            source_code = min(7, bisect_right(source_edges, archive) - 1)
            truth = yaml.safe_load(design.read_text())["design"]["sleeve"][
                "connect_ruffle"
            ]["v"]
            future = load_garmentcode(native_spec(gid, folder, truth * 1.1))
            arm = (
                10
                * yaml.safe_load(
                    (folder / (sid + "_body_measurements.yaml")).read_text()
                )["body"]["arm_length"]
            )
            rows = []
            for view, factor in zip(views, ("release", None, 1.2, 1.0), strict=True):
                with TemporaryDirectory(dir=a.out) as td:
                    w = Path(td)
                    inc = src
                    if factor != "release":
                        inc = w / "incoming.json"
                        inc.write_text(json.dumps(native_spec(gid, folder, factor)))
                    pat = load_garmentcode(read(inc))
                    _, roles = joins(pat)
                    lengths = [
                        (pat.edge(s).length(), pat.edge(t).length())
                        for s, t in roles.values()
                    ]
                    cache = {}
                    receiver_torso = max(t for _, t in lengths)
                    for rule in rules:
                        if rule in ("uniform5", "reserved5"):
                            edges = bounds(5, reserve_plain=rule == "reserved5")
                            code = measured_code(edges, archive, source_arcs)
                            if decode(edges, code, source_arcs) is None:
                                q = decode(edges, code, lengths)
                            else:
                                code, q = -2, None
                        elif rule == "measured":
                            code = -1
                            q = decode([archive, archive], 0, lengths)
                        elif rule == "length_conditioned":
                            edges, levels = tolerance_grid(receiver_torso)
                            code = source_code
                            q = (
                                None
                                if decode(edges, code, lengths) is None
                                else levels[code]
                            )
                        else:
                            code, q = decision(archive, lengths, rule == "endpoints")
                        if q not in cache:
                            cut = inc
                            if q is not None:
                                cut = w / (rule + "_cut.json")
                                edit_file(
                                    inc, cut, arm, q, absolute=True, program_bounds=True
                                )
                            nxt = w / (rule + "_next.json")
                            edit_file(cut, nxt, arm, 1.1)
                            cache[q] = (
                                passes_cut(read(cut), target),
                                passes_cut(read(nxt), future),
                            )
                        first, second = cache[q]
                        if rule == "midpoint":
                            frozen = ref[b, n, view]
                            if (code, q, first, second) != (
                                int(frozen["symbol"]),
                                float(frozen["choice"]) if frozen["choice"] else None,
                                int(frozen["repair"]),
                                int(frozen["edit"]),
                            ):
                                raise ValueError("Frozen midpoint replay mismatch")
                        rows.append(
                            {
                                "block": b,
                                "rank": n,
                                "view": view,
                                "rule": rule,
                                "code": code,
                                "action_q": q,
                                "source_torso_mm": source_torso,
                                "receiver_torso_mm": receiver_torso,
                                "kept": int(q is None),
                                "repair": first,
                                "edit": second,
                                "joint": first * second,
                            }
                        )
            record_json(dest, {"protocol": sig, "rows": rows})
        value = read(dest)
        if value["protocol"] != sig or len(value["rows"]) != 4 * len(rules):
            raise ValueError("Different cached study")
        allrows.extend(value["rows"])
    save(a.out / "scores.csv", allrows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "study", "replay", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--official", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--length-conditioned", action="store_true")
    mode.add_argument("--five-bits", action="store_true")
    run(p.parse_args())
