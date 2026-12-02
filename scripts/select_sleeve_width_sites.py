"""Choose one or two flat sleeve measurements from executable candidate histories."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from certify_sleeve_width_rounding import noise_infimum, rounded
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from probe_program_cap_ambiguity import canonical
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from sleeve_candidate_width import candidate_geodesics
from test_transverse_sleeve_histories import contour_grader
from transfer_sleeve_witnesses import cap_edges

RATIOS = (1.05, 1.075, 1.10, 1.125, 1.15)
SITES = tuple(i / 8 for i in range(1, 8))


def response(specs):
    values = {}
    for task, spec in enumerate(specs):
        cut = load_garmentcode(spec)
        caps = cap_edges(canonical(cut))
        if len(caps) != 4:
            raise ValueError("Different number of received cap edges")
        values.update({(task, k): cut.edge(k).length() for k, _ in caps.values()})
    return values


def score_sites(sites, refs, pairs):
    margins = [
        max(noise_infimum(refs[r][s], refs[t][s], 5) for s in sites) for r, t in pairs
    ]
    return min(margins), sum(v > 0 for v in margins), sum(margins) / len(margins)


def design(a, rank, gid, previous):
    sid = gid.split("__")[-1]
    folder = a.dataset.joinpath(*gid.split("__"))
    outputs, _ = file_functions(a, gid)
    grade = contour_grader(outputs, gid, folder)
    refs = {}
    targets = {}
    with TemporaryDirectory(dir=a.output.parent) as td:
        tmp = Path(td)
        for j, r in enumerate(RATIOS):
            specs = outputs(r)
            targets[r] = response(specs)
            path = tmp / ("candidate_" + str(j) + ".json")
            path.write_text(json.dumps(specs[0]))
            refs[r] = candidate_geodesics(path, tmp / str(j), sid, a.res, SITES)
        if any(v is None for ref in refs.values() for v in ref.values()):
            raise ValueError("Unavailable model-side station")
        pairs = []
        for r, t in combinations(RATIOS, 2):
            if targets[r].keys() != targets[t].keys():
                raise ValueError("Changed cap addresses across coefficient menu")
            if max(abs(v - targets[t][k]) for k, v in targets[r].items()) > 6:
                pairs.append((r, t))
        if not pairs:
            raise ValueError("No incompatible candidate edits on registered garment")
        policies = {}
        for fixed in ((0.25,), (0.25, 0.5)):
            sites = max(
                combinations(SITES, len(fixed)),
                key=lambda z: score_sites(z, refs, pairs),
            )
            policies["fixed" + str(len(fixed))] = fixed
            policies["chosen" + str(len(fixed))] = sites
        for j, r in enumerate(RATIOS):
            parent = (
                a.archive / sid / f"{r:.3f}"
                if r in (1.075, 1.125)
                else a.fields / "targets" / sid / f"{r:.2f}"
            )
            path = parent / (sid + "_specification.json")
            with TemporaryDirectory(dir=tmp) as td2:
                actual = candidate_geodesics(path, Path(td2) / "cut", sid, a.res, SITES)
            if any(
                abs(actual[s] - float(previous[r][k])) > 1e-6
                for s, k in ((0.25, "quarter_mm"), (0.5, "half_mm"))
            ):
                raise ValueError("Flat target widths did not reproduce")
            for policy, sites in policies.items():
                reads = [
                    None if actual[s] is None else rounded(actual[s], 5) for s in sites
                ]
                allowed = [
                    t
                    for t in RATIOS
                    if all(
                        rounded(refs[t][s], 5) == v
                        for s, v in zip(sites, reads, strict=True)
                    )
                ]
                choice = allowed[0] if len(allowed) == 1 else None
                rep, edit = grade(choice, r)
                yield dict(
                    rank=rank,
                    truth=r,
                    policy=policy,
                    sites="|".join(map(str, sites)),
                    readings_mm="|".join(map(str, reads)),
                    compatible="|".join(map(str, allowed)),
                    choice=choice,
                    compatible_count=len(allowed),
                    predicted_conflict_pairs=len(pairs),
                    model_margin_mm=score_sites(sites, refs, pairs)[0],
                    correct=int(choice == r),
                    repair=rep,
                    edit=edit,
                    joint=rep * edit,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "config", "archive", "control", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.fields = a.root / "midpoint_replication/fields"
    a.references = a.root / "references"
    cfg = read(a.archive / "protocol.json")
    a.res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    ids = read(a.fields / "protocol.json")["cases"][:2]
    if cfg["cases"] != ids or cfg["configuration"] != digest(a.config):
        raise ValueError("Different between-grid roster")
    control = table(a.control)
    rows = []
    for i, g in enumerate(ids, 1):
        prev = {float(r["truth"]): r for r in control if int(r["rank"]) == i}
        if set(prev) != set(RATIOS):
            raise ValueError("Different reference menu")
        rows.extend(design(a, i, g, prev))
    if len(rows) != 40:
        raise ValueError("Incomplete flat comparisons")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
