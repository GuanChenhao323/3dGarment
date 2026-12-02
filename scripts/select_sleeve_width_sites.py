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
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from test_released_sleeve_area import mesh_from
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from probe_program_cap_ambiguity import canonical
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from sleeve_candidate_width import candidate_geodesics
from test_transverse_sleeve_histories import contour_grader, draped_marks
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


def drape_adjustments(a, gid, tmp):
    sid = gid.split("__")[-1]
    cfg = read(a.fields / "protocol.json")
    images = a.root / "images/summary.json"
    if cfg["images"] != digest(images):
        raise ValueError("Registered endpoint library changed")
    views = read(images)[gid]["renders"]
    offsets = []
    for arm in ("repair", "keep"):
        parent = a.root / "candidates" / sid / arm
        spec = parent / (sid + "_specification.json")
        cut = load_garmentcode(read(spec))
        mesh = mesh_from(spec, tmp / ("library_" + arm), sid, a.res)
        changes = {s: [] for s in SITES}
        for i in (0, 1):
            meta = read(parent / str(i) / "result.json")
            stamp = dict(
                id=gid, spec_sha256=digest(spec), config_sha256=cfg["config"], repeat=i
            )
            if any(meta["protocol"].get(k) != v for k, v in stamp.items()):
                raise ValueError("Changed endpoint configuration")
            if meta.get("failure"):
                continue
            path = Path(meta["drape"]["final_mesh"])
            if digest(path) != views[arm + str(i)]["mesh"]:
                raise ValueError("Different endpoint surface")
            marks = draped_marks(mesh, cut, path, sid, SITES, True)
            for s, m in marks.items():
                if m["geo_surface"] is not None and m["geo_flat"] is not None:
                    changes[s].append(m["geo_surface"] - m["geo_flat"])
        offsets.append(
            {s: sum(ds) / 2 if len(ds) == 2 else None for s, ds in changes.items()}
        )
    return offsets


def target_observations(a, gid, folder, tmp, previous):
    sid = folder.name
    cfg = read(a.fields / "protocol.json")
    for r in RATIOS:
        has_drapes = r in cfg["ratios"]
        if a.drape_calibration and not has_drapes:
            continue
        if has_drapes:
            parent = a.fields / "targets" / sid / f"{r:.2f}"
            path = parent / (sid + "_specification.json")
            pat = registered_spec(path, native_spec(gid, folder, r))
        elif a.cohort:
            path = tmp / ("native_" + str(r) + ".json")
            pat = native_spec(gid, folder, r)
            path.write_text(json.dumps(pat))
        else:
            parent = a.archive / sid / f"{r:.3f}"
            path = parent / (sid + "_specification.json")
        with TemporaryDirectory(dir=tmp) as work:
            work = Path(work)
            widths = candidate_geodesics(path, work / "flat", sid, a.res, SITES)
            if previous and any(
                abs(widths[s] - float(previous[r][k])) > 1e-6
                for s, k in ((0.25, "quarter_mm"), (0.5, "half_mm"))
            ):
                raise ValueError("Flat target widths did not reproduce")
            yield r, "flat", "", widths
            if not a.cohort or not has_drapes:
                continue
            mesh = mesh_from(path, work / "draped", sid, a.res)
            cut = load_garmentcode(pat)
            for j in (0, 1):
                trial = parent / str(j)
                outcome = read(trial / "result.json")
                if outcome["protocol"] != dict(
                    id=gid,
                    ratio=r,
                    repeat=j,
                    spec=digest(path),
                    config=cfg["config"],
                    texture=cfg["texture"],
                ):
                    raise ValueError("Different original target protocol")
                values = dict.fromkeys(SITES)
                if not outcome.get("failure"):
                    final = Path(outcome["drape"]["final_mesh"])
                    if (
                        not final.resolve().is_relative_to(trial.resolve())
                        or final.name != sid + "_sim.obj"
                    ):
                        raise ValueError("Unexpected original target surface")
                    marks = draped_marks(mesh, cut, final, sid, SITES, True)
                    values = {f: marks[f]["geo_surface"] for f in SITES}
                yield r, "draped", j, values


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
        usable = SITES
        if a.drape_calibration:
            lo, hi = drape_adjustments(a, gid, tmp)
            usable = tuple(s for s in SITES if lo[s] is not None and hi[s] is not None)
            for r, widths in refs.items():
                t = (r - 1.0) / 0.2
                for s in usable:
                    widths[s] += (1 - t) * lo[s] + t * hi[s]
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
                combinations(usable, len(fixed)),
                default=(),
                key=lambda z: score_sites(z, refs, pairs),
            )
            policies["fixed" + str(len(fixed))] = fixed
            policies["chosen" + str(len(fixed))] = sites
        for r, surface, repeat, actual in target_observations(
            a, gid, folder, tmp, previous
        ):
            if a.drape_calibration and surface == "flat":
                continue
            for policy, sites in policies.items():
                reads = [
                    None if actual[s] is None else rounded(actual[s], 5) for s in sites
                ]
                allowed = [
                    t
                    for t in RATIOS
                    if sites
                    and set(sites).issubset(usable)
                    and all(
                        rounded(refs[t][s], 5) == v
                        for s, v in zip(sites, reads, strict=True)
                    )
                ]
                choice = allowed[0] if len(allowed) == 1 else None
                rep, edit = grade(choice, r)
                yield dict(
                    rank=rank,
                    truth=r,
                    surface=surface,
                    repeat=repeat,
                    policy=policy,
                    sites="|".join(map(str, sites)),
                    readings_mm="|".join(map(str, reads)),
                    compatible="|".join(map(str, allowed)),
                    choice=choice,
                    compatible_count=len(allowed),
                    predicted_conflict_pairs=len(pairs),
                    model_margin_mm=(
                        score_sites(sites, refs, pairs)[0]
                        if sites and set(sites).issubset(usable)
                        else None
                    ),
                    correct=int(choice == r),
                    repair=rep,
                    edit=edit,
                    joint=rep * edit,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "config", "archive", "control", "output"):
        p.add_argument(k, type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--original", action="store_const", const="original", dest="cohort"
    )
    group.add_argument(
        "--replication", action="store_const", const="replication", dest="cohort"
    )
    p.add_argument(
        "--drape-calibration",
        action="store_true",
        help="Use the endpoint garment drapes to calibrate the seven site widths",
    )
    a = p.parse_args()
    if a.drape_calibration and not a.cohort:
        p.error("Drape calibration requires an intermediate target cohort")
    a.fields = a.root / "midpoint_replication/fields"
    a.references = a.root / "references"
    cfg = read(a.archive / "protocol.json")
    a.res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    ids = read(a.fields / "protocol.json")["cases"][:2]
    if cfg["cases"] != ids or cfg["configuration"] != digest(a.config):
        raise ValueError("Different between-grid roster")
    if a.cohort:
        if a.cohort == "original":
            a.fields = a.root / "field_interior_replay"
        reg = read(a.fields / "protocol.json")
        if (
            len(set(reg["cases"])) != 4
            or (a.cohort == "original" and set(reg["cases"]) & set(ids))
            or (a.cohort == "replication" and reg["cases"][:2] != ids)
            or reg["config"] != digest(a.config)
            or reg["ratios"] != [1.05, 1.1, 1.15]
        ):
            raise ValueError("Changed independent original cohort")
        ids = reg["cases"]
    control = [] if a.cohort else table(a.control)
    rows = []
    for i, g in enumerate(ids, 1):
        prev = {float(r["truth"]): r for r in control if int(r["rank"]) == i}
        if not a.cohort and set(prev) != set(RATIOS):
            raise ValueError("Different reference menu")
        rows.extend(design(a, i, g, prev))
    if len(rows) != (96 if a.drape_calibration else 176 if a.cohort else 40):
        raise ValueError("Incomplete flat comparisons")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
