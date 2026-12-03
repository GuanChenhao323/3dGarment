"""Apply the registered fixed-bit sleeve executors to a disjoint official-test roster."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from execute_archived_sleeve_cells import decisions
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from replay_archived_sleeve_question import readings
from resolve_plain_sleeve_reach import table
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import passes_cut
from transfer_sleeve_witnesses import cap_edges

from sewable.core.pattern import load_garmentcode


def ratio(geometry):
    edges = cap_edges(geometry)
    lengths = oriented_lengths(geometry)
    right = [lengths[edges["right", h]] for h in ("f", "b")]
    return min(1.2, max(1.0, sum(s for s, t in right) / sum(t for s, t in right)))


def evaluate(a):
    training = read(a.base / "protocol.json")
    source = a.base / "queries.jsonl"
    if digest(source) != training["records"]:
        raise ValueError("Different development inputs")
    prior = {
        (r["block"], int(r["rank"])): float(r["paper"])
        for r in table(a.base / "geometry_response_e8fcc5a.csv")
        if r["view"] == "archived"
    }
    records = {r["id"]: r for r in map(json.loads, source.read_text().splitlines())}
    for key, c in training["cases"].items():
        q = ratio(json.loads(records[key + "_archived"]["geometry_text"]))
        if list(readings(q, 0, True)) != list(
            readings(prior[c["block"], c["rank"]], 0, True)
        ):
            raise ValueError("Stored cell differs from original comparison")
    protocol = read(a.test / "registration.json")
    cases = protocol["cases"]
    old = {c["gid"].split("__")[-1] for c in training["cases"].values()}
    ids = {c["gid"].split("__")[-1] for c in cases}
    if len(old) != 43 or len(ids) != 24 or len(cases) != 24 or ids & old:
        raise ValueError("Expected disjoint 43/24 cohorts")
    controls = {(int(r["rank"]), r["receipt"], r["policy"]): r for r in table(a.grades)}
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "training": digest(a.base / "protocol.json"),
            "prior": digest(a.base / "geometry_response_e8fcc5a.csv"),
            "registration": digest(a.test / "registration.json"),
            "controls": digest(a.grades),
            "code": digest(Path(__file__)),
            "actions": digest(
                Path(__file__).with_name("execute_archived_sleeve_cells.py")
            ),
            "cell": digest(
                Path(__file__).with_name("replay_archived_sleeve_question.py")
            ),
        },
    )
    signature = digest(a.out / "protocol.json")
    for rank, c in enumerate(cases, 1):
        path = a.out / f"case_{rank}.json"
        if path.exists():
            if read(path)["protocol"] != signature:
                raise ValueError("Inconsistent resumed case")
            continue
        gid = c["gid"]
        folder = a.dataset.joinpath(*gid.split("__"))
        sid = folder.name
        source = folder / (sid + "_specification.json")
        design = folder / (sid + "_design_params.yaml")
        if digest(source) != c["spec"] or digest(design) != c["design"]:
            raise ValueError("Registered release changed")
        truth = c["truth"]
        arm = (
            10
            * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
                "body"
            ]["arm_length"]
        )
        target = load_garmentcode(read(source))
        archive = ratio(canonical(target))
        future = load_garmentcode(native_spec(gid, folder, 1.1 * truth))
        rows = []
        for view, factor in (
            ("released", None),
            ("native_intact", truth),
            ("excess", 1.2),
            ("equalized", 1.0),
        ):
            with TemporaryDirectory(dir=a.out) as tmp:
                w = Path(tmp)
                incoming = source
                if factor is not None:
                    incoming = w / "incoming.json"
                    incoming.write_text(json.dumps(native_spec(gid, folder, factor)))
                p = load_garmentcode(read(incoming))
                joins = cap_edges(canonical(p))
                lengths = [
                    (p.edge(s).length(), p.edge(t).length()) for s, t in joins.values()
                ]
                if len(lengths) != 4:
                    raise ValueError("Missing cap join")
                ctrl = controls[rank, view, "diagonal_gate"]
                width = float(ctrl["choice"])
                options = list(decisions(lengths, archive, truth, width))
                delta = max(abs(s - width * t) for s, t in lengths)
                options.append(("surface", -1, None if delta <= 3 else width))
                cache = {}
                for method, bits, q in options:
                    if q not in cache:
                        with TemporaryDirectory(dir=w) as work:
                            out = Path(work)
                            cut = incoming
                            if q is not None:
                                cut = out / "cut.json"
                                edit_file(
                                    incoming,
                                    cut,
                                    arm,
                                    q,
                                    absolute=True,
                                    program_bounds=True,
                                )
                            edited = out / "plus10.json"
                            edit_file(cut, edited, arm, 1.1)
                            cache[q] = (
                                passes_cut(read(cut), target),
                                passes_cut(read(edited), future),
                            )
                    rep, ed = cache[q]
                    if method in ("surface", "keep"):
                        reference = (
                            ctrl
                            if method == "surface"
                            else controls[rank, view, "keep"]
                        )
                        if (rep, ed, int(q is None)) != tuple(
                            int(reference[k]) for k in ("repair", "edit", "kept")
                        ):
                            raise ValueError("Prior geometric action failed replay")
                    rows.append(
                        {
                            "rank": rank,
                            "view": view,
                            "method": method,
                            "bits": bits,
                            "archive_ratio": archive,
                            "choice": q,
                            "kept": int(q is None),
                            "repair": rep,
                            "edit": ed,
                            "joint": rep * ed,
                        }
                    )
        record_json(path, {"protocol": signature, "rows": rows})
    rows = [r for n in range(1, 25) for r in read(a.out / f"case_{n}.json")["rows"]]
    if len(rows) != 24 * 4 * 19:
        raise ValueError("Incomplete transfer")
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "base", "test", "grades", "out"):
        p.add_argument(name, type=Path)
    evaluate(p.parse_args())
