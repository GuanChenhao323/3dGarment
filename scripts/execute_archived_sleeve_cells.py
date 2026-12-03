"""Reconstruct an executable sleeve from a fixed archival interval and the actual incoming cut."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from replay_archived_sleeve_question import readings
from resolve_plain_sleeve_reach import table
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import passes_cut
from transfer_sleeve_witnesses import cap_edges

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text


def decisions(lengths, archive, truth, width):
    # Intersection of all four 3 mm seam bands in coefficient space.
    a = max((s - 3) / t for s, t in lengths)
    b = min((s + 3) / t for s, t in lengths)
    yield "keep", -1, None
    for label, q in (("supplied", truth), ("exact_archive", archive)):
        yield label, -1, None if a <= q <= b else q
    for label, center, lo, hi in readings(archive, truth, True):
        if not label.startswith("cell"):
            continue
        bits = int(label[4:])
        fits = max(a, lo) <= min(b, hi)
        yield "center", bits, None if a <= center <= b else center
        yield "compatible_center", bits, None if fits else center
        q = center if width is None else min(hi, max(lo, width))
        yield "compatible_width", bits, None if fits else q


def paper(path, prompt):
    p = load_garmentcode(read(path))
    actual = json.loads(geometry_text(p, stitch_lengths=True, include_placement=True))
    ref = json.loads(prompt)
    if actual["panels"] != ref["panels"] or len(actual["stitches"]) != len(
        ref["stitches"]
    ):
        raise ValueError("Receipt differs from registered prompt")
    for x, y in zip(actual["stitches"], ref["stitches"], strict=True):
        if x[:3] != y[:3] or any(
            abs(i - j) > 0.100001 for i, j in zip(x[3:], y[3:], strict=True)
        ):
            raise ValueError("Registered stitch or length changed")
    edges = cap_edges(canonical(p))
    if len(edges) != 4:
        raise ValueError("Expected four sleeve cap seams")
    return [(p.edge(s).length(), p.edge(t).length()) for s, t in edges.values()]


def run(a):
    protocol = read(a.base / "protocol.json")
    eq = read(a.equalized / "protocol.json")
    if eq["base"] != digest(a.base / "protocol.json") or set(eq["cases"]) != set(
        protocol["cases"]
    ):
        raise ValueError("Different equalized roster")
    prompts = {}
    for path, meta in ((a.base, protocol), (a.equalized, eq)):
        file = path / "queries.jsonl"
        if digest(file) != meta["records"]:
            raise ValueError("Registered inputs changed")
        for line in file.read_text().splitlines():
            row = json.loads(line)
            if row["id"] in prompts:
                raise ValueError("Duplicate prompt")
            prompts[row["id"]] = row["geometry_text"]
    actions = {
        (r["block"], int(r["rank"]), r["view"], r["method"]): r
        for r in table(a.grades)
        if r["gate"] == "three_mm"
    }
    if len(actions) != len(protocol["cases"]) * 3 * 6:
        raise ValueError("Incomplete original three-view grades")
    prefix = {(r["block"], int(r["rank"])) for r in table(a.prefix)}
    roster = {(r["block"], r["rank"]) for r in protocol["cases"].values()}
    if len(roster) != 43 or len(prefix) != 8 or not prefix <= roster:
        raise ValueError("Unexpected full or pilot roster")
    a.out.mkdir(parents=True, exist_ok=True)
    stamp = {
        k: digest(p)
        for k, p in (
            ("base", a.base / "protocol.json"),
            ("equalized", a.equalized / "protocol.json"),
            ("grades", a.grades),
            ("prefix", a.prefix),
            ("script", Path(__file__)),
            ("cells", Path(__file__).with_name("replay_archived_sleeve_question.py")),
        )
    }
    record_json(a.out / "protocol.json", stamp)
    scores = []
    for key, rec in sorted(
        protocol["cases"].items(), key=lambda item: (item[1]["block"], item[1]["rank"])
    ):
        b, n, gid = rec["block"], rec["rank"], rec["gid"]
        if a.prefix_only and (b, n) not in prefix:
            continue
        dest = a.out / (key + ".json")
        if not dest.is_file():
            folder = a.dataset.joinpath(*gid.split("__"))
            sid = folder.name
            published = folder / (sid + "_specification.json")
            truth = float(
                yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
                    "design"
                ]["sleeve"]["connect_ruffle"]["v"]
            )
            arm = (
                10
                * yaml.safe_load(
                    (folder / (sid + "_body_measurements.yaml")).read_text()
                )["body"]["arm_length"]
            )
            target = load_garmentcode(read(published))
            future = load_garmentcode(native_spec(gid, folder, 1.1 * truth))
            archive = float(actions[b, n, "archived", "geometry_ratio"]["choice"])
            val = actions[b, n, "received", "width"]["choice"]
            width = float(val) if val else None
            results = []
            for view, factor in (
                ("archived", None),
                ("redraft", None),
                ("received", 1.2),
                ("equalized", 1.0),
            ):
                with TemporaryDirectory(dir=a.out) as temp:
                    w = Path(temp)
                    incoming = published
                    if view != "archived":
                        incoming = w / "receipt.json"
                        incoming.write_text(
                            json.dumps(native_spec(gid, folder, factor))
                        )
                    lengths = paper(incoming, prompts[key + "_" + view])
                    cache = {}
                    for method, bits, q in decisions(lengths, archive, truth, width):
                        if q not in cache:
                            cut = incoming
                            if q is not None:
                                cut = w / "cut.json"
                                edit_file(
                                    incoming,
                                    cut,
                                    arm,
                                    q,
                                    absolute=True,
                                    program_bounds=True,
                                )
                            edited = w / "edited.json"
                            edit_file(cut, edited, arm, 1.1)
                            cache[q] = (
                                passes_cut(read(cut), target),
                                passes_cut(read(edited), future),
                            )
                            edited.unlink()
                            if cut != incoming:
                                cut.unlink()
                        repair, edit = cache[q]
                        if view != "equalized" and method in ("keep", "supplied"):
                            base = actions[b, n, view, method]
                            if (int(q is None), repair, edit) != tuple(
                                int(base[k]) for k in ("kept", "repair", "edit")
                            ):
                                raise ValueError("Frozen action failed replay")
                        results.append(
                            {
                                "block": b,
                                "rank": n,
                                "view": view,
                                "method": method,
                                "bits": bits,
                                "choice": q,
                                "kept": int(q is None),
                                "repair": repair,
                                "edit": edit,
                                "joint": repair * edit,
                            }
                        )
            record_json(
                dest, {"protocol": digest(a.out / "protocol.json"), "rows": results}
            )
        obj = read(dest)
        if obj["protocol"] != digest(a.out / "protocol.json") or len(obj["rows"]) != 72:
            raise ValueError("Incomplete archival replay")
        scores.extend(obj["rows"])
    save(a.out / ("prefix.csv" if a.prefix_only else "scores.csv"), scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "base", "equalized", "grades", "prefix", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--prefix-only", action="store_true")
    run(p.parse_args())
