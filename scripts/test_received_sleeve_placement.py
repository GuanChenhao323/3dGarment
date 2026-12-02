"""Transfer the attachment-based placement update to the 24 registered excess receipts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from drape_indistinguishable_sleeves import errors, tracks
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from place_graded_cuff import move_sleeves
from prepare_recovered_drapes import record_json
from register_sleeve_repair_placement import geometry
from resolve_plain_sleeve_reach import table
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import resolution


def trial(c, folder, ratio, work):
    sid = folder.name
    published = folder / (sid + "_specification.json")
    if (
        digest(published) != c["spec"]
        or digest(folder / (sid + "_design_params.yaml")) != c["design"]
    ):
        raise ValueError("Registered garment changed")
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    res = resolution(folder.parent)

    def write(name, obj):
        path = work / name / published.name
        path.parent.mkdir()
        path.write_text(json.dumps(obj, allow_nan=False))
        return path

    def curves(path):
        return tracks(path, arm, res, work)

    source = write("source", native_spec(c["gid"], folder, 1.2))
    q = c["truth"]
    targets = {
        "repair_release": curves(published),
        "repair_native": curves(write("native", native_spec(c["gid"], folder, q))),
        "edit_native": curves(write("next", native_spec(c["gid"], folder, q * 1.1))),
    }
    rows = []

    def score(policy, placement, stage, path):
        observed = curves(path)
        for task, gt in targets.items():
            if task.startswith(stage):
                rows.append(
                    dict(
                        policy=policy,
                        placement=placement,
                        task=task,
                        **errors(observed, gt),
                    )
                )

    score("keep", "inherited", "repair", source)

    def edit(path, name, factor, absolute=False):
        output = work / name / published.name
        output.parent.mkdir()
        edit_file(path, output, arm, factor, absolute=absolute, program_bounds=absolute)
        return output

    score("keep", "inherited", "edit", edit(source, "keep_next", 1.1))
    for policy, choice in (("estimated", ratio), ("supplied", q)):
        bare = edit(source, policy, choice, True)
        for mode in ("inherited", "anchor", "follow"):

            def placed(old, new, tag):
                if mode == "inherited":
                    return new
                original = read(new)
                update = move_sleeves(read(old), original, cap_mode=mode)
                if geometry(update) != geometry(original):
                    raise ValueError("Placement changed cutting geometry")
                return write(tag, update)

            tag = policy + "_" + mode
            first = placed(source, bare, tag)
            score(policy, mode, "repair", first)
            second = edit(first, tag + "_next", 1.1)
            second = placed(first, second, tag + "_adjusted")
            score(policy, mode, "edit", second)
    return rows


def main(a):
    reg = a.study / "registration.json"
    cases = read(reg)["cases"]
    evidence = a.study / "four/scores.csv"
    source = {
        int(r["rank"]): r
        for r in table(evidence)
        if r["receipt"] == "excess" and r["policy"] == "diagonal"
    }
    if len(cases) != 24 or len(source) != 24:
        raise ValueError("Expected 24 registered test designs")
    a.output.mkdir(parents=True, exist_ok=True)
    stamp = dict(
        reg=digest(reg), evidence=digest(evidence), script=digest(Path(__file__))
    )
    record_json(
        a.output / "protocol.json",
        dict(
            **stamp,
            primary="distal repair_release with estimated coefficient; follow vs inherited",
            secondary="cap and distal, native repair and edit; supplied coefficient, anchor only, keep",
        ),
    )
    rows = []
    for rank, c in enumerate(cases, 1):
        f = a.output / f"case_{rank}.json"
        if not f.exists():
            if abs(float(source[rank]["truth"]) - c["truth"]) > 1e-10:
                raise ValueError("Different inference case")
            with TemporaryDirectory(dir=a.output) as tmp:
                values = trial(
                    c,
                    a.dataset.joinpath(*c["gid"].split("__")),
                    float(source[rank]["choice"]),
                    Path(tmp),
                )
            record_json(f, dict(**stamp, rows=values))
        state = read(f)
        if any(state[k] != v for k, v in stamp.items()) or len(state["rows"]) != 21:
            raise ValueError("Invalid placement receipt")
        rows.extend(dict(rank=rank, ordinal=c["ordinal"], **r) for r in state["rows"])
        if a.pilot:
            return
    save(a.output / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    main(p.parse_args())
