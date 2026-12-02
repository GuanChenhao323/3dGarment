"""Open the source-question gate on every failure of the rounded-reach policy."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from audit_sleeve_floor_information import ordered
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from resolve_plain_sleeve_reach import bounds_score, right_front, table
from sewable.core.pattern import load_garmentcode
from test_shared_sleeve_reach_families import save


def run(a):
    cases = read(a.study / "registration.json")["cases"]
    old = table(a.family / "actions.csv")
    cases_to_test = sorted(
        {
            int(r["rank"])
            for r in old
            if r["policy"] == "millimetre" and not r["message"] and r["joint"] == "0"
        }
    )
    results = []
    for rank in cases_to_test:
        c = cases[rank - 1]
        state = read(a.family / f"case_{rank}.json")
        if (
            state["registration"] != digest(a.study / "registration.json")
            or state["summary"]["trigger"]
            or state["summary"]["status"] != "identical"
        ):
            raise ValueError("Different family or query disposition")
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        sid = folder.name
        params = folder / (sid + "_design_params.yaml")
        if digest(params) != c["design"]:
            raise ValueError("Design identity changed")
        orig = yaml.safe_load(params.read_text())["design"]["sleeve"]["length"]["v"]
        arm = (
            10
            * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
                "body"
            ]["arm_length"]
        )
        lo, hi = (state["summary"][k] for k in ("low", "high"))
        with TemporaryDirectory(dir=a.study) as tmp:
            work = Path(tmp)
            source = work / "receipt.json"
            for i, k in enumerate((lo, (lo + hi) / 2, hi)):

                def draft(f):
                    return native_spec(c["gid"], folder, f, length_multiplier=k / orig)

                receipt = ordered(draft(1.2))
                if i == 0:
                    source.write_text(json.dumps(receipt))
                if receipt != read(source):
                    raise ValueError("Source equality failed")
                obs = right_front(load_garmentcode(draft(1.0)), arm)[0]
                prior = next(
                    r
                    for r in state["rows"]
                    if r["policy"] == "millimetre" and r["setting"] == i
                )
                if abs(obs - prior["plain_mm"]) > 1e-7:
                    raise ValueError("Different reference measurement")
                q = c["truth"]
                targets = [load_garmentcode(draft(q * m)) for m in (1, 1.1)]
                for policy, kw in (
                    ("prior", {}),
                    ("forced_mm", dict(plain_reach_mm=round(obs))),
                    ("forced_exact", dict(plain_reach_range_mm=(obs, obs))),
                    (
                        "projected_mm",
                        dict(plain_reach_mm=round(obs), project_evidence=True),
                    ),
                    (
                        "projected_exact",
                        dict(plain_reach_range_mm=(obs, obs), project_evidence=True),
                    ),
                    ("native_first", {}),
                ):
                    cut = work / f"{i}_{policy}.json"
                    nxt = work / f"{i}_{policy}_edit.json"
                    if policy == "native_first":
                        cut.write_text(json.dumps(draft(q)))
                    else:
                        edit_file(
                            source,
                            cut,
                            arm,
                            q,
                            absolute=True,
                            program_bounds=True,
                            **kw,
                        )
                    edit_file(cut, nxt, arm, 1.1)
                    for task, path, target in zip(
                        ("repair", "edit"), (cut, nxt), targets, strict=True
                    ):
                        contour, cap, lost, passed = bounds_score(read(path), target)
                        if policy == "prior" and (
                            passed != prior[task]
                            or abs(contour - prior[task + "_mm"]) > 1e-6
                        ):
                            raise ValueError("Archived decision failed replay")
                        results.append(
                            dict(
                                rank=rank,
                                setting=i,
                                policy=policy,
                                task=task,
                                plain_mm=obs,
                                contour_mm=contour,
                                cap_mm=cap,
                                lost=lost,
                                passed=passed,
                            )
                        )
    if not results:
        raise ValueError("No suppressed failures to diagnose")
    save(a.output, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "family", "output"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
