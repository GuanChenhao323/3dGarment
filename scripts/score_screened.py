"""Score changed screened drawings first, then complete paired comparisons from identical saved drawings."""

import argparse
import json
from pathlib import Path

from grade_fragments import checked
from grade_screened import check_new
from predict_stitch_program import digest, read, record_json
from score_anonymous import score
from score_fragments import summarize
from score_slots import inputs
from seam_fragments import signature
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact


def identical(a, b):
    return all(a[k] == b[k] for k in ("draw", "rules"))


def choose_source(old, new):
    if not identical(old["whole"], new["whole"]):
        raise ValueError("Changed whole branch")
    for mode in ("mixed", "whole"):
        if identical(old[mode], new["mixed"]):
            return mode
    return "changed"


def run(paired, refs, baseline, old, new, grade, original, grades, out, merge):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    checked(baseline, old)
    check_new(old, new)
    cases, keys, unseen = inputs(paired, refs, baseline)
    cfg = read(grade / "protocol.json")
    if (
        cfg["code"] != digest(Path(__file__).with_name("grade_screened.py"))
        or cfg["pred"] != digest(new / "done.json")
        or cfg["refs"] != digest(refs)
        or cfg["baseline"] != digest(baseline / "done.json")
        or len(cases) != 500
    ):
        raise ValueError("Wrong grade")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(grade / "protocol.json"),
            "helpers": signature(
                (
                    "score_slots",
                    "score_anonymous",
                    "score_fragments",
                    "score_incidence_rules",
                    "score_coupled_images",
                    "stitch_topology",
                    "solve_local_seam_graph",
                    "rematch_coupled_images",
                    "summarize_visual_mates",
                )
            ),
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "transfer": digest(Path("sewable/eval/sewability.py")),
        },
    )
    files = {}
    jobs = []
    for i in range(1, len(cases) + 1):
        name = f"case_{i:03d}.json"
        a, b = read(old / name), read(new / name)
        g = read(grade / name)
        if g["rank"] != i or g["unseen"] != unseen[i - 1]:
            raise ValueError("Order changed")
        jobs.append((i, choose_source(a, b), g["mixed"]["exact"], unseen[i - 1]))
    if not merge:
        for i, mode, exact, novel in sorted(jobs, key=lambda q: (-q[2] * q[3], q[0])):
            if mode != "changed":
                continue
            name = f"case_{i:03d}.json"
            path = out / name
            if not path.exists():
                r = read(new / name)["mixed"]
                table, trace = score(i, r["draw"], r["rules"], cases[i - 1], keys)
                record_json(
                    path,
                    json.loads(
                        compact(
                            {
                                "rank": i,
                                "unseen": novel,
                                "result": table,
                                "trace": trace,
                            }
                        )
                    ),
                )
            s = read(path)
            if (
                s["rank"] != i
                or s["unseen"] != novel
                or s["result"]["raw"]["exact"] != exact
            ):
                raise ValueError("Incorrect case")
            files[name] = digest(path)
            if exact and novel:
                print("novel exact graph, downstream audit", flush=True)
                for k, v in s["result"].items():
                    print(
                        k,
                        *[
                            v[a]
                            for a in (
                                "n_gt",
                                "n_pred",
                                "matched",
                                "iou_ppm",
                                "f1_ppm",
                                "cd_um",
                                "over",
                                "t2",
                                "stable_cut",
                                "t1_fail",
                            )
                        ],
                        flush=True,
                    )
            if len(files) % 8 == 0:
                print(len(files), flush=True)
        record_json(
            out / "changed.json",
            {"source": digest(out / "protocol.json"), "files": files},
        )
        print("rescored", len(files), flush=True)
        return
    record = read(out / "changed.json")
    controls = read(grades / "protocol.json")
    if (
        record["source"] != digest(out / "protocol.json")
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in controls["helpers"].items()
        )
        or any(
            controls[k] != read(out / "protocol.json")[k]
            for k in ("metrics", "transfer")
        )
        or controls["code"] != digest(Path(__file__).with_name("score_fragments.py"))
        or controls["source"] != digest(original / "protocol.json")
    ):
        raise ValueError("Original scores changed")
    prev = read(original / "protocol.json")
    if prev["pred"] != digest(old / "done.json") or prev["refs"] != digest(refs):
        raise ValueError("Changed original")
    group = []
    for i, mode, exact, novel in jobs:
        name = f"case_{i:03d}.json"
        src = read(grades / name)
        files[name] = digest(grades / name)
        if mode == "changed":
            if record["files"][name] != digest(out / name):
                raise ValueError("Changed replay")
            result = read(out / name)["result"]
        else:
            result = src[mode]
        if (
            src["rank"] != i
            or src["unseen"] != novel
            or result["raw"]["exact"] != exact
            or src["mixed"]["raw"]["exact"] != read(grade / name)["original"]["exact"]
        ):
            raise ValueError("Inconsistent paired replay")
        group.append(
            {"rank": i, "unseen": novel, "whole": src["mixed"], "mixed": result}
        )
    table, effects = summarize(group)
    for r in table + effects:
        for k in ("mode", "control"):
            if k in r:
                r[k] = {"whole": "rank", "mixed": "screen"}[r[k]]
    write(out / "summary.csv", table)
    write(out / "contrasts.csv", effects)
    record_json(
        out / "done.json",
        {
            "changed": digest(out / "changed.json"),
            "controls": digest(grades / "protocol.json"),
            "files": files,
        },
    )
    print("complete", len(group), len(table), len(effects), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "baseline",
        "old",
        "new",
        "grade",
        "original",
        "grades",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--merge", action="store_true")
    run(**vars(p.parse_args()))
