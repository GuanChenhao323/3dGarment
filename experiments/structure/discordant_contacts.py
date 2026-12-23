"""Locate missing stitch operands on the losing drawing in paired verification."""

import argparse
from pathlib import Path

from audit_edge_capacity import STAGES
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_endpoint import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json

from experiments.structure import verification_paths as src

PATHS = "5d9c40d6066205c8a20dcfb0b02fb6d031442c4817a103c89a622a4015100f86"
SPEC = Path("docs/discordant-contacts.md")


def label(r, c):
    g, _, _, e = r["path"]["verified"]
    out = []
    for j, k in enumerate(("geometry", "program")):
        arm = c["arms"][k]
        score = arm["scores"]["raw"]
        stage = arm["stage"]
        if (
            stage not in STAGES
            or (stage == "complete") != r["complete"][j]
            or score["complete"] != r["complete"][j]
        ):
            raise ValueError("Conflicting completeness")
        if not r["complete"][j]:
            out.append(
                {
                    "drawing": k,
                    "stage": stage,
                    "other_wins": (e, g)[j],
                    "other_complete": r["complete"][1 - j],
                    "missing": score["n_gt"] - score["matched"],
                    "extra": score["n_pred"] - score["matched"],
                }
            )
    return out


def tables(items):
    out = []
    for k in ("geometry", "program"):
        for select in ("all", "other_complete", "other_wins"):
            for stage in STAGES[:-1]:
                rows = [
                    r
                    for r in items
                    if r["drawing"] == k
                    and r["stage"] == stage
                    and (select == "all" or r[select])
                ]
                out.append(
                    {
                        "drawing": k,
                        "subset": select,
                        "stage": stage,
                        "n": len(rows),
                        "missing": sum(r["missing"] for r in rows),
                        "extra": sum(r["extra"] for r in rows),
                        "one_missing": sum(r["missing"] == 1 for r in rows),
                    }
                )
    return {"discordant_contacts.csv": out}


def run(root, continuation, published):
    private(root)
    path = root / src.STUDY
    out = root / "discordant_contacts"
    out.mkdir(exist_ok=True)
    m = locked(path / "all/done.json", PATHS)
    if (
        digest(path / "protocol.json") != m["source"]
        or digest(continuation / "all.json") != src.src.SEALS[2]
    ):
        raise ValueError("Wrong parent")
    _, idx = src.src.join(continuation)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": PATHS,
        "continuation": src.src.SEALS[2],
        "stages": list(STAGES),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Wrong protocol")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            src.base.check(out, part)
        if part == "all":
            src.base.check(out, "first")
        files = {}
        items = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            r = checked(path, m["files"], i)
            c = read(continuation / f.name)
            if (
                digest(continuation / f.name) != idx[f.name]
                or c["rank"] != i
                or c["protocol"] != digest(continuation / "protocol.json")
            ):
                raise ValueError("Wrong input")
            labels = label(r, c)
            row = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "inputs": [m["files"][f.name], idx[f.name]],
                "errors": labels,
            }
            if not published and (part == "first" or i > 8):
                record_json(f, row)
            if read(f) != row:
                raise ValueError("Stale prediction")
            files[f.name] = digest(f)
            items.extend(labels)
        reports = tables(items) if part == "all" else {}
        if not published:
            finish(out, part, files, reports)
        src.base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale report")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("continuation", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
