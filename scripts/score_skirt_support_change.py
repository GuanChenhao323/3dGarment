"""Report action and assembly together, with a separate row per support and design."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save


def run(studies, out):
    grouped = {}
    sources = {}
    for study in studies:
        path = study/"summary.json"
        sources[str(study)] = {"results": digest(path), "protocol": digest(study/"protocol.json")}
        for r in read(path)["rows"]:
            key = r["id"], r["percent"]
            rows = grouped.setdefault(key, {})
            observed = r["truth"], int(r["repeat"])
            if observed in rows:
                raise ValueError("Duplicate target observation at the same support size")
            rows[observed] = r
    result = []
    for (gid, percent), rows in sorted(grouped.items()):
        if rows.keys() != {(a,i) for a in ("keep","undo") for i in (0,1)}:
            raise ValueError("Incomplete balanced pair")
        values = list(rows.values())
        result.append({"id": gid, "percent": percent, "joint": sum(r["joint"] for r in values),
                       "clean": sum(r["clean"] for r in values), "strict_joint": sum(r["clean"] and r["joint"] for r in values),
                       "false_remove": sum(r["truth"]=="keep" and r["choice"]=="undo" for r in values),
                       "false_keep": sum(r["truth"]=="undo" and r["choice"]=="keep" for r in values),
                       "missing": sum(r["choice"] is None for r in values),
                       "hems_mm": {a: [rows[a,i]["hem_mm"] for i in (0,1)] for a in ("keep","undo")}})
    save(out, {"source": digest(Path(__file__)), "studies": sources, "by_design": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,nargs="+",required=True)
    parser.add_argument("--out",type=Path,required=True)
    opts = parser.parse_args()
    run(opts.study,opts.out)
