"""Post hoc upper bounds on joint success with fixed drawings and requests."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from paired8_transfer import load_sources
from predict_stitch_program import digest, read, record_json
from project_agreed_values import get
from score_stitch_program import parse_output
from seam_reach import bound, impossible, locked

from experiments.structure.augment_sewn import archive
from experiments.structure.guarded_autonomous import METHODS, private, sh

PRED = "7e8de92ea7fe63a6ec5c34544dcc9e40d55aebf3d637078efcc4d3200723867f"
GRADE = "97b36853c52fb548b152fed0c2b4718518c6d3bfc9e77844c46f3834b101cf6f"
TABLE = "guardbound_joint.csv"


def verify(p, ops, v):
    ids = sorted(impossible(p, ops))
    if ids != v.get("blocked", []) or bool(ids) != (v["state"] == "excluded"):
        raise ValueError("Interval mismatch")
    pins = locked(p)
    floors = [float(bound(p, ops[k], pins)) for k in ids]
    proof = sh.checked_bound(p, ops)
    if ids and proof["status"] == "witness":
        raise ValueError("Conflicting feasibility")
    return {"intervals": floors, "proof": proof}


def run(val, adr, root, refs, first, published):
    private(root)
    if first and published:
        raise ValueError("Invalid mode")
    d = root / "guarded_autonomous"
    pred = archive(d, "execute", PRED)
    grade = archive(d, "grade", GRADE)
    _, source, _, _, texts, _ = load_sources(val, adr, refs)
    n = 8 if first else 500
    results = {}
    proofs = []
    for i in range(1, n + 1):
        raw, g, h = source(i)
        r, z = pred(i), grade(i)
        if h != z["input"] or h["draw8"] != r["input"]:
            raise ValueError("Input drift")
        for a, methods in METHODS.items():
            for m in methods:
                old = g["results"][a + "_" + m]
                row = z[a]["scores"][m]
                v = r[a][m]
                if (
                    row["state"] != v["state"]
                    or row["complete"] != old["complete"]
                    or any(old[k] != x for k, x in row["before"].items())
                ):
                    raise ValueError("Archive drift")
                if (
                    old["full_rule"] != row["after"]["full_rule"]
                    or old["full_rule"] > old["complete"]
                ):
                    raise ValueError("Changing pre-solve conditions")
                stats = results.setdefault(
                    (a, m),
                    dict.fromkeys(
                        (
                            "complete",
                            "full_rule",
                            "before",
                            "after",
                            "either",
                            "interval",
                            "dual",
                            "both",
                        ),
                        0,
                    ),
                )
                for k in ("complete", "full_rule"):
                    stats[k] += old[k]
                for k in ("before", "after"):
                    stats[k] += row[k]["joint"]
                if old["joint"] or row["after"]["joint"]:
                    if not old["full_rule"] or v["state"] == "excluded":
                        raise ValueError("Impossible success")
                    stats["either"] += 1
                elif old["full_rule"]:
                    p = parse_output(texts[a][i - 1], a)[0]
                    ops = get(raw["drawings"][a], m)["operations"]
                    check = verify(p, ops, v)
                    direct = bool(check["intervals"])
                    dual = check["proof"]["status"] == "joint"
                    stats["interval"] += direct
                    stats["dual"] += dual
                    stats["both"] += direct and dual
                    proofs.append({"rank": i, "arm": a, "method": m, **check})
    rows = []
    for (a, m), t in results.items():
        upper = t["full_rule"] - t["interval"] - t["dual"] + t["both"]
        if not t["either"] <= upper <= t["full_rule"] <= t["complete"] <= n:
            raise ValueError("Inconsistent bounds")
        rows.append(
            {
                "arm": a,
                "method": m,
                "n": n,
                **t,
                "upper": upper,
                "open": upper - t["either"],
            }
        )
    doc = {
        "code": digest(Path(__file__)),
        "pred": PRED,
        "grade": GRADE,
        "rows": rows,
        "proofs": proofs,
    }
    pilot = d / "bound_first.json"
    path = pilot if first else d / "bound_all.json"
    if not first:
        saved = read(pilot)
        if (
            saved["proofs"] != [p for p in proofs if p["rank"] <= 8]
            or saved["code"] != doc["code"]
        ):
            raise ValueError("Pilot mismatch")
    if not published and not path.exists():
        record_json(path, doc)
    if read(path) != doc:
        raise ValueError("Proof mismatch")
    print(path.name, digest(path))
    if not first:
        folder = d / "ceiling" / "all"
        folder.mkdir(parents=True, exist_ok=True)
        f = folder / TABLE
        data = render(rows)
        if not published and not f.exists():
            with f.open("xb") as out:
                out.write(data)
        if (
            f.read_bytes() != data
            or published
            and Path("reports", TABLE).read_bytes() != data
        ):
            raise ValueError("Table mismatch")
        print(TABLE, digest(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "root", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
