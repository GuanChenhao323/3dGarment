"""Intervene on individual design leaves and check declarations against program geometry."""

import argparse
import copy
import io
import json
import math
import re
import subprocess
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from anonymous_pattern import supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.gen.schema import RATIO_DECIMALS, _safe_name
from sewable.gen.train import target_of
from sewable.harvest.reinstantiate import harvest_design


def address(t):
    return tuple((_safe_name(t[k][0], set()), int(t[k][1])) for k in ("a", "b"))


def rows_of(r, root):
    key = r["garment_id"]
    m = re.fullmatch(
        r"garments_5000_(\d+)__(default_body|random_body)__([A-Za-z0-9_]+)", key
    )
    if not m:
        raise ValueError("Unexpected harvest key")
    f = root / ("harvest_b" + m[1]) / (key + ".constraints.json")
    g = read(f)
    if g["meta"]["sample_id"] != key:
        raise ValueError("Wrong harvest")
    obj = json.loads(target_of(r))
    anon, _, _, _, _, order, codes = supervision(obj)
    rename = {
        p["name"]: a["name"] for p, a in zip(obj["panels"], anon["panels"], strict=True)
    }
    links = {pair(*s[:2]): j for j, s in enumerate(anon["stitches"])}
    out = {}
    for v in g["constraints"]:
        if v["type"] != "gather":
            continue
        args = v["args"]
        a, b = address(args)
        aa, bb = ([rename[n], k] for n, k in (a, b))
        j = links[pair(aa, bb)]
        t = codes[order[j]]
        if (
            not t
            or t[0] != "gather"
            or anon["stitches"][j][t[1]] != aa
            or t[2] != round(args["r"], RATIO_DECIMALS)
            or j in out
            or v["provenance"] != "harvested"
        ):
            raise ValueError("Changed gather, direction or ratio")
        meta = v["meta"]
        lin = meta["lineage"]
        out[j] = {
            "index": j,
            "ref": [args["a"], args["b"]],
            "side": t[1],
            "ratio": float(args["r"]),
            "params": lin["design_params"],
            "call": meta["rule_seq"],
            "class": lin["class"],
            "expr": meta.get("program_factor_expr", ""),
        }
    if set(out) != {
        j for j, k in enumerate(order) if codes[k] and codes[k][0] == "gather"
    }:
        raise ValueError("Incomplete harvest")
    return f, [out[i] for i in sorted(out)]


def leaf(design, path):
    v = design
    for part in path.split("."):
        v = v[part]
    return v


def alternative(v):
    x = v["v"]
    a, b = v["range"]
    if isinstance(x, bool) or not math.isfinite(x) or x <= 0 or not a <= x <= b:
        return None
    for y in (x * 1.02, x * 0.98):
        if a <= y <= b:
            return y
    return None


def candidates(rows):
    return sorted(
        {
            k
            for row in rows
            for k in row["params"]
            if k.endswith("ruffle")
            or (row["expr"] and row["expr"].endswith("design." + k))
        }
    )


def replay(design, body, name, rows):
    with redirect_stdout(io.StringIO()):
        pat, g = harvest_design(copy.deepcopy(design), body, name=name)
    shape = sorted(
        (k, len(v.edges), [type(e).__name__ for e in v.edges])
        for k, v in pat.panels.items()
    )
    pairs = sorted(pair(s.a, s.b) for s in pat.stitches)
    rules = {
        pair(v.args["a"], v.args["b"]): v
        for v in g.constraints
        if v.type in ("gather", "ease", "seam_equal")
    }
    obs = []
    for row in rows:
        a, b = row["ref"]
        key = pair(a, b)
        if key not in rules or key not in pairs:
            return None, None
        q = rules[key]
        ratio = 1.0
        if q.type == "gather":
            ratio = float(q.args["r"])
        if q.type == "ease":
            ratio = 1 + float(q.args["r_max"])
        if tuple(q.args["a"]) != tuple(a):
            ratio = 1 / ratio
        d, r = [float(pat.edge(tuple(k)).length()) for k in (a, b)]
        if min(d, r) <= 0:
            raise ValueError("Degenerate edge")
        obs.append(
            {
                "ratio": ratio,
                "physical": d / r,
                "donor": d,
                "receiver": r,
                "expr": q.meta.get("program_factor_expr", ""),
            }
        )
    return (shape, sorted((pair(s.a, s.b), s.flip) for s in pat.stitches)), obs


def probe(rows, design, body, name):
    paths = candidates(rows)
    if not paths:
        return {"status": "no_candidate", "edits": []}
    try:
        shape, base = replay(design, body, name, rows)
    except (ArithmeticError, ValueError, AssertionError, RuntimeError, IndexError) as e:
        return {"status": "rebuild_failed", "reason": type(e).__name__, "edits": []}
    if not base or any(
        abs(u["ratio"] - v["ratio"]) > 1e-6 for u, v in zip(rows, base, strict=True)
    ):
        return {"status": "mismatch", "edits": []}
    res = []
    for path in paths:
        x = copy.deepcopy(design)
        v = leaf(x, path)
        edit = {"path": path, "old": v["v"]}
        res.append(edit)
        y = alternative(v)
        if y is None:
            edit["status"] = "range"
            continue
        edit["new"] = v["v"] = y
        try:
            changed, data = replay(x, body, name, rows)
        except (
            ArithmeticError,
            ValueError,
            AssertionError,
            RuntimeError,
            IndexError,
        ) as e:
            edit.update(status="failed", reason=type(e).__name__)
            continue
        if changed != shape:
            edit.update(status="structure")
            continue
        edit.update(status="ok", observed=data)
    return {"status": "ok", "before": base, "edits": res}


def changes(case, edit):
    before = case["probe"]["before"]
    return [
        (abs(x["ratio"] - y["ratio"]) > 1e-6, abs(x["physical"] - y["physical"]) > 1e-5)
        for x, y in zip(before, edit["observed"], strict=True)
    ]


def summary(cases):
    status = Counter()
    counts = Counter()
    response = {}
    for r in cases:
        q = r["probe"]
        status["base_" + q["status"]] += 1
        rows = r["rows"]
        counts["gathers"] += len(rows)
        counts["traced"] += sum(bool(v["params"]) for v in rows)
        counts["expressions"] += sum(bool(v["expr"]) for v in rows)
        for i, v in enumerate(rows):
            for w in rows[:i]:
                counts["within_call"] += int(w["call"] == v["call"])
                counts["same_value"] += int(abs(w["ratio"] - v["ratio"]) <= 1e-6)
                counts["shared_leaf"] += int(bool(set(w["params"]) & set(v["params"])))
        for e in q["edits"]:
            status["edit_" + e["status"]] += 1
            if e["status"] != "ok":
                continue
            c = response.setdefault(
                e["path"]
                .replace("left.", "")
                .replace("levels-skirt.", "")
                .replace("sleeve.cuff.", "sleeve.")
                .replace(".", "_"),
                Counter(),
            )
            diff = changes(r, e)
            c["edits"] += 1
            c["linked"] += int(sum(z[0] for z in diff) >= 2)
            for v, (a, b) in zip(rows, diff, strict=True):
                related = e["path"] in v["params"]
                c["relations"] += 1
                c["hint"] += int(related)
                c["hint_no_response"] += int(related and not a)
                c["missed"] += int(a and not related)
                c["response"] += int(a)
                c["material"] += int(b)
                c["both"] += int(a and b)
                c["only_label"] += int(a and not b)
                c["only_material"] += int(b and not a)
    return {
        "source.csv": [{"n": len(cases), **counts, **status}],
        "edits.csv": [
            {"n": len(cases), "method": k, **v} for k, v in sorted(response.items())
        ],
    }


def run(paired, checks, harvest, data, repo, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    src = paired / "program.val.jsonl"
    if digest(src) != read(paired / "paired.json")["val"]["program"]["sha256"]:
        raise ValueError("Changed development split")
    cm, cf = inputs(checks, "all", "check_spatial_ratio")
    import assets.garment_programs.meta_garment as meta
    import pygarment

    if not all(
        Path(m.__file__).resolve().is_relative_to(repo.resolve())
        for m in (pygarment, meta)
    ):
        raise ValueError("Unexpected backend")
    if subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"]
    ):
        raise ValueError("Modified backend")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **cm["helpers"],
                **signature(("check_spatial_ratio", "compare_visible_repairs")),
            },
            "harvest": {
                p.name: digest(p) for p in Path("sewable/harvest").glob("*.py")
            },
            "backend": subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
            ).strip(),
            "checks": digest(checks / "all/done.json"),
            "val": digest(src),
            "step": 0.02,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    cases = []
    for i, r in enumerate(records(src), 1):
        f = out / f"case_{i:03d}.json"
        if f.name not in cf:
            continue
        prev = checked(checks, cf, i)
        if r["split"] != "val":
            raise ValueError("Wrong split")
        a, rows = rows_of(r, harvest)
        if {v["index"]: v["side"] for v in rows} != {
            j: t[1] for j, t in enumerate(prev["plans"]["declared"]) if t
        }:
            raise ValueError("Different references")
        key = r["garment_id"]
        pattern = a.with_name(key + ".pattern.json")
        parts = key.split("__")
        body = data.joinpath(*parts, parts[-1] + "_body_measurements.yaml")
        info = {
            "source": stamp,
            "rank": i,
            "input": cf[f.name],
            "archive": digest(a),
            "rows": rows,
            "pattern": digest(pattern) if candidates(rows) else None,
            "body": digest(body) if candidates(rows) else None,
        }
        if not f.exists():
            design = read(pattern)["meta"]["design"] if candidates(rows) else None
            record_json(f, {**info, "probe": probe(rows, design, body, parts[-1])})
        record = read(f)
        if first and record["probe"]["status"] in ("rebuild_failed", "mismatch"):
            print(
                "Pilot failed", record["probe"]["status"], record["probe"].get("reason")
            )
            raise ValueError("Inspect failed original")
        if any(record[k] != v for k, v in info.items()):
            raise ValueError("Stale record")
        cases.append(record)
        files[f.name] = digest(f)
        if first and len(cases) == 8:
            break
        if len(cases) % 10 == 0:
            print(
                len(cases),
                dict(Counter(z["probe"]["status"] for z in cases)),
                flush=True,
            )
    if len(cases) != (8 if first else 111):
        raise ValueError("Lost cases")
    finish(out, "first" if first else "all", files, summary(cases))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "checks", "harvest", "data", "repo", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
