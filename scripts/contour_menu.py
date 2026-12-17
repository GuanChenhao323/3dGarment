"""Oracle bounds over seven archived constructions with single-drawing conjunctions."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from contour_covariance import ARMS
from draw_port_stream import checked
from grade_contour_covariance import LOCK
from grade_contour_witness import VOTE
from grade_panel_identity import SEALS
from grade_stronger import RECEIPTS, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import expand

PARENTS = {
    "strong_grade": "grade_stronger",
    "covariance_grade": "grade_contour_covariance",
    "contour_covariance": "contour_covariance",
    "full_incidence": "full_incidence",
    "contour_witness": "contour_witness",
}
HASHES = {
    "strong_grade": SEALS["strong_grade"],
    "covariance_grade": RECEIPTS["covariance_grade"],
    "contour_covariance": LOCK["contour_covariance"],
    "full_incidence": LOCK["full_incidence"],
    "contour_witness": VOTE,
}
ALL = (*ARMS, "strong")
PLAN = Path("docs/contour-menu.md")


def measure(z, a, exact):
    if a["match"] != z["matched"] or a["complete"] != z["complete"]:
        raise ValueError("Reference mismatch")
    recovered = a["full_rule"]
    clean_rule = z["clean"] * recovered
    together = clean_rule * z["own_pass"]
    return {
        **{k: z[k] for k in ("valid", "complete", "safe", "clean", "own_pass")},
        "recovered": recovered,
        "clean_rule": clean_rule,
        "together": together,
        "exact_together": exact * together,
    }


def union(arms, keys):
    return {k: max(arms[v][k] for v in keys) for k in arms["strong"]}


def outcomes(arms, incidence, exact, vote):
    choices = {
        **arms,
        "vote": arms[vote],
        "two": union(arms, ("strong", "no_ease")),
        "seven": union(arms, ALL),
    }
    q = choices["seven"]
    if q["complete"] > incidence:
        raise ValueError("Complete with incorrect incidence")
    funnel = {
        "incidence": incidence,
        "exact": exact,
        "graph_miss": 1 - incidence,
        "matching": incidence - q["complete"],
        "cut": q["complete"] - q["safe"],
        "length": q["safe"] - q["clean"],
        "program": q["clean"] - q["clean_rule"],
        "own": q["clean_rule"] - q["together"],
        "success": q["together"],
    }
    if min(funnel.values()) < 0 or sum(list(funnel.values())[2:]) != 1:
        raise ValueError("Unaccounted failure")
    return {"funnel": funnel, "choices": choices}


def evaluate(items, sig, ref):
    r, g, c, t, v = items
    if not (
        r["input"]["covariance_grade"] == sig["covariance_grade"]
        and r["input"]["contour_covariance"]
        == v["input"]["contour_covariance"]
        == g["input"]["contour_covariance"]
        == sig["contour_covariance"]
        and r["input"]["stronger"] == v["input"]["stronger"]
        and g["input"]["full_incidence"] == sig["full_incidence"]
        and all(r["scores"][k] == g["scores"][k] for k in ARMS)
    ):
        raise ValueError("Changed row")
    graph = t["totals"]
    wanted = expected(*reference(ref))
    geo = c["drawings"]["no_ease"]["geometry"]
    ops = expand(geo, c["rules"])
    indicators = {}
    for k, tr in {**g["traces"], "strong": r["trace"]}.items():
        z = r["scores"][k]
        if z["target"] != len(wanted):
            raise ValueError("Wrong target")
        a = (
            score(wanted, geo["stitches"], ops, tr["correspondence"])["all"]
            if tr is not None
            else {"match": 0, "complete": 0, "full_rule": 0}
        )
        indicators[k] = measure(z, a, graph["exact"])
    vote = "no_ease" if v["margins"]["both"] > 0 else "strong"
    return {
        "tags": r["tags"],
        **outcomes(indicators, graph["incidence"], graph["exact"], vote),
    }


def tables(rows):
    counts = []
    funnel = []
    for tag, n in SUPPORT.items():
        part = [r for r in rows if tag in r["tags"]]
        if len(part) != n:
            raise ValueError("Changed support")
        info = {"support": tag, "n": n}
        for k in (*ALL, "vote", "two", "seven"):
            counts.append(
                {
                    **info,
                    "menu": k,
                    **{
                        m: sum(r["choices"][k][m] for r in part)
                        for m in part[0]["choices"][k]
                    },
                }
            )
        funnel.append(
            {
                **info,
                **{m: sum(r["funnel"][m] for r in part) for m in part[0]["funnel"]},
            }
        )
    return {"contour_menu.csv": counts, "contour_funnel.csv": funnel}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in PARENTS.items()}
    config = inputs(root / "cone_grade", "all", "grade_cone")[0]
    if not (
        all(digest(root / k / "all/done.json") == v for k, v in HASHES.items())
        and digest(refs) == config["refs"]
        and digest(paired / "paired.json")
        == config["paired"]
        == src["contour_covariance"][0]["paired"]
    ):
        raise ValueError("Changed receipts")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "sources": HASHES,
        "helpers": {
            **src["strong_grade"][0]["helpers"],
            **signature(
                (
                    *PARENTS.values(),
                    "grade_panel_identity",
                    "grade_contour_witness",
                    "score_rule_recovery",
                    "check_plan_evidence",
                )
            ),
        },
    }
    out = root / "contour_menu"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        data = tables([checked(out, f, i) for i in range(1, 501)])
        if old != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed counts")
        print("Verified contour menu")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append({"rank": i, "input": sig, **evaluate(items, sig, truth[i - 1])})
    seal(out, meta, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
