"""Verify public image incidence tables using only Python's standard library."""

from itertools import product
from pathlib import Path

from check_visual_tables import load

SIZES = {"total": 500, "seen": 389, "unseen": 111}
STRUCTURE = ("retrieve", "sequential", "joint")
GRAPH = ("panels", "runs", "exact", "roster")
METHODS = ("raw", "equal", "visual_geometry", "visual_program", "declared")
BINARY = ("t2", "directed", "strict", "exact_directed")
CUT = ("original", "global_guard", "local_guard")
GUARDS = (
    "introduced",
    "new_issue",
    "t1_fail",
    "cut_directed",
    "exact_cut_directed",
    "directed",
    "fixed",
    "harmed",
    "over",
    "iou",
    "f1",
)


def check(folder):
    def read(study, kind, *keys):
        return load(folder / f"{study}_{kind}_500.csv", keys)

    for study, arms, focus, metrics in (
        ("image_incidence", STRUCTURE, "joint", GRAPH),
        ("incidence_rules", METHODS, "visual_program", (*BINARY, "iou", "f1")),
    ):
        t = read(study, "summary", "support", "method")
        c = read(study, "contrasts", "support", "baseline", "metric")
        if study == "image_incidence":
            t.update(read("tied_incidence", "summary", "support", "method"))
            c.update(
                read("tied_incidence", "contrasts", "support", "baseline", "metric")
            )
            arms = (*arms, "tied")
            graphs = t
        else:
            rules = t
        if set(t) != set(product(SIZES, arms)) or set(c) != set(
            product(SIZES, set(arms) - {"tied" if focus == "joint" else focus}, metrics)
        ):
            raise ValueError("Inconsistent support")
        for (s, m), r in t.items():
            if r["n"] != SIZES[s] or (
                s == "total"
                and any(
                    v != t["seen", m][k] + t["unseen", m][k]
                    for k, v in r.items()
                    if k not in ("cd_um", "iou_ppm", "f1_ppm", "max_um")
                )
            ):
                raise ValueError("Group denominators")
            if focus == "joint":
                if not 0 <= r["exact"] <= r["runs"] <= r["panels"] <= r["valid"] <= r[
                    "n"
                ] or (m != "sequential" and r["unpaired"]):
                    raise ValueError("Graph feasibility")
            else:
                raw = t[s, "raw"]
                if (
                    r["exact"] != graphs[s, "joint"]["exact"]
                    or r["n_pred"] != graphs[s, "joint"]["pred"]
                    or r["n_gt"] != graphs[s, "joint"]["target"]
                    or r["over"] != raw["over"] - r["fixed"] + r["harmed"]
                    or r["over"] < r["blocked"]
                    or r["max_um"] > 10000
                    or sum(
                        r[k]
                        for k in (
                            "ok",
                            "no_match",
                            "generation_rejected",
                            "relation_rejected",
                            "solver_failed",
                        )
                    )
                    != r["n"]
                    or not r["exact_directed"]
                    <= r["directed"]
                    <= r["ceiling"]
                    <= r["complete"]
                    <= r["n"]
                    or r["exact_directed"] > r["exact_ceiling"]
                ):
                    raise ValueError("Outcome accounting")
        for (s, b, k), r in c.items():
            a = t[s, "tied" if b == "joint" else focus]
            verify(a, t[s, b], r, k, k not in ("iou", "f1"))
        print(study, len(t), len(c))
    t = read("cut_guard", "summary", "method")
    c = read("cut_guard", "contrasts", "method", "baseline", "metric")
    if set(t) != set(product(CUT)) or set(c) != {
        (a, b, k) for i, a in enumerate(CUT) for b in CUT[:i] for k in GUARDS
    }:
        raise ValueError("Cut table incomplete")
    baseline = rules["total", "visual_program"]
    if any(
        t["original",][k] != baseline[k]
        for k in (
            "n",
            "matched",
            "over",
            "fixed",
            "harmed",
            "t1_fail",
            "directed",
            "iou_ppm",
            "f1_ppm",
            "cd_um",
        )
    ):
        raise ValueError("Wrong starting geometry")
    for (m,), r in t.items():
        if (
            r["n"] != 500
            or r["over"] != r["before"] - r["fixed"] + r["harmed"]
            or r["max_um"] > 10000
            or (m != "original" and r["new_issue"])
            or not r["exact_cut_directed"]
            <= r["cut_directed"]
            <= r["directed"]
            <= r["complete"]
        ):
            raise ValueError("Cut comparison")
    for (a, b, k), r in c.items():
        verify(t[a,], t[b,], r, k, k not in ("iou", "f1", "fixed", "harmed", "over"))
    print("cut_guard", len(t), len(c))


def verify(a, b, r, k, binary):
    n = r["n"]
    pos, neg = (r["gain"], r["loss"]) if "gain" in r else (r["positive"], r["negative"])
    if (
        n != a["n"]
        or n != b["n"]
        or pos + neg > n
        or (binary and a[k] - b[k] != pos - neg)
    ):
        raise ValueError("Wrong paired count")
    if k in ("iou", "f1"):
        if abs(a[k + "_ppm"] - b[k + "_ppm"] - r["delta_ppm"]) > 1:
            raise ValueError("Shape delta mismatch")
    elif round((a[k] - b[k]) * 1e6 / n) != r["delta_ppm"]:
        raise ValueError("Count delta mismatch")


if __name__ == "__main__":
    check(Path(__file__).resolve().parents[1] / "reports")
