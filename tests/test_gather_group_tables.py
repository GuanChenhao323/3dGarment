"""Offline consistency tests for the gather intervention and grouping aggregate tables."""

import csv
from pathlib import Path
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def index(rows):
    d = {
        (r["support"], r["method"]): r for r in rows if r.get("subset", "all") == "all"
    }
    if len(d) != sum(r.get("subset", "all") == "all" for r in rows):
        raise ValueError("Duplicate")
    return d


class GroupTables(TestCase):
    def test_trace(self):
        (a,) = read("gather_sources_111")
        self.assertEqual(a["base_ok"] + a["base_no_candidate"], a["n"])
        edits = read("gather_interventions_111")
        for key in ("edits", "response", "material", "only_label", "only_material"):
            self.assertEqual(
                sum(v[key] for v in edits),
                {
                    "edits": a["edit_ok"],
                    "response": 588,
                    "material": 547,
                    "only_label": 41,
                    "only_material": 0,
                }[key],
            )
        for v in edits:
            self.assertEqual(v["response"], v["only_label"] + v["both"])
            self.assertEqual(v["material"], v["only_material"] + v["both"])
            self.assertEqual(
                v["hint"] + v["missed"], v["response"] + v["hint_no_response"]
            )
        transfer = read("gather_transfer")
        for suffix, k, tag in (
            ("labels", "response", "label"),
            ("material", "material", "material"),
        ):
            rows = {v["method"]: v for v in read("gather_edit_" + suffix)}
            for v in rows.values():
                self.assertEqual(v["seeds"], sum(t[k] for t in edits))
                self.assertEqual(v["tp"] + v["miss"], v["peers"])
                self.assertEqual(v["tp"] + v["extra"], v["predicted"])
                self.assertLessEqual(v["all_seeds_exact"], v["edits"])
            for v in transfer:
                if v["subset"] != tag:
                    continue
                base = rows[v["method"]]
                for key in ("edits", "seeds"):
                    self.assertEqual(base[key], v[key])
                self.assertLessEqual(v["exact"], v["within"])
                self.assertLessEqual(v["within"], v["seeds"])
                if tag == "label" and v["rule"] == "copy":
                    self.assertEqual(v["exact"], base["replay"])

    def test_given(self):
        rows = read("gather_groups_given_111")
        old = {(r["subset"], r["method"]): r for r in read("spatial_ratio_given_111")}
        for r in rows:
            self.assertEqual(r["tp"] + r["conflicts"], r["pairs"])
            if r["method"] in ("solo", "declared"):
                b = old[
                    r["subset"], "given_common" if r["method"] == "solo" else "declared"
                ]
                for k in set(b) & set(r) - {"method"}:
                    self.assertEqual(r[k], b[k])
        (src,) = read("gather_sources_111")
        for r in rows:
            if r["subset"] == "all":
                self.assertEqual(src["same_value"], r["true_pairs"])
                if r["method"] == "call":
                    self.assertEqual(src["within_call"], r["pairs"])
        for v in read("gather_groups_given_pairs"):
            self.assertEqual(v["higher"] + v["lower"] + v["tied"], v["n"])

    def test_generated(self):
        rows = index(read("gather_groups_500"))
        old = index(read("spatial_ratio_500"))
        for (s, m), r in rows.items():
            if m == "common":
                self.assertEqual(r, old[s, m])
            self.assertEqual(
                r["n"],
                sum(
                    r[k]
                    for k in (
                        "valid",
                        "generation_rejected",
                        "relation_rejected",
                        "solver_failed",
                    )
                ),
            )
            self.assertEqual(r["over"], r["raw_over"] - r["fixed"] + r["harmed"])
            f = [
                x
                for x in read("gather_groups_family")
                if (x["support"], x["method"]) == (s, m)
            ]
            for k in ("verified", "exact_verified", "t2", "over", "valid"):
                self.assertEqual(r[k], sum(x[k] for x in f))
        for v in read("gather_groups_pairs"):
            self.assertEqual(v["higher"] + v["lower"] + v["tied"], v["n"])
        req = read("gather_groups_requests")
        for v in read("gather_groups_graph"):
            self.assertEqual(v["known"], v["equal"] + v["different"])
            self.assertEqual(v["proposed"], v["known"] + v["unknown"])
            self.assertLessEqual(v["equal"], v["target"])
            self.assertEqual(
                v["confirmed"],
                sum(
                    t["correct"]
                    for t in req
                    if (v["support"], v["method"]) == (t["support"], t["method"])
                ),
            )
