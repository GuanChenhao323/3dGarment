"""Reconcile anonymous interface aggregates with their frozen controls."""

import unittest

from tests.test_completed_tables import exact, rows, table


class Interfaces(unittest.TestCase):
    def test_rank(self):
        t = table("panel_interface_topology", 18)
        a = table("panel_interface_ranking", 18)
        prev = table("panel_path_topology", 18)
        for key, r in t.items():
            group, mode, _ = key
            old = t[group, "base", ""]
            self.assertLessEqual(r["added"], 64 * r["n"])
            self.assertEqual(
                r["n"],
                r["exact"] + sum(v for k, v in r.items() if k.startswith("miss_")),
            )
            for k in ("resize", "rebound", "bypass"):
                self.assertLessEqual(r[k], r["added"])
                self.assertLessEqual(r["picked_" + k], min(r[k], r["changed"]))
                if mode == "locked" and k != "bypass":
                    self.assertEqual(r[k], 0)
            for k in ("exact", "oriented", "both", "serial", "degrees", "masks"):
                self.assertEqual(r[k], old[k] + r["gain_" + k] - r["loss_" + k])
                self.assertEqual(r["any_" + k], old["any_" + k] + r["new_" + k])
                if mode == "base":
                    self.assertEqual(r["any_" + k], prev[key]["any_" + k])
                    self.assertEqual(r[k], prev[key][k])
            q = a[key]
            for k in ("exact", "oriented"):
                hits = [q[f"{k}_top{i}"] for i in (1, 2, 4, 8, 16, 32, 64)]
                self.assertEqual(hits, sorted(hits))
                self.assertEqual(hits[0], r[k])
                self.assertLessEqual(hits[-1], r["any_" + k])
                self.assertEqual(q["any_" + k], r["any_" + k])
                self.assertLessEqual(
                    q["new_" + k + "_top8"], min(hits[3], r["new_" + k])
                )
            for k in ("serial", "both"):
                self.assertEqual(q["uncapped_" + k], r["any_" + k] + q["pruned_" + k])
                self.assertLessEqual(q["uncapped_" + k], r["n"])
                if mode == "base":
                    self.assertEqual(q["pruned_" + k], 0)
            self.assertLessEqual(q["uncapped_serial"], q["uncapped_both"])

    def test_drawings(self):
        t = table("panel_interface_topology", 18)
        d = table("panel_interface_drawings", 18)
        prev = table("panel_path_drawings", 18)
        for key, r in d.items():
            g, m, _ = key
            if m == "base":
                self.assertEqual(r, prev[key])
            for k in ("n", "exact", "oriented", "changed"):
                self.assertEqual(t[key][k], r[k])
            for k in ("complete", "verified", "t2", "exact_verified"):
                self.assertEqual(
                    r[k], d[g, "base", ""][k] + r["gain_" + k] - r["loss_" + k]
                )
                self.assertLessEqual(r["gain_" + k] + r["loss_" + k], r["changed"])
        p = rows("panel_interface_pairs")
        self.assertEqual(len(p), 120)
        self.assertEqual(
            len({(r["support"], r["method"], r["metric"]) for r in p}), 120
        )
        for r in p:
            a = d[r["support"], r["method"], ""]
            b = d[r["support"], r["control"], ""]
            k = r["metric"]
            self.assertEqual(a["n"], r["higher"] + r["lower"] + r["tied"])
            self.assertEqual(round(1e6 * exact(r["higher"], r["lower"])), r["p_ppm"])
            if k.endswith("_ppm"):
                self.assertLessEqual(abs(a[k] - b[k] - r["ppm"]), 1)
            else:
                self.assertEqual(a[k] - b[k], r["higher"] - r["lower"])
                self.assertEqual(round((a[k] - b[k]) * 1e6 / a["n"]), r["ppm"])
