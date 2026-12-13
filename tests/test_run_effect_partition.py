import unittest
from collections import defaultdict

from tests.test_completed_tables import rows, table


class Partition(unittest.TestCase):
    def test_groups(self):
        common = table("common_start", 48)
        full = table("run_pool_whole", 48)
        bounds = table("run_ratio_bounds", 24)
        groups = defaultdict(dict)
        data = rows("run_effect_partition")
        self.assertEqual(len(data), 144)
        for row in data:
            tag = row["support"]
            m = row["method"]
            k = row["metric"]
            groups[tag, m, k][row["subset"]] = row
            n = bounds[tag, "all", ""]["has_fail_50"]
            self.assertEqual(
                row["eligible"], n if row["subset"] == "conflict" else row["n"] - n
            )
            for control in ("post", "pool"):
                hits = row["gain_" + control]
                loss = row["loss_" + control]
                self.assertEqual(row["local"] - row[control], hits - loss)
                self.assertLessEqual(hits + loss, row["eligible"])
                self.assertLessEqual(row["gain_both"], hits)
        self.assertEqual(len(groups), 72)
        for (tag, m, k), group in groups.items():
            self.assertEqual(set(group), {"conflict", "rest"})
            for column, value in (
                ("post", common[tag, "post", ""][k]),
                ("local", common[tag, m, ""][k]),
                ("pool", full[tag, m + "_pool", ""][k]),
            ):
                self.assertEqual(sum(r[column] for r in group.values()), value)
