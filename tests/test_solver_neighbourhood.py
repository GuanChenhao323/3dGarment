import unittest

from sewable.core import RESIDUAL_TOL_MM
from sewable.core.synth import inject_seam_error
from sewable.solver import SolverConfig, solve
from sewable.solver.edit import apply_edit
from sewable.solver.engine import Problem
from sewable.solver.fixtures import bodice_case, skirt_case
from sewable.solver.neighbourhood import dependency_graph, groups, solve_local, violated_ids


def _groups(res):
    return [e for e in res.log if e.get("event") == "neighbourhood"][0]["groups"]


class NeighbourhoodTest(unittest.TestCase):
    def test_dependency_graph_is_bipartite_and_structural(self):
        p, g = bodice_case(dims=False)
        prob = Problem(p, g, SolverConfig())
        con_cols, col_cons = dependency_graph(prob)
        self.assertEqual(set(con_cols), {c.id for c in g.constraints})
        for cid, cols in con_cols.items():
            for col in cols:
                self.assertIn(cid, col_cons[col])
        # the shoulder seam (h:1) does not depend on any sleeve variable
        sleeve_cols = {k for k, pn in enumerate(prob.vidx.col_panel) if pn == "sleeve"}
        self.assertFalse(con_cols["h:1"] & sleeve_cols)

    def test_local_solve_leaves_unrelated_panel_untouched(self):
        p, g = bodice_case(dims=False)
        q = inject_seam_error(p, 1, 5.0)          # shoulder seam front/back
        local = solve(q, g)
        glob = solve(q, g, SolverConfig(local_first=False))
        self.assertTrue(local.converged and glob.converged)
        self.assertEqual(local.moved_mm["sleeve"], 0.0)
        self.assertGreater(glob.moved_mm["sleeve"], 0.0)
        self.assertEqual(_groups(local)[0]["ring"], 0)

    def test_ring_expands_when_smallest_neighbourhood_fails(self):
        p, g = bodice_case(dims=False)
        L = p.edge(("sleeve", 1)).length()
        r = apply_edit(p, g, {"kind": "dimension", "quantity": "underarm", "value": L + 15.0,
                              "define": {"kind": "edge_length", "refs": [["sleeve", 1]]}})
        self.assertTrue(r.converged, r.summary())
        rings = _groups(r)
        self.assertFalse(rings[0]["accepted"])      # ring 0 cannot lengthen the underarm (h:4 pins edge 4)
        self.assertTrue(rings[-1]["accepted"])
        self.assertGreater(rings[-1]["ring"], 0)
        self.assertGreater(rings[-1]["n_vars"], rings[0]["n_vars"])
        self.assertLess(abs(r.pattern.edge(("sleeve", 4)).length() - (L + 15.0)), RESIDUAL_TOL_MM)

    def test_independent_violations_form_separate_groups(self):
        # two garments in one pattern: bodice + gathered skirt; one defect in each
        p, g = bodice_case(dims=False)
        sp, sg = skirt_case()
        p.panels.update(sp.panels)
        p.stitches += sp.stitches
        for c in sg.constraints:
            c.id = "s" + c.id
            g.add(c)
        g.quantities.update(sg.quantities)
        q = inject_seam_error(inject_seam_error(p, 1, 4.0), len(p.stitches) - 1, 6.0)
        prob = Problem(q, g, SolverConfig())
        con_cols, col_cons = dependency_graph(prob)
        seeds = violated_ids(prob, RESIDUAL_TOL_MM)
        self.assertEqual(set(seeds), {"h:1", "sh:0"})
        self.assertEqual(len(groups(seeds, con_cols, col_cons)), 2)
        r = solve_local(q, g)
        self.assertTrue(r.converged, r.summary())
        self.assertEqual(len(_groups(r)), 2)
        self.assertEqual(r.moved_mm["sleeve"], 0.0)


if __name__ == "__main__":
    unittest.main()
