# S326. A fixed numbering intervention on paired 8B development predictions

An [executable four-panel example](../tests/test_reference_order_t2.py) loses T2 with identical physical geometry and the same stitches. The only change is a reversal of the dictionary in the target. The self test on 500 real references is still running at registration. That constructed counterexample is sufficient to motivate this additional comparison independently of its frequency. Keep the original evaluation and the reserved E1 experiment unchanged.

## Scope

Use all 500 historical validation images in their frozen paired order, including rejections. Use the original predicted geometry and stitch indices, the archived projected vertices and the original matching and checking implementation. The input text, reference identifiers, edge ordering, stitches, numerical constraints and baseline results must agree with the [8B fallback study](t2-8b-results.md). Withhold the reserved test. No retraining, generation, projection, reference-guided selection or change to the official matcher.

For both adapters reverse just the enumeration of target panels. Recompute the initial assignment and transfer on the raw drawing. Hold that transfer fixed across each adapter's projected variants. Do not transfer from post-projection geometry. When the complete per-stitch trace agrees with the original, retain all its original grades. Otherwise recompute the full checker on each different final geometry, including unmatched-equality fallback. Replay the first 16 fixed pilot ranks covering two parts of the original ordering before all 500.

## Analysis

Report completeness, T2 and strict (complete T2) in both orders, paired gains and losses, any change of reference seam and all generation failures. Focus on the change in the T2 advantage of Program executing emitted commands versus raw Geometry. Also compare Program with equal length and training lookup on its own coordinates and on the independent geometry generator. Report the number of paired outcomes that change, even if gains cancel losses. This is a development sensitivity analysis. The reversed order is a stress test, not an alternative ground truth. Never select an order by performance.
