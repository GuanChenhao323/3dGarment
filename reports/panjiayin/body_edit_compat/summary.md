# A2 native body and design-value metadata adapter

170 input garments; 116 body tasks; 54 unsupported garments; 348 method-task records.

| method | n | strict success | accepted | execution errors | p95 seconds |
|---|---|---|---|---|---|
| GN_local | 116 | 62 | 62 | 54 | 0.908582 |
| B1 | 116 | 61 | 46 | 54 | 0.415916 |
| B2 | 116 | 62 | 62 | 54 | 2.92256 |

Error messages/counts: {'ExprError: expression must be a string of at most 500 characters': 162}.
All errors remain failed tasks. The adapter copies existing pattern.meta.body into graph.meta.measurements; design parameter dictionaries are unwrapped to their existing v values; body expressions, units, geometry and shared evaluator remain unchanged. The benchmark scales each measurement independently by its documented 0.97–1.05 factor, including derived fields; this is an API exercise, not a physiologically consistent body-shape change. No frozen-set or all-edit-family claim.
