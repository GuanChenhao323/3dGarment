# A2 synthetic editing

200 garments; 2400 method-task observations.

| method | family | n | strict success | benchmark success | accepted | mean displacement mm | max displacement mm | p95 runtime s |
|---|---|---|---|---|---|---|---|---|
| GN_local | body | 200 | 200 | 200 | 200 | 1.03615 | 17.1158 | 0.00860814 |
| GN_local | gather_ratio | 50 | 50 | 50 | 50 | 3.08776 | 26.4678 | 0.0036434 |
| GN_local | lengthen_sleeve | 150 | 150 | 150 | 150 | 1.94762 | 29.4846 | 0.0308283 |
| GN_local | vertex | 200 | 200 | 200 | 200 | 0.476558 | 11.9062 | 0.0111724 |
| GN_local | widen_hem | 200 | 183 | 183 | 183 | 0.909933 | 12.3153 | 0.0782245 |
| B1 | body | 200 | 200 | 200 | 181 | 1.05162 | 34.1647 | 0.0165744 |
| B1 | gather_ratio | 50 | 50 | 50 | 50 | 3.07889 | 52.8839 | 0.00422982 |
| B1 | lengthen_sleeve | 150 | 150 | 150 | 150 | 2.47623 | 31.2004 | 0.0411937 |
| B1 | vertex | 200 | 200 | 200 | 200 | 0.546093 | 11.9062 | 0.0186888 |
| B1 | widen_hem | 200 | 183 | 183 | 183 | 0.938861 | 24.6159 | 0.162342 |
| B2 | body | 200 | 200 | 200 | 200 | 1.03674 | 17.1158 | 0.0195106 |
| B2 | gather_ratio | 50 | 50 | 50 | 50 | 3.08776 | 26.4678 | 0.00236317 |
| B2 | lengthen_sleeve | 150 | 150 | 150 | 150 | 1.98203 | 16.0166 | 0.2701 |
| B2 | vertex | 200 | 200 | 200 | 200 | 0.490053 | 11.9062 | 0.0229136 |
| B2 | widen_hem | 200 | 183 | 183 | 183 | 0.91315 | 12.3109 | 0.0340051 |

## Failure interpretation
All 17 failures per method are mirror-family widen_hem tasks targeting front_r edge 5. The new target conflicts with the unchanged front_hem hard dimension through the mirror constraint. Retain these as inconsistent edit requests, not failures on a feasible target. GN reports stalled; B1/B2 max_iter. On the remaining 783 tasks, all three methods meet residual/pin success. B1 has 19 additional body tasks rejected as moved_too_much despite satisfying residuals. Overall strict success 783/800 (97.875%) each; acceptance GN/B2 783/800 and B1 764/800 (95.5%).
Body tasks use explicitly synthetic identity measurement expressions; they do not establish real-body refitting.
