# Every rejected interval already exceeded the deviation limit before projection

[Protocol](free-run-guard.md) · [Counts](../reports/free_run_guard.csv) · [Independent fit](../experiments/structure/audit_free_run_guard.py)

Across 500 drawings, the Geometry donor suggested 96 edits on 48 designs. The independent Bernstein fit reproduced the original guard counts per design and the accepted control points. It sampled the original curves using scalar evaluation, solved for the two free cubic controls by pseudoinverse and measured initial and final deviations at corresponding normalized arc lengths. Increasing the sampling grid from 257 to 513 points per curve and from 513 to 1,025 comparison positions changed no decisions.

| Request | Total | Already outside 3 mm before projection | Failed only after | Median initial error among blocked intervals |
|---|---:|---:|---:|---:|
| Fewer pieces | 42 | 42 | 0 | 19.934 mm |
| More pieces | 54 | 27 | 0 | 17.918 mm |
| Both | 96 | 69 | 0 | 18.518 mm |

All 69 rejected intervals also failed after solving. Each contained a turn of at least 45 degrees at a preexisting boundary. The diagnostic measures tangent changes on the generated input. It does not establish that every possible representation must fail. Of the 27 that passed this screen, two were later withheld for cutting. On the ten S117 edge failures the screen blocked 11 of 12 requests, including nine of ten requests to add segments.

Changing post-solve knot motion alone cannot fix the first failure. The [next comparison](preserve-free-knots.md) keeps existing corners and adds only missing breakpoints. Run `experiments/structure/audit_free_run_guard.py ROOT` after S119, adding `--published` for a sealed replay.
