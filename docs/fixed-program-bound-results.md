# What remains possible on the original assignment?

The fixed E result independently reproduces the [earlier projection bound](guarded-autonomous-results.md). Here we also vary the reader at each seam and separate errors in the role from errors in the number.

[Protocol](fixed-program-bound.md) · [Reader counts](../reports/fixed_command_counts.csv) · [First failures](../reports/fixed_command_stages.csv) · [Interventions](../reports/fixed_command_options.csv)

Joint requires a complete initial match, correct instructions on that match and successful execution under independent and predicted checks. On 500 development inputs, only 126 Program and 141 Geometry drawings have a complete initial match. All counts keep the original 500 inputs.

| Frozen drawing and reader | Correct roles | Correct commands | Relaxed upper bound | Observed Joint |
|---|---:|---:|---:|---:|
| Program E | 96 | 67 | 64 | 64 |
| Program P | 83 | 64 | 61 | 58 |
| Geometry G | 97 | 70 | 68 | 63 |
| Geometry C, second pass | 111 | 72 | 71 | 69 |

We enclose each edge's possible length under the 10 mm per-vertex L1 budget with fixed absolute controls and pinned arc endpoints. Each pair has to admit two lengths satisfying both sets of residuals. Intersecting the half planes and the length box gave the same decisions as the analytic check. Shared vertices can only tighten these independent boxes. Since all 64 survivors for E already succeed, changing only the endpoint optimizer cannot increase E's Joint count under these assumptions.

Among 126 initially complete Program drawings the first failures are role or physical donor (30), then number (29), then reference length support (3). Of the 12 verified drawings without Joint success, nine miss a role and three a number. Even allowing an oracle to select E or P separately at each address leaves only two of those twelve potentially recoverable.

| Drawing | Either whole reader | Per stitch | Perfect numbers on primary roles | Perfect instructions |
|---|---:|---:|---:|---:|
| Program | 67 | 67 | 79 | 94 |
| Geometry | 75 | 75 | 82 | 104 |

These are upper bounds with the original assignment held fixed. Allowing any signed assignment previously gave 95 and 106 reference-length survivors. Stop the solver-only and E/P selection branches for E. Compare new estimators with [Contour plus Tight](symmetric-execution-results.md), which already achieves 68 on Program and 71 on Geometry by changing the numbers. The remaining numerical opportunity for Program is at most eleven over that control.

Run `python -m experiments.structure.fixed_program_bound VAL ADDR REFS ROOT` with the [signed panel inputs](signed-panel-reach-results.md) and the reader archives. Append `--published` to verify. Code 1fc6e0a2, first eight `d9c17bcc9c396dc63896bbdd38358bd7767d099ff0051d15fffb313d72d30ac7`, all `3063d3cc43564bd29bbacb72ae3b14467ef4a46526c24fb121c1aff1b3930e71`.
