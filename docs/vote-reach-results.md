# Reassignment alone leaves most new graph hits outside the solver's reach

[Protocol](vote-reach.md) · [Results](../reports/vote_reach.csv) · [Selection within 500](graph-vote-results.md)

Vote gained 30 panel multigraphs relative to First. Twenty-two of those graphs admitted a signed sewing order but lacked a complete geometric assignment. All 22 required an increase in panel assignment cost to obtain complete correspondence. In no case could a different edge assignment at the original minimum panel cost suffice.

|Selected group|N|Endpoint test|Direction test|Joint length witness|Correct attached program on some map|Witness and correct program on one map|Projected lengths and program on one map|
|---|---:|---:|---:|---:|---:|---:|---:|
|All|22|4|4|2|2|1|1|
|Requires gathers|20|3|3|1|0|0|0|
|Unfamiliar contour|6|0|0|0|1|0|0|
|Novel panel multigraph|2|0|0|0|0|0|0|

Each cell counts designs, not assignments. Each test can use any one globally consistent signed mapping of sewn addresses. The endpoint test allows each seam to make independent use of the vertex budget. Eighteen designs failed even this relaxation. Among the 20 requiring gathers, **17 failed on gathers alone**, and **13 failed on the other seams alone**. These failure sets can overlap. Two designs passed the direction test but failed when all incident edges had to share their vertices.

The [hard solver](../scripts/free_boundary_lengths.py) minimizes the largest vertex displacement under the transferred reference operations. For disconnected patterns each compatible component pair is tested separately. Components share no panels or constraints, so the selected placements can coexist under the maximum of their radii. We remeasured lengths and motion for every returned witness. This calculation preserves normalized curve shape and fixes sewn chord direction. It permits unsewn lines to turn. It does not test the cutting quality of the witness, T2 or independent rematching.

**Prioritize initial coordinates.** Only two of 22 designs admit a witness within the original 10 mm budget. Of 20 requiring gathers only one admits a witness and none has the complete correct attached program under any legal mapping. Improving coordinates alone would still leave instruction errors. These observations are conditional on a selected set of failures. No result changes the original grade.

Run `python -B -m experiments.structure.vote_reach "$star" "$paired" "$refs" --published` using the S165 archives. Code `ace7dd34`. First two eligible designs `ff33d53c3e97bbc40b580d492d47b8ee94fc972f88fcec7155f4ad32af10268b`. All 500 membership records `4062b24724a5d45bf59c077ec8dfc529afcc3838fe38484e43a9bfdc919e00b2`.
