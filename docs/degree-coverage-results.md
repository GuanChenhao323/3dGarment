# A wider range of degrees did not recover additional programs

[Protocol](degree-coverage.md) · [Verification](degree-coverage-verification.md) · [Totals](../reports/degcover_counts.csv) · [Changes](../reports/degcover_pairs.csv) · [Transitions](../reports/degchanges_flow.csv) · [Decision](../reports/degcover_gate.csv)

Each decoder kept four feasible alternatives on all 500 images. The first plan is shared. A reference checks whether **any** of the four matches. Each column permits a different proposal. Program requires the correct type, donor and amount on one signed sewn order under the training lookup. These are structural tests without generated coordinates or a T2 assessment.

| Population | Proposal rule | Degree assignment | Graph | Signed order | Exact contour | Program |
|---|---|---:|---:|---:|---:|---:|
| 500 | First only | 316 | 316 | 301 | 177 | 100 |
| 500 | Original | 391 | 375 | 350 | 209 | 106 |
| 500 | Presence | 394 | 378 | 352 | 212 | 106 |
| 500 | Degree | 400 | 378 | 353 | 210 | 106 |
| 111 unfamiliar | Original | 58 | 54 | 39 | 10 | 2 |
| 111 unfamiliar | Degree | 59 | 55 | 40 | 11 | 2 |
| 42 novel | Original | 16 | 14 | 8 | 5 | 0 |
| 42 novel | Presence | 15 | 14 | 8 | 5 | 0 |
| 42 novel | Degree | 17 | 14 | 8 | 5 | 0 |

Degree exposed 2,578 additional slot states beyond the first plan, compared with 2,268 for Original. This counts distinct degrees or absences per slot per design. On the novel subset the count rose from 238 to 293. The anonymous degree test gained one design there. Graph and signed-order tests each gained one and lost one. Degree did not beat Presence on either registered comparison and did not reach the selector threshold.

Across all 500 inputs the seven new graph hits required a change to the local degree options. Each of their Original lists failed the relaxed degree assignment test. All four lost graph hits still had a feasible degree assignment in Degree, without a proposal connecting the panels correctly. This illustrates why increasing local diversity alone can discard useful combinations. Against Original, the set of 106 full program hits stayed identical. The [next diagnostic](order-command-distance.md) asks how many operations remain wrong on correctly structured proposals.

## Receipts

Single-threaded prediction 297a5a17 took about 25 minutes on the research server, including initialization. The 8-image pilot e87b538f was reproduced in the 500-image selection 97341b79. The independent decoder verified 6,000 proposal records and compared 45,318 available alternatives, including the chosen proposals themselves. Pilot grades e4bb169a, full grades 6d069212. Follow the [replay commands](degree-coverage-verification.md).
