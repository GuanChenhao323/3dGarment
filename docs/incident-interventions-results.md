# S288. Correct declarations recover 26 additional familiar designs

[Protocol](incident-interventions.md) · [Replay](incident-replay.md) · [Grades](../reports/incident_intervention_scores.csv) · [Error types](../reports/incident_intervention_cases.csv) · [Paired changes](../reports/incident_intervention_pairs.csv) · [Comparison with Height](../reports/incident_intervention_contrasts.csv) · [Decision](../reports/incident_intervention_gate.csv)

We intervened only on the 191 Incident drawings with complete initial matches. The other 309 retain their original failures. No new shape or pairing enters this comparison. Attachment supplies the declarations without moving the final drawing. Execution reruns the bounded solver from the autonomous raw drawing. All results below use the same 500 attempted images.

| Intervention | All instructions correct | T2 | Complete T2 | Verified | Joint | Cut failures |
|---|---:|---:|---:|---:|---:|---:|
| Own predictions | 98 | 116 | 90 | 84 | 80 | 71 |
| Attach exact | 191 | 116 | 90 | 84 | 84 | 71 |
| Repair roles | 123 | 127 | 101 | 96 | 91 | 72 |
| Repair amounts | 144 | 123 | 97 | 93 | 91 | 71 |
| Repair all erroneous commands | 191 | 135 | 109 | 106 | 106 | 72 |
| Execute exact | 191 | 135 | 109 | 106 | 106 | 71 |

Attachment gained four joint passes without losses. Execution gained another 22 without losses (+4.40 percentage points, 95% paired interval +1.80 to +7.25). The combined change relative to the autonomous program was +5.20 points (+2.43 to +8.16). Of 25 designs with only operation or donor errors, 11 additional designs passed after role repair. Of 46 with only amount errors, 11 passed after amount repair. Four of the 22 with both error types gained when both were corrected. Replacing even the acceptable approximations did not change joint pass identities.

![Paired outcomes of incident training and command replacement](../paper/incident_pairs.svg)

## Did the new generation method change this effect?

The original Height study gained 26 from executing exact commands (78 to 104). Incident gained the same number (80 to 106). The paired difference between these improvements was 0.00 points (−0.81 to +0.76). The 281 identical action streams had identical outcomes under exact commands. On the 219 changed streams the new planner had four gains and two losses with exact commands. The two-pass difference between the planners remains uncertain with or without access to declarations.

None of the 111 unfamiliar contours passed jointly even under exact execution. Only eight had complete initial correspondence. On the 42 unfamiliar multigraphs, 40 lacked the required initial mapping. One of the two eligible cases passed T2 with complete initial matching under exact execution, yet no case retained complete correspondence after rematching. Changing commands alone cannot recover these missing assignments on the fixed proposals. This leaves a question for a new layout and coordinate model. It does not justify using a privileged panel assignment to report autonomous performance.

**Decision.** Keep Height as the baseline for this comparison. Do not choose between role and amount prediction on the basis of these tied results. The most informative next comparison on new graphs should disentangle omitted or mispaired stitches from geometric assignment loss while generating the panel outlines. The coarse graph count improved on familiar contours only, and exact command execution alone left the unseen cases unresolved.

Code at `44e2d254`. Pilot `a512879c84f29985bd0b5b943e1da07faef95d646ef16760478eaca3117df67a`, full `d47c5d94f6c8f5c5e1b10dd6cbf12e58d765b43675245d81addb256fefdca1ea`. The [figure](../experiments/structure/plot_incident.py) uses only the aggregated tables and is reproduced with `python -B -m experiments.structure.plot_incident`.
