# Early construction removes most of the gap in feasibility

[Training](shared-budget.md) · [Stage protocol](motion-stages.md) · [Scores](../reports/motion_stages_scores.csv) · [Paired intervals](../reports/motion_stages_pairs.csv) · [Transitions](../reports/motion_stages_transitions.csv)

The models drew 500 patterns with the same image-generated plans, pairs and executable commands. We measured 13,992 generated stitches at each stage. No drawing or projection was missing. A witness is a simultaneous solution to **the model's own length requests** under a 10 mm L1 displacement limit per vertex. For the neutral and linked drawings we test the allowance separately from each stage's starting coordinates. These are two feasibility checks. We apply the actual projection only to the linked drawing. Construction itself can move vertices farther than 10 mm.

| Training | Neutral witnesses | Linked witnesses | Linked already passes | Actual projection passes |
|---|---:|---:|---:|---:|
| Free | 158 | 476 | 415 | 475 |
| Independent | 185 | 477 | 422 | 476 |
| Shared | 182 | 478 | 422 | 478 |

No neutral drawing already met every request. Adding a penalty that budgets each incident edge independently gained 36 witnesses and lost nine against Free (+5.4 percentage points, paired 95% interval +2.8 to +8.0). Shared gained 34 and lost ten (+4.8, +2.2 to +7.4). On the prespecified Shared versus Independent comparison, 17 gains and 20 losses gave **−0.6 points [−3.0, +1.8]**. The shared allowance did not establish an advantage. Single-seam bounds excluded 264 Shared and 265 Independent drafts. The joint check alone excluded a further 54 and 50. This second count also reflects closure and unsewn edges.

## What changed during construction?

All 158 feasible neutral Free drafts remained feasible after construction. Another 318 became feasible, of which 317 passed after projection. For Independent and Shared, 292 and 296 gained feasibility and none lost it. Only one design separated Shared and Independent on linked feasibility (+0.2 points, 0 to +0.6). The actual projection gained two against Independent and lost none (+0.4 points, 0 to +1.0).

Shared left fewer individual seams outside tolerance than Independent on the neutral draft (9,632 versus 9,886). After projection Shared still had one fewer violation (119 versus 120), yet its summed excess above tolerance was greater (7,701 versus 7,470 mm). Neither measure verifies a target operation, confirms the partners or tests cutting. The large change from neutral to linked is descriptive. It includes the extra freedom of rebuilding the contours.

**Decision.** Retain Independent as a control. Do not attribute any downstream differences to a demonstrated benefit of sharing allowances. Further optimization of feasibility alone can recover at most 22 additional all-length passes for Shared on its current executable commands. Independent target scoring decides whether any of the drawings improve.

## Replay

Use the [private inputs](redraw-replay.md) including the completed Joint predictions. Run on one CPU thread. The training programs verify existing weights on replay. The other commands below verify sealed runs. For a fresh run omit `--published` and add `--full` to the motion stage command.

```bash
python -B -m experiments.structure.train_shared_budget "${d[@]}" "${heads[0]}" "$rc/small" "$vec/small" "$star" --small
python -B -m experiments.structure.train_shared_budget "${d[@]}" "${heads[0]}" "${heads[1]}" "${heads[2]}" "$star"
python -B -m experiments.structure.draw_shared_budget "${d[@]}" "${heads[@]}" "$star" "$paired" --published
python -B -m experiments.structure.motion_stages "$star" --published
```

Training code `486d6e38`. Drawing code `d43f859b`. Feasibility analysis `0d51d379`.

| Archive | Pilot SHA-256 | Full SHA-256 |
|---|---|---|
| Fit | `05d9e5caa902ecf999aecbad0a8a7eb7b773f357f84c3c8faf81c9c6b5f60c75` | `27f6bc228b568bc1d0bfee43414ad01dc83b877e663ef1f51ad72f3c84768df1` |
| Predictions | `13a81757aedf2d9f057e6b293ebdf951ccf436331d1ad737b6d5f9627fa1e77a` | `e0d917700f8968170efa5467cb8f7dd1f29dc4aeba867d340e914ea29bd975a6` |
| Stages | `382d4f2e42d6510f5c5c3040bfe7db9523578a1542f89e9f84fbbcf51436305b` | `1f91d3eb75163713841a9107c3952a6ce4e97187fbf2e59255b836a91ee352e4` |
