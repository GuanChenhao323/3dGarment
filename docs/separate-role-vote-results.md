# What does a vote for a gather mean?

A vote for equality needs no number. A vote for a gather at 1.25 may fail to support another gather at 1.30. When the decision maximizes votes for a single command, a common role with a wide range of values can lose to a rarer role with concentrated support. We tested this explanation on the [S42 choices](visual-seam-vote-results.md) before considering another solve.

## Changing only the vote

We reproduced all four previous retrieval results during prediction. **Separate** counts agreement on type and donor before choosing a numerical value. **Locked** takes those two fields from Program and selects only the amount. If no retrieved example supports that role, Locked keeps the original amount. The [S43 protocol](separate-role-votes.md) fixes the contexts, retrieved images, candidate values, geometric correspondence and two previously solved drawings. Fitting, prediction and independent checks use separate stages.

| Policy | Gather type | Full gather | Correct commands | Complete lists | On Program coordinates | On Mode coordinates |
|---|---:|---:|---:|---:|---:|---:|
| Program | 1,055 | 249 | 8,522 | 92 | 84 | 82 |
| Pooled | 552 | 210 | 8,612 | 91 | 81 | 83 |
| Separate | 878 | 242 | 8,489 | 83 | 78 | 80 |
| Separate, exact | 899 | 229 | 8,446 | 85 | 79 | 79 |
| Separate, frequency | 989 | 273 | 8,351 | 79 | 75 | 75 |
| Separate, shifted | 773 | 203 | 8,249 | 69 | 59 | 62 |
| Locked | 1,055 | 293 | 8,577 | 91 | 82 | 82 |
| Locked, exact | 1,055 | 269 | 8,549 | 91 | 82 | 80 |
| Locked, frequency | 1,055 | 285 | 8,567 | 92 | 82 | 81 |
| Locked, shifted | 1,055 | 253 | 8,525 | 91 | 80 | 75 |

The gather columns count successes on 1,300 matched reference gathers. The next column counts correct commands on 10,065 matched seams. The last three count whole designs out of 500. A complete list needs complete independent correspondence. The coordinate columns additionally require verified geometry and satisfaction of the new instructions on the indicated fixed solution. They do not measure a fresh solve.

Separate gained 326 correct gather types in net terms over Pooled, exceeding the threshold of 252. The change corresponds to 65% of the original net loss of 503. It gained 32 correct full gathers. Across all types it lost 123 correct commands and eight complete lists, with no complete-list gains. Support for the mechanism did not translate into an improvement in whole patterns.

Locked improved the number of correct commands by 55 over Program, including 44 gathers. Complete lists gained three and lost four. When attached to the Program solution, it gained zero joint successes and lost two. On the 42 unfamiliar graphs, it raised gather hits from 22 to 34 but still recovered no complete lists. Neither primary reader met the execution criterion. We keep Program.

[Scores](../reports/role_votes.csv) · [Paired changes and intervals](../reports/role_vote_pairs.csv) · [Decision](../reports/role_vote_gate.csv)

## Could a perfect selector rescue the missing designs?

We used the independent reference in a **post hoc** check on the 179 completely matched designs. For each output pool, a whole-list selector can choose any one list for a design. A seam selector can choose any available command separately at each stitch. Joint success on the existing Program drawing requires that the same command pass the reference and the fixed drawing at each stitch. Each column is maximized separately.

| Available lists | Whole lists correct | Lists correct with seam selection | Joint, whole lists | Joint, seam selection |
|---|---:|---:|---:|---:|
| Program alone | 92 | 92 | 84 | 84 |
| Add Locked | 95 | 95 | 84 | 84 |
| Program and four Locked policies | 98 | 99 | 84 | 84 |
| All 15 policies from S42 and S43, excluding Raw | 104 | 111 | 84 | 86 |

Only 87 Program drawings pass geometric verification. Choosing every stitch with access to the answer adds at most two joint successes on those coordinates. Choosing among the complete lists adds none. A policy choosing only among the existing lists on fixed Program drawings therefore cannot produce the desired five additional successes. This [bound](../reports/role_vote_capacity.csv) says nothing about a reader that changes the geometry or a different source of commands. The next useful test should change what the generator can draw or solve and keep the same independent checks.

## Reproduction

Start with the [S42 archives](visual-seam-vote-results.md#reproduction). Use the same six-element server array and run from the repository root.

```bash
s=experiments/structure
PYTHONHASHSEED=94 "${cpu[@]}" "$s/separate_role_votes.py" "${args[0]}" "${args[1]}" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_role_votes.py" "${args[0]}" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/role_vote_capacity.py" "${args[0]}" "$star" "$paired" "$refs" --published
```

For a fresh S43 run, use seed 43 and omit `--published` on the first command. Run the second command with `--first` and then without either flag. The capacity audit reads sealed cases. Revision e9cc082d produced prediction receipts f1aeb855 and 0785db99. Revision e01f4d60 gave grading receipts ba083e5d and b5017f00. Revision 672f696f checked the choice bounds. Only aggregate counts are published.
