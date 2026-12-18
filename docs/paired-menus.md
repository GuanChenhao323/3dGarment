# Does combining evidence before selection add new structures?

The [block experiment](caption-blocks.md) found seven opportunities beyond the union of correct parent graphs if a selector could see the answer. To test whether allowing additional choices matters, fix one linear score per option. Compare two feasible sets under the same scores. Use only the already sealed Joint, Caption and Silent logits. This uses two fitted models and does not match the single-model compute budget.

## Identical objective, different support

Use the arithmetic mean of Joint and Caption logits. The product of their local probabilities raised to the power one half induces this additive objective up to constants shared by every complete assignment. Use no calibration, tuning, or rescoring by references. Include the 163 cases lacking descriptions. Both models can contribute their image evidence on those inputs. Repeat the full search with Silent replacing Caption to isolate text at fixed weights. Verify exact agreement of the two full predictions at missing inputs.

- Restricted can choose only the two options actually selected in each group by Joint and Caption. By port conservation, every changed group of a connected exchange block must use the same parent. Choose each block with positive total score improvement over Joint, favoring Joint on ties. If a global action bound is violated, exhaust the legal subsets up to 16 blocks. Record failure above the cap and retain Joint. Check the two parents' scores against the optimum.
- Open allows every fine option in the original menu with the original port and count constraints. Check that the selected plan beats or ties the restricted plan, or report a failed search. SilentOpen uses the same full menu and search algorithm. Neither decoder takes a target count, reference graph, or novelty tag.

## Evaluation

Seal 16 pilot predictions then the full 500 before reference scoring. Keep the previous three disjoint strata and their described subsets. Use the previous graph and exact signed contour metrics. Report paired comparisons with 10,000 design and contour-group resamples at seed 1212. For each recovered graph where both parents fail, test whether **any** two-parent exchange could produce a match using the earlier exhaustive audit. Count the use of additional options separately from proof of their necessity. Report generation failures and all denominators.

Advance Open to drawing if it improves by five or more graphs against both individual models, beats Restricted and SilentOpen overall, and keeps at least Joint's exact contour and both unfamiliar graph counts. A positive effect of additional support requires more graph gains than losses against Restricted, including at least one proven new hit. Otherwise stop extending this particular fusion method. Interpret this as a development screen only.
