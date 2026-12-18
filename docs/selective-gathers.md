# When should the solver execute a generated gather?

The [partial executions](exempt-seams.md) yielded 75 verified designs with Add ease and 76 with Full, but 17 and 140 newly failing matched seams, respectively. The [previous instruction comparison](paired-policy-disagreement.md) located 115 of the 140 at predicted gathers where the training table proposed another type. Test a design-level choice between two already projected drawings. The choice sees the predictions, never their alignment to a reference.

## Fixed rules

- **Agreement**, the primary selector, uses Full if every generated gather is also a gather with the same donor in Procedure. Ignore its amount, accept additional lookup gathers and leave every emitted instruction unchanged. Otherwise use Add ease. This tests corroboration of the decision to gather, without requiring numeric consensus.
- **Feasible** uses Full if every emitted operation in its solution has residual at most 3 mm and the program is nonempty. This rule uses no lookup. **Both** requires both conditions.
- **Add ease** and **Full** bound these policies as constant choices. On a drawing without an emitted gather, their vertices must coincide. On rejection all policies fail. No candidate may borrow a vertex from another candidate. No additional solver runs, tuning or access to score fields during selection. Feasible and Both can require two solves on new inputs. Agreement can decide before solving.

## Audit

First check eight and then seal 500 decisions from the original development split. After sealing, replay the same frozen scores as the partial execution study. Verify feasibility against the original self-check. Report the number of affected designs, matched repairs and harms, T2, verification, mean panel IoU and stitch F1. Show changes against both constant policies and 95% paired design bootstrap intervals (10,000 resamples at seed 1212). Report harm totals and designs with harm by initial completeness, isolating rejections. The strata are unavailable to the selector. Audit recovery of all emitted instructions and satisfaction of the emitted program for the additional verified designs. A previously observed gain in verification need not imply a correct program.

The descriptive target is to retain every Full verification and at least halve its 140 harms without lowering its T2 count. Check whether any policy obtains the additional verification over Add ease, and at what cost in new failures. Do not infer unseen performance from a single additional success. If no selector meets this target, identify the conflicting choices before changing the geometry solver. This exploratory analysis reuses previously inspected development cases and leaves the reserved protocol untouched.
