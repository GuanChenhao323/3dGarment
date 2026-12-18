# Can description changes be confined to coherent parts of the drawing?

The [fixed-weight study](silent-caption.md) gave five graph gains and four losses on the 43 described designs with new contours on familiar graphs. Caption recovered four Joint errors and lost nine Joint successes there. Test which of those corrections survive if only a supported local change can override Joint. This follow-up is exploratory. Reuse all sealed inputs without fitting any parameter.

## Blind edit rule

Use the [port equalities](port-exchanges.md) to split differences **between Joint and Caption** into minimal blocks. A block may change multiple panels and link bundles. Look at the prediction of the frozen Caption model with text absent (Silent) on these same groups. Apply a whole block from Caption to Joint if and only if Silent agrees with Joint on the relevant old choices.

- Fine requires agreement on every changed option including masks, addresses and directions.
- Graph requires agreement on each changing presence or multiplicity, using named groups. When the block changes no graph coordinate, require Fine agreement. This is the primary rule.
- Wrong uses the same Graph rule on differences between Joint and the rotated-caption plan.

Skip edits on all cases without text. Recompile after the union of accepted changes. If the joint token, live pointer or minimum stitch constraints fail, retain Joint and count the fallback. Unavailable parents also retain Joint. No ground truth or novelty tags enter the rule.

## Paired audit

Pilot and then replay on all original ranks. Report original controls and new outcomes for all 500 and for each of the three disjoint novelty strata with and without restricting to described images. Score every attempt. For Graph, separate preserving a Joint success lost by Caption, recovering a Joint miss on which Caption succeeded and creating a hit neither parent had. Report whether any choice of blocks can attain the correct anonymous graph. Enumerate all subsets of graph-changing blocks up to 12 such blocks, checking the original compilation limits. For an infeasible subset, also consider graph-neutral blocks that may change feasibility. Cap enumeration at 4096 attempts per design and label unresolved cases. This is a reference-informed diagnostic. Do not use the witnesses for selection.

Advance Graph to common geometry only if it gains at least five multigraphs over both Joint and Caption, outperforms Wrong and Transfer, and loses neither exact contours overall nor multigraphs in either unfamiliar stratum against Joint. Assess Fine as a sensitivity analysis. If the reference-informed ceiling adds fewer than five hits to the union of both parents even counting unresolved cases, set aside further block selection between these two predictions.
