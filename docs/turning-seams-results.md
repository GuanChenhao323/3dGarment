# Which constraints prevent a correct program from sewing?

[Starting point](contact-image-results.md) · [Diagnostic protocol](contact-obstructions.md) · [Rotation protocol](turning-seams.md)

Among 500 image-conditioned Coupled drawings with the Partners layout, 78 allowed an exact cyclic correspondence with all directions and numerical commands correct. A cyclic correspondence preserves the order of positions and the signed partners. It need not agree with the unrestricted geometric assignment used for scoring.

## Assignment and length are separate losses

| Generator | Exact with program | Missing geometric correspondence | Failed T2 after complete match | Later loss | Verified with program |
|---|---:|---:|---:|---:|---:|
| Coupled | 78 | 10 | 13 | 1 | 54 |
| Local | 82 | 12 | 13 | 1 | 56 |

On each of the ten and twelve incomplete matches, we froze the geometric panel permutation and allowed any cyclic choice of starting edges. In every case this already ruled out a correct signed structure. A change to the edge assignment alone could not recover that structure under those panel assignments. This comparison does not identify whether the panel shapes, ambiguous panel identities or the matching cost caused the disagreement. We left the original scores unchanged. [Assignment outcomes](../reports/contact_obstructions.csv)

For the 13 T2 failures in each row we minimized the maximum L1 motion required to satisfy the predicted requests, the independent declarations and both together. The original solver keeps stitched chord directions fixed, resolves closure through shared vertices and permits unstitched straight edges to turn. It preserves normalized curve shape. No joint 10 mm witness existed under these restrictions.

| First exclusion for the combined requests | Coupled | Local |
|---|---:|---:|
| An isolated pair even with chord rotation | 3 | 4 |
| An isolated pair with fixed directions and restricted curve motion | 1 | 1 |
| Remaining shared constraints in the fixed-direction solver | 9 | 8 |

Predicted requests alone and reference declarations alone gave the same counts for each generator. This concerns totals and does not imply that individual requests agreed. The [radius table](../reports/contact_radius.csv) counts operation occurrences in the combined problem twice when a predicted and a reference constraint coincide. The three isolated predicted failures on Coupled involved two equalities and one gather.

## Turning stitched chords

We preserved the original predictions, panels and 10 mm L1 allowance. For chord endpoints A and B, a Bézier control has fixed complex coordinate z = (C − A)/(B − A). Moving the endpoints by u and v changes the control by (1 − z)u + zv. The displacement of every curve point is a convex combination of control displacements, including those of the endpoints. Constraining each of these motions suffices to bound the entire curve. The transformed length is proportional to the norm of the new chord. We solve up to five linearizations at the updated chord directions, always measuring displacements from the original drawing. The acceptance test uses actual lengths. The linearization can fail even when a valid curved solution exists.

If the original projection already satisfied all of its own requests we kept it. Otherwise we tried a new placement when the isolated bound allowed it. Fixed reapplies the direction restrictions and Turn lets lines and Bézier edges rotate. Both freeze arc shape and permit translation. Only a complete measured witness with no additional cut problems relative to the raw drawing can replace the archived result. Independent scoring holds the original geometric correspondence fixed before checking the new one.

| Rule | Placement | Own rules | T2 | Verified | Verified with program | Cut failures | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Predicted | Archived | 152 | 116 | 78 | 75 | 67 | .741835 | .760736 |
| Predicted | Fixed | 157 | 117 | 78 | 75 | 67 | .741793 | .760736 |
| Predicted | Turn | 166 | 120 | 80 | 77 | 68 | .741908 | .762223 |
| Mode | Turn | 149 | 115 | 83 | 65 | 67 | .741431 | .761367 |
| Equality | Turn | 140 | 108 | 65 | 37 | 72 | .739336 | .760486 |

All rows retain 500 inputs. With predicted commands, 152 already passed their own requests and 283 failed the isolated bound. Of 65 remaining attempts, Turn accepted 14, had 32 infeasible linearizations and reached the five-step limit on 19. It fixed 4,743 originally failing matched seams and introduced 90 errors, versus 4,730 and 90 in the archived result. Three of the 13 complete T2 failures satisfied their own requests under Turn. Two passed independent verification. Both net gains in verified full programs came from these cases (+0.40 points, 95% interval 0 to +1.28 across 325 contour groups). No design in the 111 unseen contours verified.

The extra cut failure relative to the archive was possible because the guard compares the candidate to the raw drawing. A defect removed by the earlier solver can persist. The gain was less than five designs and the cut count rose, so we retain the archived solver. Under Turn, predicted commands gained 12 verified full programs over mode without a loss, but geometric verification gained four and lost seven. These are exploratory development comparisons.

[Counts](../reports/turning_scores.csv) · [Paired changes](../reports/turning_pairs.csv) · [Outcomes of attempts](../reports/turning_steps.csv) · [Decision](../reports/turning_gate.csv)

## Replay

Use the [research environment](heldout-choice-replay.md#commands-on-the-research-server) and completed [S27 inputs](contact-image-results.md#reproduction). The three commands run sequentially. On an existing completed archive replace each pair of pilot and full runs with one invocation using `--published`. The generator takes no references.

```bash
s=experiments/structure
twice() {
    "${cpu[@]}" "$@" --first
    "${cpu[@]}" "$@"
}
twice "$s/contact_obstructions.py" "$star" "$paired" "$refs"
twice "$s/draw_turning.py" "$star" "$paired"
twice "$s/grade_turning.py" "$star" "$paired" "$refs"
```

| Stage | Code | Pilot | Full |
|---|---|---|---|
| Obstructions | 2a546125 | 204b0b74 | 8753b93c |
| Alternative coordinates | 49a4743a | f7918c20 | 84b9caf8 |
| Verification | 20d31277 | 975b7cb2 | c87955f5 |

The first attempted full run at e11f6169 stopped before rank 78 was written because HiGHS returned an unknown model status. Revision 49a4743a retries a numerical failure with an interior-point solve on the same linear constraints without presolve. The 85 earlier outputs, including pilot cases outside ranks 1–77, were identical after restart. Neither method recorded an unresolved status after the retry. The interrupted run did not enter the aggregate reports.
