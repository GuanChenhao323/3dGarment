# Pooling evidence across stitches lost complete graphs

[Protocol](stitch-risk.md) · [All scores](../reports/riskedge_scores.csv) · [Paired changes](../reports/riskedge_effects.csv) · [Post hoc question](stitch-risk-loss.md) · [Loss changes](../reports/riskloss_scores.csv)

Original is the archived image-conditioned Typed model at seed 1212. Address pools support for each signed stitch across the options for the same panel pair. Read keeps that drawing plan fixed and pools support for operations too. Joint lets that operation score affect plan selection. All four arms returned valid discrete plans for all 500 development images. Subsets overlap the full sample.

| Set | Decision | Both counts | Panel graph | Order and flip | Exact contour | Kind | Donor | Complete ordered request |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 500 | Original | 319 | 308 | 296 | 180 | 212 | 199 | 113 |
| 500 | Address | 304 | 290 | 279 | 160 | 206 | 194 | 111 |
| 500 | Read | 304 | 290 | 279 | 160 | 206 | 193 | 111 |
| 500 | Joint | 302 | 288 | 278 | 161 | 209 | 196 | 111 |
| 111 unfamiliar contours | Original | 34 | 29 | 24 | 5 | 7 | 7 | 2 |
| 111 unfamiliar contours | Joint | 33 | 27 | 23 | 5 | 9 | 9 | 3 |
| 42 unfamiliar panel graphs | Original | 6 | 5 | 4 | 3 | 0 | 0 | 0 |
| 42 unfamiliar panel graphs | Joint | 7 | 4 | 3 | 3 | 0 | 0 | 0 |

Switching from Original to Address changed 131 action streams. Read then changed the emitted operations on just two images. Letting operations affect the plan changed 22 streams relative to Read. On the primary endpoint Joint gained one complete ordered request and lost one relative to Read. The paired image bootstrap interval for the difference was −0.6 to +0.6 percentage points. Compared with Original it gained five graphs and lost 25. The one extra complete request in the 111 did not meet the combined promotion criteria. We stopped before other seeds, continuous drawing and simulation. An unfamiliar training graph can still be inside the component library.

## Did the model at least improve its own loss?

After grading, we specified a check using named panel slots and seam addresses. The two losses each count presence and boundary-mask errors. Signed adds the size of the symmetric difference between the signed stitch sets. Typed adds the average of this difference and the corresponding difference with operation bins and donors attached. Changes are sums over 500 images. Positive numbers mean fewer errors. A substituted stitch can contribute two errors.

| Decision vs control | Loss | Predicted decrease | Observed decrease | Improved / worsened | Panel | Signed stitches | Labelled stitches |
|---|---|---:|---:|---:|---:|---:|---:|
| Address vs Original | Signed | 239.28 | −162 | 61 / 67 | −98 | −64 | −28 |
| Joint vs Original | Typed | 244.67 | −104 | 65 / 68 | −91 | −30 | +4 |
| Joint vs Read | Typed | 5.20 | +45 | 12 / 9 | +7 | +34 | +42 |
| Read vs Address | Typed | 2.00 | −5 | 0 / 1 | 0 | 0 | −10 |

A second implementation enumerated the original candidate probabilities and evaluated the selected emitted events. Its scores agreed with the compiled objectives within 1e−7. The largest contribution to the Joint regression was the panel term. Joint improved the typed loss relative to Read without recovering more complete requests. Both changes relative to Original went against the model's own expected improvement, even under their respective losses. This rules out a mismatch with whole-graph accuracy as the sole explanation. It does not identify the source of the probability error. We discontinue decoding changes using these fixed scores.

## Replay

Use the [Typed paths and twice helper](typed-links-results.md#replay) with the original fits and [interval grades](interval-drawings-results.md#reproduction). Each command below runs the 16-design pilot before the full study. Generation has no reference argument.

```bash
twice scripts/plan_stitch_risk.py "${d[@]}" "$star"
twice scripts/grade_stitch_risk.py "$star" "$paired" "$refs"
twice scripts/audit_stitch_risk_loss.py "${d[@]}" "$star" "$paired" "$refs"
```

On existing artifacts run once with `--replay` for planning and `--published` for each evaluation. Pilot and full receipt prefixes are a0e417df and 81090b72 for generation, eebf0e15 and 91bfae87 for grading, 4dd85c29 and 390533fe for the loss check. The audit stores its results in `stitch_risk_loss_sorted`. An earlier pilot failed exact replay under unordered floating-point summation. Sorting the events changed the predicted improvements by at most 2.85e−14 over 64 comparisons and left every observed count unchanged.
