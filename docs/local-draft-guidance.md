# Can two generated drafts guide local construction?

Two 8B adapters independently generate boundaries and seam addresses from the same input. They share a backbone. Earlier [agreement on entire candidate graphs](draft-agreement.md) could only rerank a finite list. Here the existing Joint image planner can combine local evidence into a different feasible graph. This is a diagnostic ensemble, with additional inference cost and the original training vocabulary. It does not replace the compute-matched comparison.

## Prediction

Keep Joint image scores, panel slots, occupancy constraints, action budget and exact-cover decoder fixed. Use the 500 sealed development predictions, including all failures. Extract named binary sewn-edge masks from panels and bundles of sewn endpoint indices with orientation for each unordered pair of names, including loops. Sort endpoints and discard operand serialization order. No reference data, coordinates, predicted declarations, or post-projection results provide votes. Accept a vote only from a parsed drawing with unique endpoint uses. Unsupported choices cannot be added to the vocabulary.

- **Local** adds log(2) once per nonempty mask or bundle agreed on by both drafts to every compatible alternative in that slot. No votes on absence or disagreement. An unavailable drawing abstains, so the pair provides no votes. There is no tuning of this weight.
- **Counts** requires agreement only on panel presence or positive pair multiplicity, and rewards all alternatives with that coarse value. **Program** uses the fine votes from the Program drawing alone. **Shift** takes both fine votes from the next development image, wrapping at 500.
- If the original optimum already satisfies every supported vote, retain it. Otherwise decode again. Check constraint satisfaction, score and action reconstruction. Keep solver failures in the denominator. Preserve the raw vote counts, unsupported counts and agreement with the original and final selections.

## Independent grading

Pilot ranks 1–8 and 113–120 and reproduce them exactly before reporting on ranks 1–500. Compare all outputs with the original Joint predictions. Check the 91 wrong panel counts, 69 wrong neighbors, 111 training-unseen signed contours, 42 novel panel multigraphs, and the remaining pre-existing diagnostic groups separately. Use the [presence comparison](presence-mass-results.md) for definitions and paired 95% resampling by design and by signed target graph. Include the 8B Program failure partition by initial complete correspondence. Audit whether incorrect counts or partner structure, even after removing isolated panels, preclude complete correspondence at fixed incidence.

Primary outcome is anonymous panel multigraph recovery. Proceed to downstream drawing if Local improves incidence over Joint and Shift, does not decrease signed order or exact contours over Joint, and does not lose incidence on the 42 novel graphs. Report Counts and Program as tests of whether detailed agreement and a second draft are needed. If the gate fails, do not tune on development targets. Check which votes displaced correct local choices and whether a different source is needed. These diagnostics do not authorize modifying E1 or treating training-novel graphs as outside a drafting library.
