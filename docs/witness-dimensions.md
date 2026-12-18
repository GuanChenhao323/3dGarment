# Is the exact-plan correspondence failure a size or a shape problem?

Start from the [exact-plan intervention](exact-witness-results.md). The training vocabulary can cover 42 of 42 novel panel graphs with reference assistance. Supplying even the correct signed plan directly gave only five complete initial matches. Correct declarations before closure reduced necessary endpoint exclusions, but do they preserve the panel identities that the geometry matcher actually sees?

This is an intervention on **provided plans** with reference access on 42 development designs with training-unseen panel graphs and their original 42 size-matched familiar controls. The pairs are imperfect complexity matches. Keep the original pilot of two pairs. No change to inference, projection, E1 or the independent matching rule.

## Arms

Use the sealed pre-projection drawings with separate predicted instructions, equality only, correct declarations, gathers only and cyclically shifted declarations. Change only the predicted-instruction drawing for the remaining diagnostics. Each panel is represented by its total analytic perimeter in mm and its complete curve geometry normalized by that perimeter. This includes controls, arc radii, relative lengths, aspect and orientation in the panel frame. Use the supplied serialization to identify the correct panel. Keep the stitch graph, generated panel order and generated names.

* Global multiplies all panels by one positive ratio of summed target to predicted perimeter.
* Size changes each perimeter to the correct one with predicted normalized geometry. Shift assigns the same log-scale corrections cyclically to the next panel in stream order.
* Order sorts the original predicted perimeters and reassigns them by the reference ordering. Stable ties use stream order. No target magnitude is assigned. This tests access to ranks using the same total and multiset of predicted sizes.
* Shape uses each target's normalized geometry with the corresponding predicted perimeter.
* Both supplies the target geometry at every generated address. This positive control can expose geometric ties. Do not break them using names.

Sizes and shapes are complementary interventions, neither a general lower bound nor a realizable image-only predictor. Compare complete match by independent geometric reassignment, IoU, Chamfer, stitch F1, panel assignment preserving all sewing incidences before edge assignment, and cut failures. Count designs with one or two panel address disagreements separately from more diffuse ones. Also check all directed residuals at the known supplied addresses at 3 mm. Separate this from errors on the matches recovered independently. No success here is a post-solve verification.

## Decision before grading

On the novel 42, if Size gains at least five net complete matches over both the original and Global, and beats Shape, test panel sizing first. If Order recovers at least half of that net gain relative to the original, prefer relative ordering supervision. If Shape instead gains at least five over both Size and the original, prioritize within-panel geometry. If neither, first inspect interactions with Both and where panel assignment or edge assignment loses the match. In every case check the direction on the familiar controls and flag any increase in cuts or reference length violations. If correct declarations recover at least five net matches without raising the cut count, prioritize the corresponding learned intervention over an oracle dimension. Keep outcomes even when the gate fails.
