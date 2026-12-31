# S421. Can two regions generate a sewing plan the whole-drawing choices missed?

[S419](construction-mixture-results.md) used one sign throughout a garment. With the reference choosing between signs, only seven of 42 unfamiliar panel graphs were available. Test a spatial split of the same image scores. The model weights stay frozen. Unlike [exchange after decoding](plan-exchange.md), a new optimization may use a local option emitted by neither parent.

## Predictions before references

Use the saved two Shared proposals per design. Recreate the raw and structural log probabilities of both signs from the final Shared weights. Validate both saved plans against these scores. Divide the four training height bands at the middle, with the top two in one group. Every panel variable and every pair variable has its own training-only band. The sign on a link is assigned once, even for links between panels of different groups. Compare a random partition that independently permutes the group assignments among panels and among pair variables, preserving the two group sizes in each. Use one NumPy default generator seeded with 421, panels first and pairs second, in vocabulary order. Only the sign routing changes. Preserve the original image windows.

For each partition keep the two whole plans and produce the two opposite-sign combinations.

* Splice takes the discrete choice of the corresponding parent at each slot, including absence. A mixed proposal violating any occupied-edge equation or the global limits is unavailable. Do not fill holes.
* Resolve uses those same signed logits to optimize all choices together under the original legal assignment. Reproduce the unpruned optimum on the first eight for both mixed directions. Test whether Resolve can change a local choice outside the two parents. Verify legal splices never outscore Resolve for the same assignment.

Both methods attach commands using the corresponding sign per slot. Choose the largest sum of normalized log structural probabilities, counting absences. Tie order is minus, plus, plus on group zero only, plus on group one only. This is a decoding intervention. The regional combinations were never supervised separately. Select one output per arm before opening the reference, retain all four candidates and all failures. A failed required optimization rejects its arm. An incompatible splice removes only that proposal. Run the first eight twice before all 500. Verify the original parent grades independently.

## Outcomes and decision

Primary diagnostic is the number of unfamiliar graphs in the four regional Resolve candidates on the 42. Also report the same number with the random split, with splicing and with only the whole parents. Count gains requiring a new slot option, both totals, signed orders, exact contours and complete numerical programs under one signed correspondence. Report the autonomous results separately for the same methods on 500, 111 and 42. Include paired changes relative to whole Shared, Joint, Independent and the matched random control. Use the previous contour bootstrap, seed 1212 and 10,000 replicates. Reference choice gives a different ceiling per endpoint. It cannot promote a drawing.

Train a spatial two-region model if the regional Resolve ceiling covers at least 11 graphs and six exact contours on the 42, covers at least two more graphs there than the random control and does not lose any full program ceiling relative to the two parents on all 500. Advance autonomous regional Resolve to coordinate generation only with at least 125 full programs on 500, at least 320 signed orders, no rejection, and at least eight graphs on the 42. If coverage fails, stop reselecting these local signs. The study uses a named slot vocabulary and does not alter the 2,000-input test.
