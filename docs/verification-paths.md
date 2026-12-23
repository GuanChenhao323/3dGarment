# S101. What separates the two sets of 76 verified garments?

The [paired comparison](paired8-results.md) and [fidelity audit](paired-fidelity-results.md) report 61 common successes and 15 successes unique to each pipeline. The [additional solver experiment](symmetric-execution-results.md) studies role changes with different number and movement policies. Return to the original direct instructions and original solver for a retrospective test of whether the *same designs* benefit on both drawings. Keep all 500 development inputs, including rejections, and never inspect E1.

For each image record these four independent verification bits in order.

1. G uses the Geometry drawing and Procedure lookup.
2. C continues that drawing with the Program adapter using another image pass.
3. P uses the Program drawing and Procedure lookup.
4. E uses the Program drawing and its emitted instructions.

Check the original score archive, the additional pass and the hashes linking their inputs. Preserve the 8-image pilot and all 500. Report the 16 patterns for verification and separately for T2 and Strict, retaining the 111 unfamiliar contours. For each pattern also tabulate initial matching completeness by drawing. Reproduce the published marginals and discordant counts. Do not substitute the old two-part Joint field for the three-part criterion.

On each of the 30 disagreements between E and G, identify whether the losing drawing has an incomplete initial match, passes after changing only the instruction source, or fails with either source despite an initially complete match. Separate the last group into failures and successes under raw or equality checks on that drawing. These categories test the available methods only. They cannot rule out a better instruction or solver. Check whether the winner passes with either reader. Record preservation of both panel IoU and stitch F1 relative to the losing endpoint at archived precision. No target-aware choice enters inference.

Compare reference selection over G and P (either drawing with lookup), C and E (either drawing with learned instructions), G and C, P and E, and all four outputs. If at most two additional verifications are available from switching readers beyond G or P, stop pursuing a selector restricted to these two readers. If at least half of the 30 disagreements involve an incomplete losing match, prioritize preserving panel and edge correspondence in the generator. Otherwise inspect the first remaining failed check before changing the generator. Report the paired gain and loss overlap on identical input IDs. The extra cost of C, post hoc grouping and access to answers preclude a method comparison based on the best-of-four count.
