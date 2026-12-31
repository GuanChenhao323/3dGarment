# S413. One common training image versus independent slot selection

The [common-image feasibility test](rank-donors.md) reached 109 complete numerical programs under forced replacement versus 77 from Source, including five versus four on the 111. Test a blind selector. Reuse the same frozen Joint weights, validation images, panel slots, partners and command readers. Candidate identity and per-slot eligibility come from the archived retrieval lists, with no access to the evaluation labels.

Use each learned panel mask logit before exact-cover decoding. For a compatible candidate mask subtract the logit of the original mask in the same slot. This equals the log probability ratio under the local mask classifier. Using one training image requires replacing every active slot that includes this image in its list of 16 with the exact training mask including its trailing free edges. Sum the log ratios on these slots. Keep the source at score zero. Break ties in favor of the source then the smallest training index. Compare four selectors on the same offers.

* Common uses the best single image or the source.
* Separate maximizes the same score independently at each slot including the source.
* Subset chooses one image and only its strictly positive slot changes.
* Shift scores the same Common candidates with panel logits displaced by 250 validation images, keeping retrieval fixed.

Use the complete saved 500 predictions including the first eight and the frozen 111 and 42. Reproduce the 128-design training memory and pilot eight proposals twice before scaling. Seal proposed masks, then check the first eight independently twice before grading all. Verify every offer, every retained instruction, reconstruction of the original grades, signed order invariance and the S412 limits. Pair with the same [S411](rank-position.md) receiver and flip checks and contour bootstrap.

Primary comparison is numerical program recovery for Common versus Separate. Advance Common to compilation and drawing only with at least three additional complete numerical programs over each of Source and Separate, a gain over Shift, a gain on the 111 versus Source, and no net loss in exact contours or complete pair sets versus Source. If Subset alone clears those same criteria, run it with Common as an additional control. Otherwise retain Joint and stop this selector family. The expression range at fixed rank cannot recover a numerical program on any of the 42 new graphs in this cohort.
