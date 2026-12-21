# S39. Are the missing types merely on the wrong seams?

This diagnostic follows the post hoc S38 allocation that keeps all previous Star candidates and fills the remaining slots with Joint alternatives. It cannot select a topology at inference. Keep all 42 unfamiliar designs as the denominator and report explicitly how many have a candidate with the correct signed cyclic order. Analyze Star separately.

Compare three minimum numbers of operation type replacements for each order-correct prediction.

1. Global allows arbitrary reassignment among all seams of a design. It compares counts of equal, ease and gather.
2. Contact allows arbitrary reassignment among stitches joining the same unordered panel pair, including internal joins. Require one signed cyclic correspondence for all panels. Minimize the total histogram deficit over valid correspondences.
3. Address keeps every predicted operation on its current stitch. Minimize the type errors over valid signed cyclic correspondences using the existing command distance routine.

Compare the minima across the eligible candidates for each design, independently at each endpoint. They must be nondecreasing in that order. Zero address error must agree with the earlier type check. Report the number of zero-error designs and total minimum replacements for each relaxation. This ignores donors and numerical requirements. None of the bounds estimates single-output performance.

As a count prediction baseline, group training instructions by unordered pair of names and the number of stitches for that pair. Predict the most frequent entire type histogram from 10,000 training programs, counting each pair once per design. Break ties in descending order of equality, then ease, then gather. For an absent key predict equality throughout and report fallback use. Use predicted slot names. Evaluate the same global and contact bounds. Fit on a 128-record smoke run before the full data. No operation assignment or solver is trained in this audit.

If the global bound leaves more than half of the signed-order cases still wrong, changing stitch addresses alone is inadequate. If the training count baseline recovers at least two additional full contact histograms over the emitted instructions on the same designs, test a count constraint on ordered decisions. Otherwise avoid a new count-only decoder. Keep topology, geometry and original scoring frozen.
