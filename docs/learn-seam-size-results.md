# Learning the seam norm improves some measurements but misses the advancement criteria

[Plan](learn-seam-size.md) · [Replay](learn-seam-size-replay.md) · [Counts](../reports/seam_size_counts.csv) · [Paired differences](../reports/seam_size_pairs.csv) · [Flow](../reports/seam_size_flow.csv) · [Decision](../reports/seam_size_gate.csv)

## The image-only test

All four arms drew the same 500 generated action streams. The original Free drawing and predicted closure replayed exactly for every image. On 301 compatible designs every variant gave a parseable drawing. All 199 incompatible designs count as failures in each column of pass counts. The columns for location, cutting and length are individual requirements. Combined requires all three.

| Requested size | Median requested error (mm) | Median realized error (mm) | Median rigid RMS (mm) | Location | Cut | Length | Combined |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original projected |31.90|31.92|29.57|84|274|142|60|
| Raw norm |32.05|32.15|29.51|84|273|142|60|
| Side |31.58|31.35|29.76|85|273|142|62|
| Pair |31.78|31.55|29.86|86|272|141|61|

Each norm error is averaged over stitches within one drawing before taking the median over the 301. Pair gained two combined passes and lost one against Original. The difference of 0.20 percentage points has a paired 95% interval of −0.40 to 1.00 by image and −0.48 to 0.79 by signed order. Pair gained none and lost one against Side. Pair also lost two cut passes and one length pass relative to Original. It met the location condition by count even though median RMS worsened. It missed the three other registered conditions. We stop before final projection. The Side total alone gives no evidence that it should replace Original.

All four arms passed on one of 296 designs with a gather distinguishable from 1.10, one of 111 unfamiliar contours and none of the 42 new graphs. These groups overlap. On the 296, Pair reduced median requested error from 37.60 to 36.82 mm and increased location passes from 22 to 23, yet only two drawings passed the length test in any arm.

## Where did better estimates go?

Of the 301 comparable designs, 169 had a smaller mean requested norm error with Pair than Original. All 169 retained a smaller mean realized error after closure. On 129 this also reduced RMS. Of those, 38 were within 20 mm and 37 also passed cutting. Eight of the 37 failed length verification. Among the 143 compatible designs in the distinguishable group, the corresponding sequence was 79, 79, 65, 7, 7 and one combined success. The loss of gains occurred mainly between a more accurate scalar norm and accurate placement of the entire boundary.

An [exploratory cross-check](../reports/seam_size_commands.csv) uses S209's independent tests of gather sites, donor sides and numerical amounts at the reference receiver. Of 85 Pair drawings passing location and cutting, 24 failed lengths. Eight of these 24 had a different set of gather sites. The other 16 identified every site and donor but missed at least one amount. All 16 belonged to the distinguishable group. Of the six length failures among its seven placements with improved errors and acceptable cuts, five missed the amount only and one missed the sites. These counts establish co-occurrence. Shared vertices and other seam types could still prevent success if a command were corrected.

A useful next comparison must isolate changes of amount while holding the predicted sites, sides, size and original drawing fixed. A newly supplied site would answer a different question. Retain the Original construction for that test. The Pair intervention did not demonstrate a dependable improvement in size prediction or combined success.

## Receipts and checks

The drawing receipts were `b3d8a0f4e84c76c067f8a89ea7104b9a5312509ab7b3116eac7c1940158c1a61` for eight and `7851d0f0715c69d68482f3e2c42377509e092dfc11b21c3efa31d110fee980f9` for 500. The corresponding grade receipts were `9a5e455a0857396cafa73017af7c4422e55ac0fb0b5dcff17be18b4f31f596e3` and `ca442cfb68a85f525009b2a2e60f608985fe776828dcfd16e6aee3d56b81c315`. We checked all 500 records of each stage and the four grading tables. The command check links each grading record back to its source by digest. Run it on the server after the original grades are sealed.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.seam_size_commands "$star" | diff -u reports/seam_size_commands.csv -
python -B -m pytest -q -p no:cacheprovider tests/test_seam_size_commands.py tests/test_seam_size_reports.py
```
