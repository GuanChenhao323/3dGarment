# Predicting where a generated sewing order leaves free edges

[Neighbor transfer](sewn-neighbors-results.md) recovered 309 signed sewing orders but only 170 complete discrete contours on 500 images. Its 89 proposals containing new local options recovered zero contours. Earlier [free-run prediction](joint-free-runs.md) kept each existing block of free edges nonempty. This intervention can also add a free section at a stitched junction and remove an entire free section.

## Controlled structure

Use the frozen Neighbor transfer on Coupled graphs. Preserve every named panel and the sequence of sewn positions on it. Index each sewn position by rank among sewn positions, starting from the first in the input serialization. Preserve both ends of every stitch under that index, flip, operation, donor and amount. Free positions can occur before, between or after these positions. A binary mask gives the whole layout of one panel. One means sewn. All legal masks with the same number of ones express the same ordered sewing decisions. Recompile and independently reconstruct the ranked stitches. Isolated panels keep their identity. This remains a local training dictionary for masks. Remapping can place sewn endpoints at combinations absent from the single-stitch vocabulary.

## Training and controls

Use the same 10,000 training programs, starting with a 128-design pilot. Training inspection found 109,440 panels. Taking the modal mask within panel name and sewn degree explained 85,904 of these examples. Using the ordered partner names and flips explained 100,440. Including the directed roles explained 100,618. These are in-sample statistics.

- Source keeps the generated mask. Degree uses mask frequencies conditional on panel name and number of sewn positions.
- Partners refines Degree using the sequence of partner panel names and flips on the current panel.
- Roles refines Partners by the operation at each sewn endpoint from the current panel's point of view. The five possibilities are equality or either side of ease or gathering. Roles sees its own generated commands.
- Shuffled permutes entire role sequences among training instances with the same panel and ordered partner key using seed 1212. It retains the actual generated roles at inference.
- Visual adds the sum of the frozen image model's absent, free or sewn logits to log probability under Roles. This is a secondary check of the effect of the original positional evidence.

Each refinement adds two pseudo-observations distributed according to the previous level, backing off exactly when no examples exist. Select the maximum probability mask at each panel. Prefer the source on exact ties, then lexicographic order. Keep the input on unseen degrees. If a changed plan exceeds the 320-action limit, revert that design and count it. No reference input enters generation. Seal 16 cases then 500 before scoring. Compare full contour matches and the intersection of contour and numerical command success on all 500, 111 unfamiliar contours and 42 unfamiliar graphs. Verify signed order and full numerical success are unchanged for every image. Record switches, position insertions and removals, and the 89 locally new proposals separately.

## Decision and downstream test

Require at least five additional exact contours against both Partners and Shuffled, with no reduction of exact contours with all commands correct, to attribute a benefit to role information. Otherwise prefer the simpler Partners layout if it improves on Source. Do not tune on this split.

Independently of the discrete outcome, compare Source and Roles on the same 500 image inputs using the existing Free coordinate model. Reuse identical action streams on the same image. At each drawing compare raw, 10 mm vertex projection to equality and 10 mm projection to the unchanged predicted program. Save coordinates and checks on the server. Include all failures, IoU, stitch F1, T2, complete correspondence and verification. Check whether reassigning free positions increases verification with program projection without reducing mean IoU or F1 by more than .005 or losing complete verified instructions. Report signed-contour cluster intervals. These comparisons address the chosen generated plans and cannot decide the reserved E1 endpoint.
