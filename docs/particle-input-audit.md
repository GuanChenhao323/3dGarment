# What reaches the sewing decoder?

Static source review on 20 December 2026. No external checkpoint or dataset was downloaded or run. This note defines a control for future integration and does not infer the settings behind any reported paper result.

## Two neighboring formulations

[Garment Particles, §§3.3 and 6](https://arxiv.org/html/2605.26391v1) generates a field of paired pattern and draped points with boundary information. An edge decoder reconstructs a vector pattern. In the [released decoder and matching code](https://github.com/garment-particles/GarmentParticles/blob/main/src/datasets/garment_edge_dataset.py#L490-L537), the flags select sewing edges and a minimum-weight matching connects their learned tags. This generates operands for a seam program. A match alone does not specify which side may carry extra material, the amount or the admissible interval.

[DressAgent, §§3–4 and Appendix](https://arxiv.org/html/2610.15582v1) recovers layers, uses an extended GarmentCode program and revises parameters using simulated and measured evidence. In particular, its [project](https://nxjiang-jnx.github.io/dress-agent/) concerns multilayer outfits. A common upstream decision can change multiple panels. In our [distance test](option-distance-results.md) the unit is a local panel mask or connection bundle. Six missing choices could come from a single underlying design decision. The count cannot establish the number of independent design errors. We do not compare our single-render, fixed-weight score to a system with repeated simulated feedback.

## A control for image-only input

The [official image command](https://github.com/garment-particles/GarmentParticles/blob/main/README.md#image-conditioned-gcdv2) uses the front render and drops captions. The [two-stage loop](https://github.com/garment-particles/GarmentParticles/blob/main/src/inference/infer_twostage.py#L400-L439) replaces panel points with samples from the first stage. The second call forwards a broader batch dictionary. In a static trace we found an input worth testing before a matched comparison.

1. The [image loader](https://github.com/garment-particles/GarmentParticles/blob/main/src/datasets/garment_edge_dataset_w_gcdv2_img_text.py#L104-L142) extends the [edge loader](https://github.com/garment-particles/GarmentParticles/blob/main/src/datasets/garment_edge_dataset.py#L334-L403). The latter builds a per-point panel index from the dataset panel ordering and point counts. Its point mask is all ones at fixed length. A random tensor created with the shape of the padded edge array need not expose an example's true panel count.
2. The [inference configuration](https://github.com/garment-particles/GarmentParticles/blob/main/src/configs/sparselightningdit_xl_garment_particle_inference.yaml) uses a [variable-length edge model](https://github.com/garment-particles/GarmentParticles/blob/main/src/models/lightningdit_edge_model_varlen.py#L314-L345). Its forward path conditionally adds the per-point panel embedding to the context. The [constructor](https://github.com/garment-particles/GarmentParticles/blob/main/src/models/lightningdit_edge_model_varlen.py#L211-L237) enables this by default. The [training example](https://github.com/garment-particles/GarmentParticles/blob/main/README.md#training) explicitly disables this flag. The posted image command does not show the same override. Check the actual composed flags at runtime. Presence of an argument in a batch alone cannot establish its effect.
3. For any future intervention, hold the same render, first-stage particles, random noise, weights and integration steps fixed. Strip dataset-derived panel indices from the second-stage arguments for the image-only arm. Log only the active flag, tensor shapes and numerical differences under a fixed permutation of the supplied indices for a diagnostic arm. Predicted indices from the generated particles would be admissible with the predictor specified. Report any mismatch before comparing end-to-end scores. Ground-truth patterns saved by the external evaluation code must not enter a prediction reader.

In the present experiment [the Joint feature reader](../scripts/train_pair_readout.py) supplies standardized frozen image features. The [proposal decoder](../scripts/propose_option_ratio.py) consumes the resulting scores and previous image-generated candidate plans. Its menu comes from training. The [reference check](../scripts/grade_option_ratio.py) runs separately on sealed lists. It checks replay of the original lists and uses the reference only in evaluation.

## Source identifiers

GitHub file blob identifiers recorded during the review, with paths relative to the official repository's `src/` directory.

| File | Blob prefix |
|---|---|
| inference/infer_twostage.py | 5d118207db55 |
| datasets/garment_edge_dataset.py | 5458b233a96b |
| datasets/garment_edge_dataset_w_gcdv2_img_text.py | 1b0c3e325965 |
| models/lightningdit_edge_model_varlen.py | 5d1ae11f20cd |
| configs/sparselightningdit_xl_garment_particle_inference.yaml | 3fffce4bd847 |
| configs/model/sparse_lightningdit_v3_l1_edges_varlen.yaml | b9408c89d065 |
| configs/model/sparse_lightningdit_v3_l1_edges.yaml | 82e41058674d |
| configs/dataset/garment_edges_v2.2_w_img_text.yaml | ddc6b0844f3b |
| configs/dataset/garment_edges_v2.2.yaml | 048db7d01fdf |
