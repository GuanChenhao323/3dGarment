# Generating Datasets of 3D Garments with Sewing Patterns — writing-structure analysis (FULL)

## 0. Metadata
- Title: Generating Datasets of 3D Garments with Sewing Patterns
- Authors: Maria Korosteleva (first), Sung-Hee Lee (last); KAIST
- Venue: NeurIPS 2021 Datasets & Benchmarks Track; arXiv 2109.05633 (https://arxiv.org/abs/2109.05633)
- One line: JSON template language (base pattern + edge-level parameter rules + stitch-consistency constraints) and an automatic pipeline (sampling → Qualoth draping → scan-artifact imitation) producing 23.5k garments from 19 templates; the predecessor of GarmentCode.
- Source used: arXiv HTML (full text).

## 1. Abstract — sentence by sentence (two paragraphs, 9 sentences)
- S1 [context: ubiquity] "Garments are ubiquitous in both real and many of the virtual worlds."
- S2 [the interesting property: deformable yet built from flat pieces] "They are highly deformable objects, exhibit an immense variety of designs and shapes, and yet, most garments are created from a set of regularly shaped flat pieces."
- S3 [why study structure: research motivation] "Exploration of garment structure presents a peculiar case for an object structure estimation task and might prove useful for downstream tasks of neural 3D garment modeling and reconstruction by providing strong prior on garment shapes."
- S4 [we propose X to facilitate] "To facilitate research in these directions, we propose a method for generating large synthetic datasets of 3D garment designs and their sewing patterns."
- S5 [what the method consists of: two parts] "Our method consists of a flexible description structure for specifying parametric sewing pattern templates and the automatic generation pipeline to produce garment 3D models with little-to-none manual intervention."
- S6 [extra feature] "To add realism, the pipeline additionally creates corrupted versions of the final meshes that imitate artifacts of 3D scanning."
- S7 [artifact + "first" claim] "With this pipeline, we created the first large-scale synthetic dataset of 3D garment models with their sewing patterns."
- S8 [size] "The dataset contains more than 20000 garment design variations produced from 19 different base types."
- S9 [benchmark design] "Seven of these garment types are specifically designed to target evaluation of the generalization across garment sewing pattern topologies."

Logic chain: garments everywhere → deformable but structured (flat pieces) → structure estimation is an interesting task + a prior for reconstruction → we propose a dataset generator → template language + automatic pipeline → scan-artifact realism → first dataset → size → built-in generalization split.

Note: no mention of prior-work limitations in the abstract; the gap is implied by "first large-scale".

## 2. Introduction — paragraph by paragraph
P1 — "The task of learning-based object structure estimation from various input modalities has seen significant development in recent years."
- Structure-aware models produce more consistent results (GRASS, StructureNet ...); "Yet, most of the works in the domain rely on the datasets of rigid objects, while datasets of structured deformable objects suitable for Deep Learning applications are practically not available."
- Function: background (structure estimation) + gap 1 (no deformable structured datasets).
- Transition: "On the other hand, ..."

P2 — "On the other hand, the growing areas of 3D garments reconstruction and learning-based cloth simulation do target deformable objects but rarely exploit the fact that most garments have a well-established base structure – a sewing pattern."
- Garment data scarce; no dataset gives sewing patterns with 3D; design variety in the wild not covered.
- Function: prior approach B (garment reconstruction / neural cloth) and its limit (ignores patterns, scarce data, limited design variety).
- Transition: "To address these issues, we propose ..."

P3 — "To address these issues, we propose a flexible generation pipeline that allows dense sampling from the design space of garment sewing patterns."
- Defines the assumed representation: pattern = panels with 3D placement + stitches; panel = closed piecewise curve of lines/Béziers; "Such a sewing pattern is a close approximation of how most real-world garments are designed."
- Function: our method + working definition.
- Transition: "The first step of our pipeline is ..."

P4 — "The first step of our pipeline is the definition of a parametric sewing pattern template."
- JSON format: base pattern + rules for allowed edge changes + "the set of constraints on edges to keep (Section 3.1)".
- Function: method step 1.
- Transition: "The rest of the pipeline is fully automatic."

P5 — "The rest of the pipeline is fully automatic."
- Sampler → simulate on body → optional scan-artifact post-processing (Sec. 3.3, 3.4).
- Function: method steps 2–4.
- Transition: none; P6 states properties.

P6 — "The datasets obtained with our pipeline have a well-controlled design distribution, with the datapoints being well-aligned both in 3D space and in sewing pattern spaces."
- Extensibility = write a new template.
- Function: what it enables.

P7 — "Using the designed pipeline, we created a large-scale dataset of garment 3D models with thousands of garment design samples, coming from 12 template garments that target model training and 7 templates to evaluate the generalization across sewing pattern topologies (Section 4)."
- Community expansion hope; Zenodo + GitHub.
- Function: artifact + availability.

Contributions list: none (NeurIPS D&B style; contributions implicit: format, pipeline, dataset, scan imitation, generalization split).

Intro logic chain: structure-aware learning works but datasets are rigid → garment fields ignore pattern structure and lack data/variety → generation pipeline for dense design sampling → representation assumption → template format (rules + constraints) → automatic sampling/simulation/corruption → controlled, aligned, extensible datasets → the released dataset with train/test topology split.

## 3. Related work (single section, paragraph-grouped, no subsections)
- Opens: "This section gives a brief overview of the existing datasets related to 3D garments."
- Grouping: (i) datasets WITH patterns (Berkeley Garment Library 21 items; Wang et al. one type; Vidaurre 19 same-topology) → "Our data generation pipeline allows obtaining large-scale datasets suitable for training Deep Learning models and covering various garment types and designs"; (ii) datasets WITHOUT patterns (real scans: BUFF, MGN, CAPE, DeepFashion3D 563 items, SIZER; synthetic: 3DPeople, BCNet, CLOTH3D) → "Our generation pipeline gives means for even larger design diversity by introducing template definition language."; (iii) the scan-gap angle → "To the best of our knowledge, none of the existing synthetic garment datasets address the gap between clean artificial meshes and the noisy geometry of in-the-wild scan data."; (iv) generation process → "CLOTH3D is one of the closest works to ours ... However, these design variations are introduced in 3D by cutting and re-arranging the simulated garment models, which ... does not guarantee physically correct garment drapes. In contrast, our work introduces variations in sewing pattern space before applying physics simulation, hence providing realistic shapes."
- Pattern: each paragraph ends with a one-sentence "Our ..." positioning; the final paragraph uses "However ... In contrast".

## 4. Method (Sec. 3 Dataset Generation System)
- Opening overview first two sentences: "This section presents our dataset generation pipeline. In order to make the dataset generation easily extensible, our system follows the classical software design principle of Separation of Concerns (SoC), in our case separating the definition of parametric sewing pattern templates from garment-type agnostic dataset construction." References Fig. 2 (example data instance) via caption, and Fig. 6 (GUI). Previews: template format (3.1) → sampling (3.2) → draping (3.3) → scan imitation (3.4); explicit scope note: "the pipeline is not currently optimized for automatic sampling of material properties, body shape, or pose variations."
- Subsections: 3.1 Pattern Template Specification (3.1.1 Base pattern definition, 3.1.2 Parameter rules, 3.1.3 Constraints) · 3.2 Sampling sewing patterns · 3.3 Obtaining garment 3D model · 3.4 Imitating 3D scanning artifacts.
- Definition introduced (format → why this base → restrictions → bullet structure): "A sewing pattern template specification is a JSON-based file format with a pre-defined domain-specific structure. A specification consists of the base sewing pattern, parametrization, and, optionally, constraints to be held while sampling parameter space." Justification: "We chose JSON as a basis for our specification because it is simple, human-readable and editable, and structured while still convenient for automatic processing."
- Formula: none (no display math). Instead, a rule is stated algorithmically: "Upon application, constraint evaluates the average length of the specified edges and clamps or extends every edge to this average length."
- Design choice justified via goals → alternative considered → rejection (3.1.2): goals "expressive enough to represent a variety of design variations, allowing symmetric and asymmetric changes ... On the other hand, we want the rule language to be structured simply and to avoid heuristic assumptions on pattern topologies"; choice "we devised an approach to defining rules at the panel edge level. An advantage of using such a basic building block is that the scope of its possible variations is concisely defined comparing to higher-level concepts like panels."; rejected alternative "Varying the panel vertex positions directly was another option to consider, but it has some limitations. Vertices themselves do not hold information of edge curvatures..."
- Canonicalization justified (3.2): "ensuring predictability and consistency of these properties across the data samples can be beneficial on the application side and would be hard to obtain if not introduced during generation."

## 5. Evaluation design (Sec. 4 Our Dataset + 4.1 Computation performance + 4.2 Potential usages)
- No baselines, metrics, or user study; a dataset-description section plus compute cost. Validity is a filter:
  - Pattern-level: "every panel of the newly generated pattern is examined for self-intersections, and if detected, the pattern is discarded, and a new sample is drawn instead." (3.2)
  - Drape-level: "some sewing pattern samples may produce 3D shapes that penetrate the body model or have self-intersections. If these problems are not resolved during physics simulation, the problematic sample is marked as failure, so that the sample can be easily excluded from consideration in downstream tasks." (3.3)
- Benchmark design: 12 training templates vs. 7 test templates built from the same parts "re-arranged to give new topologies" (Fig. 8) to test topology generalization; recommends mixing some training-template samples into test.
- Documentation via Datasheet; NeurIPS checklist included.

## 6. Numbers and claims worth citing
- 23,500 samples total; 22,547 passed simulation quality checks (Sec. 4) → ≈96% pass rate (our computation).
- 19 templates: 12 train (1,000–2,700 samples each), 7 test (150 each); parameters per template 3 (pants) to 11 (sleeveless dress) (Sec. 4).
- Template design is manual: "from few hours to few days" per template (4.1).
- Throughput: ~1,300 pattern samples/min; ~3 min simulation per garment; 45 s scan imitation; 1 min render; sequential totals 47 d / 12 d / 15 d (4.1).
- Scan imitation: faces visible from <~10% of rays removed (3.4).
- Body: SMPL average female, T-pose; fixed material (Sec. 4).
- Constraints were needed for only one template (Skirt 4 panels): "for many examples, it was possible to define parameters in the way that stitch consistency is never broken even without constraints" (3.1.3).
- Limitations (Sec. 5): fixed material/pose/shape; "omitting fine features of sewing pattern design, such as darts, pleats, or complex edge curves".

## 7. Relevance to OUR idea
- Enforcement at generation time: YES, the most explicit of the five — "Constraints are the rules that help restore desired consistency of the sewing pattern stitches by forcing the edges on both sides of the stitch to have the same shape." Mechanism = average-length clamping, applied AFTER parameter sampling (a projection step, not a joint solve). Symmetry via shared influence lists ("These edges are modified uniformly upon parameter sampling to enable symmetric changes when needed"). No darts, no ease modeling, no ordering guarantees beyond explicit rule order.
- Validity: self-intersection rejection + simulation failure marking; no sewability metric reported except pass count.
- Editing/CAD/manufacturing: none; the format is simulation-oriented JSON (reused by GarmentCode and GarmentCodeData).
- Supports our gap: "With the flexibility of our parameter rules, some of the samples may contain topological errors, specifically self-intersecting panels." (3.2) and "The order of applying multiple parametric rules may influence the result" (3.1.2) — sequential rule application is order-dependent and can break validity; a simultaneous constraint solve avoids both problems. Also the per-template manual effort ("few hours to few days") is the authoring bottleneck a VLM proposer removes.
- Threatens novelty: the concept of "constraints on edges to keep" and stitch-length equality enforcement already exists here (and the equal-length seam constraint is explicitly named). Our differentiation: constraints are a general graph (equality, parallel, symmetry, dart closure, ease) solved jointly over VLM-proposed free-form geometry, harvested automatically, and used for edit-by-re-solve; theirs is one hand-written constraint type applied as post-hoc clamping within a fixed template.

## 8. Reusable sentence skeletons
1. "[Objects] are ubiquitous in both real and virtual worlds. They are [hard property], exhibit an immense variety of [designs], and yet, most [objects] are created from [simple structural primitive]."
2. "Yet, most of the works in the domain rely on [datasets of X], while datasets of [Y] suitable for [application] are practically not available."
3. "On the other hand, the growing areas of [A] and [B] do target [Y] but rarely exploit the fact that most [objects] have a well-established base structure – [the structure]."
4. "We assume [an object] to be a collection of [parts] with [relations]. ... Such a [representation] is a close approximation of how most real-world [objects] are designed."
5. "In order to make [system] easily extensible, our system follows the classical software design principle of [principle], in our case separating [A] from [B]."
6. "Our goal with [component] was to create [a language] that is expressive enough to represent [variety], ... On the other hand, we want [it] to be structured simply and to avoid heuristic assumptions on [topology]."
7. "[Alternative] was another option to consider, but it has some limitations. [Reason 1]. [Reason 2]."
8. "[Closest work] is one of the closest works to ours as it provides [shared thing]. However, [its variations] are introduced in [wrong space] ... which does not guarantee [property]. In contrast, our work introduces [variations] in [right space] before [step], hence providing [property]."
