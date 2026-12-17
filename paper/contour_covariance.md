# How much of a panel should move when a seam changes?

Suppose the generator attaches two sleeve edges to the same cuff. Correcting the length of one edge by moving its endpoints also moves the endpoints of its neighbors. A design may call for a wider sleeve, a change in sleeve length, or a local change to the cap. Equal displacement costs give no preference among these possibilities. We test whether variation across training patterns helps select a deformation while respecting the generator's intended gathering ratio.

## What the experiment can identify

We reuse an image-conditioned plan with predicted panels, edge order, stitch addresses and curve controls. All arms start from the same Free drawing or its archived NoEase construction. Training examples contribute centered vertex locations grouped by predicted slot type and sewn-edge mask. The input image influences the Free drawing and the predicted instructions. Neither the reference panel assignment nor the reference seam operations enter construction.

The model uses the familiar idea of covariance in statistical shape modeling, discussed by [Lüthi et al.](https://arxiv.org/abs/1603.07254). Our test concerns the interaction of this prior with predicted, directed seam instructions. [Jin et al.](https://arxiv.org/abs/2604.02764) use BoxMesh to recover parametric patterns from draped surfaces. [Sanchietti et al.](https://arxiv.org/abs/2607.00829) align garment surfaces and panels in a shared representation using pretrained 3D features. Here the deformation statistics come entirely from 2D training patterns. The experiment addresses construction given a generated plan and does not compare inverse draping accuracy.

## Learning a local deformation cost

Stack a panel's $n$ planar vertices in $y\in\mathbb R^{2n}$ and let $U$ repeat the two translation axes at each vertex. Define $P=I-U(U^\top U)^{-1}U^\top$. From the centered training vectors $Py_i$ in a slot and mask class, compute the mean $m$ and population covariance $S$. Preserve scale, orientation and order. In square millimeters, let

$$
C=S+9I,\qquad G=C(C+100I)^{-1},\qquad H=100G.
$$

Use the original center and a recentered estimate of the offsets,

$$
a=(I-P)y + P[m+G(Py-m)].
$$

For a direction with empirical variance $\lambda$, the gain is $(\lambda+9)/(\lambda+109)$. A single training example has no empirical co-variation. In that case the gain is $9/109$ in every direction, so the anchor follows the training example closely. This can erase image-specific variation. We therefore record how many drawings include such a panel. The scales encode design choices based on the existing tolerance and projection budget. We have no calibration of the distribution of prediction errors.

## A translation-preserving step

Use block diagonal matrices across panels. For each predicted donor and receiver with ratio $\rho$, set $r_i(x)=(L_d(x)-\rho L_b(x))/\sqrt{1+\rho^2}$. Equality uses $\rho=1$, including the construction approximation for small ease. This normalization measures perpendicular distance in the plane of two lengths. A directed 3 mm test on the original length difference has a different scale. The final verifier uses the independent reference rule.

With curve parameters held fixed, minimize

$$
(x-a)^\top H^{-1}(x-a) + \|r(x)\|^2/9,\qquad U^\top(x-a)=0.
$$

At $x_t$, write $J=\nabla r(x_t)$, $q=J(x_t-a)-r(x_t)$ and $d=x-a$. The linearized problem has normal equations $H^{-1}d+J^\top(Jd-q)/9+U\nu=0$. Eliminating the translation multipliers gives $d=BJ^\top(q-Jd)/9$, where

$$
B=H-HU(U^\top HU)^{-1}U^\top H.
$$

The candidate step then requires one linear solve with one row per stitch,

$$
x_* = a+BJ^\top(JBJ^\top+9I)^{-1}q.
$$

$B$ is positive semidefinite on the full space and annihilates translation. The added diagonal makes the stitch system positive definite even with dependent rows. The prior cost uses the inverse of $H$, which is nonsingular. We [check the update](../tests/test_compare_contour_covariance.py) against a direct constrained solve for affine residuals in all three covariance modes. This checks the linear algebra only. Nonlinear curve lengths require fresh evaluation at each step. Starting from $a$, retain the best strictly improving fraction among $1,1/2,1/4$ for up to four iterations.

## Interpretation

[Six arms](../docs/contour-covariance.md) separate the effects of the construction algorithm, correlated movement, anchoring and gathering. Full versus Diagonal changes both the anchor and the deformation cost. Full versus Prior tests adding the seam term to the very same anchor. Full versus Equal changes gathering at fixed covariance. A gain over NoEase alone cannot identify a benefit of learned correlations.

The planner can still choose the wrong topology. Different kinds of panel can share the same mask, and the same shape can occur under incompatible vertex orderings. This experiment uses an existing slot vocabulary. It cannot demonstrate unrestricted topology generation. It also permits large movements during construction. Report maximum per-vertex Manhattan distance from Free separately from the 10 mm limit on any later execution. Interpret geometric matching, cut validity and independent seam checks separately, including [changes of assigned targets](../docs/contour-covariance-analysis.md).
