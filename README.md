# Ordered differences and neural compression

**Gabriel Magalhães Nunes Guimarães** · [ORCID 0000-0001-6289-2233](https://orcid.org/0000-0001-6289-2233) · Research note v1.1.0 · 29 December 2026

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25728462.svg)](https://doi.org/10.5281/zenodo.25728462)

This version (v1.1.0) is archived on Zenodo. Version DOI (v1.1.0): [10.5281/zenodo.25763831](https://doi.org/10.5281/zenodo.25763831) ([Zenodo record](https://zenodo.org/records/25763831)). Concept DOI (all versions): [10.5281/zenodo.25728462](https://doi.org/10.5281/zenodo.25728462). Previous version v1.0.0: [10.5281/zenodo.25728463](https://doi.org/10.5281/zenodo.25728463) ([Zenodo record](https://zenodo.org/records/25728463)). See [CHANGELOG.md](CHANGELOG.md) for version history.

Repository: [https://github.com/gabrielguimaraessani/phase-rank](https://github.com/gabrielguimaraessani/phase-rank) · License: [CC BY 4.0](LICENSE)

Research note and reproducible experiment, 29 December 2026. Read [phase-rank.pdf](phase-rank.pdf) first. The new evidence supports two different conclusions. The ordered-difference law supplies a tractable coordinate system for one-factor deletion. For joint neural compression, an unrestricted quartic performs about as well as the family derived from that law.

## Questions and evidence

1. **What is identifiable?** [phase/PHASE.md](phase/PHASE.md) gives the two rational continuations and the real local ambiguity in the chain model. It then treats a different observation model where the activation family is known. The compact and wider probe ranges must be kept separate.
2. **Which scalar functions can be reduced?** [phase/analytic.csv](phase/analytic.csv) and [phase/reduced.csv](phase/reduced.csv) provide scores and six numerator coefficients per profile in ascending order. The denominator of a reduced profile is $(1+t^2)^3$. At tolerance 0.02 the feasible and certified32 flags both sum to 520. The real-valued function with stored binary32 coefficients is certified. Roundoff during arithmetic is outside this claim.
3. **How does the next layer change the answer?** [BLOCK.md](BLOCK.md) proves the optimal cost including a free bias. [results/bias.csv](results/bias.csv) gives the exact rational constants and lower-degree numerators. The scalar tolerance admits 590 profiles with a free constant. [cover/PROOFS.md](cover/PROOFS.md) explains the exact maxima at two logit budgets. The sets in [results/block.json](results/block.json) are zero-based indices of responses to reduce. Suffix 50 denotes budget 1/50 and suffix 10 denotes 1/10. Apply the chosen rows of bias.csv as in BLOCK.md. These are offline certificates in real arithmetic. The maximum count assumes independently varying real inputs and the original linear maps.

**Restricted inputs.** The shared-input supplement fixes the dense maps and allows a common displacement of radius 1/16 around each of 1,797 normalized centers. Read [BLOCK.md](BLOCK.md), then [shared-inputs/METHODS.md](shared-inputs/METHODS.md). Replay from `shared-inputs` with `sh check.sh`.

4. **What works empirically?** [results/summary.csv](results/summary.csv) summarizes 500 fits. [results/time_table.csv](results/time_table.csv) and [results/generic_table.csv](results/generic_table.csv) give CPU ratios for the two implementations. The raw trials, per-model errors and trained weights are included. These fits change the input maps and therefore have no uniform error certificate from the preceding fixed-map theorem.

## Data and objectives

The earlier quadratic-pruning experiment provides the 20 input NPZ arrays and the old AAA classifications in data/old_states.csv. These 20 input arrays and the split in data/indices.npz are byte-identical to the frozen teacher arrays and split used by the companion experimental study *Input Rank and Activation Degree in Rational Network Compression* (research series 15, [10.5281/zenodo.25727470](https://doi.org/10.5281/zenodo.25727470)). The original training history of these frozen arrays is unavailable. File order is lexicographic, followed by zero-based unit index. The five hidden widths 32, 48, 64, 96 and 128 occur for each of four sources. Their 1,472 rational responses have numerators of degree at most seven and the same denominator $(1+t^2)^4$. The source output is $t=(xW+b)/2$, then $h_j=P_j(t_j)/(1+t_j^2)^4$, then $hV+d$. Neither the related networks nor the 20 observations on each image are independent samples.

We use the 1,797 sklearn Digits images scaled by 1/16. The stratified split is in data/indices.npz. Seeds 448 and 449 give 1,077 fitting, 360 validation and 360 test images. The stress set perturbs each pixel of the same 360 test images by independent uniform noise on [−0.10,0.10], clipped to [0,1], seed 450. Class labels define the split only. Source logits, computed in float64 from the source arrays, are the targets. Test means held out of this distillation stage. The original models may have seen these images, and this study explored alternatives on the same benchmark. An independent source and independent data are necessary to evaluate generalization.

All compressed models use $t=(xA)B+b$ without the extra factor 1/2, which is absorbed during fitting. A rank bound applies to the input map. The output map is refitted but retains its full shape. The source scaling is included when initializing the two factors from $W/2$. The raw SVD option projects onto right singular directions of $W/2$. The data-aware option uses $(X-\bar X)W/2$, which minimizes squared preactivation reconstruction error on centered calibration data in the selected output subspace. The intercept restores the training mean in both cases. This objective alone need not minimize the logit error.

The initial screen compares ranks 8, 16 and 24 with 80 L-BFGS-B iterations at most. The two direct SVD baselines require no subsequent fitting. The second experiment compares seven variants at rank 16 with at most 240 iterations. It follows inspection of the screen. Both stages fit squared logit error by full-batch analytical gradients, checking a validation checkpoint every ten iterations and retaining the best available checkpoint. Fractional improvements beyond this search are possible. Numeric arrays are stored in binary32. Python test summaries use those arrays in float64. The C++ benchmark has its own comparison against a binary32 baseline.

## Shared templates

For the inverse update $F(u,v)=(u+v)/(1+uv)$ from $A=0,B=-1$, take $a,b>0$, $s=a+b$, $p=ab$. Doubling each step and combining gives
$$g_{s,p}(t)=F(F(at,at),F(bt,bt))/s
=\frac{2t(1+pt^2)}{1+(s^2+2p)t^2+p^2t^4},\qquad 0<4p\le s^2.$$
This is a rational identity, including at points where a chain regularity convention might forbid a value. All denominators in the formula are positive on the real line. It is a family derived from the operation. There is no attempt to recover three ordered unknown layers from the neural samples. The steps here even commute. With trainable surrounding maps, $g_{s,p}(t)=g_{1,p/s^2}(st)/s$, so only the ratio $p/s^2$ is an intrinsic shape parameter. The stored kernel always counts all three evaluated constants, even when algebraically dependent.

- **double** uses $a=b=1/2$ fixed.
- **ordered** learns $\log s$ and the logit of $4p/s^2$. Its initial values are both zero.
- **free** uses $2t(1+pt^2)/(1+ct^2+dt^4)$ with three positive coefficients, represented by logarithms initialized at the equal-step shape. It is a flexible odd quartic family, not every rational function of denominator degree four.
- **ordered2** and **free2** fit two such templates per model. Sort the source numerator deviations by the leading principal component, choose its sign by the largest component magnitude and assign the first $16\lfloor n/32\rfloor$ units to one group. Permute W, b, V and Q consistently, then fit jointly with two trainable shapes. The assignment is fixed after initialization. Global optimality of the grouping is not claimed.
- **old** refits both affine stages while retaining the original individual activations. **tanh** uses $\tanh(2t)$.
- **svd** and **data** retain the original activations and use only their respective low-rank initializations.

The shape variables have componentwise bounds of −4 and 4 in optimization coordinates. The fitted maps are unbounded. The held-out logit RMSE pools the ten coordinates, all images and all models equally. A class change means disagreement with the corresponding frozen model. It is not a classification error against the dataset label.

The filenames models/base_0_128_ordered_r.npz and models/base_0_128_ordered16.npz illustrate the longer and screen runs respectively. Their layer arrays are A, B, b, V, d. The key p, when present, holds one or two triples $(p,c,d)$ for the common rational form. The key Q denotes fixed individual numerator coefficients. With neither key use the tanh control. See refine.pred for executable inference. Array payload counts include the activation constants but exclude container headers, code, indices, certificates and runtime buffers.

## Timing and validation

Both programs use one thread, one input per prediction, the same sequence of affine sums and no floating-point contraction or fast math. The generic source lets GCC choose the instruction sequence. The second uses explicit 256-bit intrinsics for both dense and factored projections. The build targets the native processor, so other instructions may be generated as well. The reported AMD EPYC 9V45 run times nine passes over 360 images in each loop. After one discarded round, 31 paired rounds shuffle model and variant order. A preliminary 13-round run is retained under results/pilot/. Do not pool that run with the main comparison.

Within each implementation divide the sum across models of the dense median nanoseconds by the sum of compressed medians. Quartiles refer to ratios of round totals. These descriptive measurements include both affine stages, biases and activations, excluding model loading, preparation of the input tensor, and argmax. The FP32 test compares logits with the dense baseline and checks against independent Python evaluation. The metric CSVs matched across the implementations on this machine. This is a consistency check rather than a claim of bitwise equivalence for all inputs.

At rank 16 the learned single ordered quartic stored 60,484 floats instead of 122,376. It beat equal steps on mean squared logit error in 18 of 20 banks, the less constrained quartic in 7 of 20, and refitting with the original activations in zero of 20. The main observed speed ratios were 0.831 and 1.344 under the two implementations. The latter is approximately 25.6% less time. The full original activations with the same refitted rank yielded 1.258 on the vectorized kernel. A large share of the benefit therefore comes from the reduced input map. Timing differences between the close quartic variants are too small to establish superiority.

## Reproduction

Start in a clean copy. The checks regenerate some CSV files. Run the checksum command first. The distribution has no compiled extensions. The numerical environment used Linux x86-64, GCC 14.2, Python 3.12 and the versions in requirements.txt. The explicit CPU implementation requires AVX support. Keep Python assertions enabled.

~~~sh
sha256sum -c SHA256SUMS
python -m pip install -r requirements.txt
sh check.sh
~~~

The root check also runs the [shared-input supplement](shared-inputs/README.md). Version 1.1.0 retains all original v1.0.0 data and numerical results; the supplement reuses the frozen input arrays and keeps the dense and rank-reduced data separate.

The two checks below require only Python and NumPy for the activation calculation. The Jacobian check uses only the Python standard library.

~~~sh
python -B phase/check_phase.py
python -B phase/reduced.py
python -B phase/real_jacobian.py
~~~

To repeat the model fits, integer optimization searches, proofs and timings run **sh rerun.sh** in a separate copy. It overwrites results. Different BLAS or compiler versions can change numerical paths and timing. The illustrated note records the original measurements. For rebuilding its layout separately, figures.py and note.py require Matplotlib, ReportLab, Open Sans and DejaVu Sans at the system locations used by note.py.

## Source scope and prior work

The source drafts were supplied by the requester. Relevant passages are *Nine Observations in Ordered Rational Difference Chains* §§1 and 11, *Genus 321 and Rational Ambiguity in Ordered Difference Chains* §1, and *Gonality, Rigidity and Rational Points for Ordered Difference Chains* §§7 and 10–11. The two copies of the first draft have identical SHA-256 digests. This package verifies the example and the transferred calculations. It does not audit the genus, gonality or general arithmetic assertions in the drafts.

- Lenart and Zainoulline, [Schubert calculus via formal root polynomials](https://archive.intlpress.com/site/pub/files/_fulltext/journals/mrl/2017/0024/0003/MRL-2017-0024-0003-a011.pdf), equation (6). Their hyperbolic formal group law uses $\mu_1=-A,\mu_2=-B$.
- Boyd, [Spectral methods using rational basis functions on an infinite interval](https://www.sciencedirect.com/science/article/pii/0021999187901586), 1987. The cotangent map and Fourier representation have a classical history.
- Lachance, Saff and Varga, [Inequalities for Polynomials with a Prescribed Zero](https://www.math.kent.edu/~varga/pub/paper_113.pdf), 1979, page 109, equations (2.24)–(2.25). The zero-phase extremal form matches after normalization.
- Rack, [Journal of Numerical Analysis and Approximation Theory 46](https://ictp.acad.ro/jnaat/journal/article/download/1100/1119), 2017, p. 66 after equation (52). The distorted Chebyshev form appears in the improper Zolotarev family. In our notation $T_{2d}(h\cos(v/2))=T_d((\cos v-\lambda)/(1+\lambda))$ for $\lambda=h^{-2}-1$.
- Wang et al., [SVD-LLM](https://proceedings.iclr.cc/paper_files/paper/2025/file/3104e1ab39875cf54fe1eb4473e7c5a1-Paper-Conference.pdf), 2025, on data-aware low-rank compression. Yin et al., [NoRA](https://arxiv.org/abs/2509.13240), 2025, on rational activations and low-rank parameter updates for fine-tuning. Neither paper is being replicated here.

These are precedents, not evidence of priority for the present derivations. No publication recommendation follows from this small benchmark.

## Version history and citation

- **v1.1.0** (29 December 2026): adds the shared-input restricted-domain certificates. Version DOI: [10.5281/zenodo.25763831](https://doi.org/10.5281/zenodo.25763831). [Zenodo record v1.1.0](https://zenodo.org/records/25763831). [GitHub release v1.1.0](https://github.com/gabrielguimaraessani/phase-rank/releases/tag/v1.1.0).
- **v1.0.0** (28 December 2026): initial release, DOI [10.5281/zenodo.25728463](https://doi.org/10.5281/zenodo.25728463). [GitHub release v1.0.0](https://github.com/gabrielguimaraessani/phase-rank/releases/tag/v1.0.0).
- **All versions:** concept DOI [10.5281/zenodo.25728462](https://doi.org/10.5281/zenodo.25728462).

Gabriel Magalhães Nunes Guimarães (2026). *Ordered differences and neural compression*, version 1.1.0. See [CITATION.cff](CITATION.cff) and [CITATION.bib](CITATION.bib).
