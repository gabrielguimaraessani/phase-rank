# Ordered differences and neural compression · v1.1.0

A change of variable from ordered rational difference chains turns a rational activation with denominator (1+t^2)^4 into a finite Fourier series. This gives an exact formula for deleting one repeated quadratic factor and, with an adjustable output bias, a two-coordinate score.

On a panel of 1,472 rational responses from 20 frozen classifiers, 520 profiles pass the absolute error threshold 0.02 with a fixed bias and 590 with a free constant. With fixed linear maps and independent real inputs, the exact block optimum under a 0.02 budget per output coordinate totals 112 conversions. In an empirical distillation, a rank-16 input map with one shared quartic response cuts parameter storage by 50.58% with no changed test decision, while an unrestricted quartic performs about as well.

## Changes in v1.1.0

Version 1.1.0 adds certificates for shared inputs on a restricted domain. With the original dense maps fixed, all units share one displacement within the closed Euclidean ball of radius 1/16 around each of 1,797 normalized Digits images, without clipping. At a budget of 0.10 per logit, the original independent-coordinate optimum is 412 reductions across 20 models; the separated-interval search certifies 452 reductions and the shared-input search certifies 555. The two restricted counts are feasible counts, not proven optima. For the same selected residuals, separation makes the budget impossible in 17 of 20 models, even after optimizing the constant shift.

The original results, models and timing records from v1.0.0 are retained. The original independent optima still hold under their own domain.

## Contents

The release includes the English research note, proofs, interval certificates, verification code, data, trained models and CPU timing records. For a clean replay, extract the release ZIP, check the files with `sha256sum -c SHA256SUMS` and follow README.md.

The results are exploratory and await independent review. The frozen input arrays are the same as those of the companion study *Input Rank and Activation Degree in Rational Network Compression*; their original training history is unavailable.

Author — Gabriel Magalhães Nunes Guimarães · ORCID 0000-0001-6289-2233

License — CC BY 4.0

Repository — https://github.com/gabrielguimaraessani/phase-rank

Zenodo record v1.1.0 — https://zenodo.org/records/25763831
Version DOI (v1.1.0) — https://doi.org/10.5281/zenodo.25763831
Previous version v1.0.0 — https://doi.org/10.5281/zenodo.25728463
Concept DOI (all versions) — https://doi.org/10.5281/zenodo.25728462
Related work — https://doi.org/10.5281/zenodo.25727470
