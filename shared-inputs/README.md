# Shared inputs and rational network compression

Supplement to [Ordered differences and neural compression](../phase-rank.pdf), version 1.1.0, 29 December 2026. Start with pages 5 and 6 of that note, then read [METHODS.md](METHODS.md). The experiment studies individual reductions in one hidden layer with ten logits. All principal statements are about real arithmetic. This archive is a reproducible study, with no claim of publication priority.

## Main checks

- [METHODS.md](METHODS.md) derives the joint certificate, the control with separated inputs, the integer error allowances and the output obstruction. [results/checked.csv](results/checked.csv) records the 160 comparisons. [results/certificates.json](results/certificates.json) stores the joint indices, output shifts and integer bounds.
- [floor/README.md](floor/README.md) proves the obstruction for unrestricted inputs and explains the rank checks. The archived selection trees verify the two unrestricted independent optima. In each tree an internal node branches on a unit. A leaf either has too few remaining units or a negative remaining capacity, or stores nonnegative weights on the ten constraints. In the last case the weighted cost of the cheapest required number of units exceeds the weighted capacity. The verifier uses downward rounded costs for exclusion and upward rounded costs for feasibility.
- The ridges/ directory retains auxiliary files required by the full checker and by the right-hand panel of the archived figure. These auxiliary calculations are separate from the shared-input certificate.
- [results/triples.csv](results/triples.csv) reports all within-model triple checks. [results/transfer.csv](results/transfer.csv) and [results/coefficients.json](results/coefficients.json) refer to a separate held-out regression study. [results/replay.csv](results/replay.csv) is a floating-point check of the certificate implementation on all centers and one random boundary direction per center. It does not supply the proof.
- - [results/comparison.png](results/comparison.png) compares the dense reduction counts (left). Its right-hand panel shows the retained auxiliary calculation.

## Worked example

The key base_2_128_0_10 in results/certificates.json selects the 55 reduced units of the third source at width 128, dense input map, tolerance 1/10. Read each selected row of data/bias.csv. The new numerator is u0 through u5 in ascending powers. Lower the denominator power from four to three. Add the selected bias column times the corresponding output rows to the old bias, then add shift_num divided by shift_den. [replay.py](replay.py) applies this procedure directly.

Here the shared upper bound is below 0.09908 and the separated lower bound for these same residuals exceeds 0.14460 even with bias adjustment. The corresponding interval search found a feasible set of 40 and the unconstrained independent maximum count was 36. Only the last count is proved optimal under its own hypothesis.

## Data and limitations

The earlier phase-rank experiment supplied the four related Digits sources at widths 32, 48, 64, 96 and 128, their data-aware SVD variants at ranks 8, 16 and 24, the image split, exact scalar coefficients and selection trees. The frozen arrays and witnesses needed here are included. The rank variants replace the input map, preserving Q and V. Compare a reduction only to the corresponding reference bank. No conclusion about end-to-end accuracy relative to a different bank follows. Data files use binary32 values interpreted as dyadic rationals in certificates.

Images come from scikit-learn load_digits, with 64 features per image divided by 16. All 1,797 centers are used for the full-region certificates. The other study uses a split of 1,077 / 360 / 360, held out only for the current distillation procedure. The teacher may have seen those images. Repeated models and repeated images are dependent. A model–image pair is one comparison. There is no extrapolation to other datasets or architectures. No actual serialized memory saving, GPU cost or CPU latency has been measured here.

## How to reproduce

The tested environment was Linux, Python 3.12.16 and GCC 14.2.0. Use a C++17 compiler supporting signed 128-bit integers and the Python environment in requirements.txt. The dataset is bundled with scikit-learn. No external model or network access is needed once the packages are installed. Keep Python and C++ assertions enabled. From the extracted directory run the following in a disposable copy.

    sha256sum -c SHA256SUMS
    sh check.sh

The check builds two local shared objects. It rechecks the region witnesses byte for byte, verifies the unrestricted selection and rank proofs, regenerates the scalar examples, checks the independent regression replay, recomputes triple bounds and executes the converted models. Some CSV files are regenerated in place. Test numeric replays may differ in their last digits across platforms.

For a fresh search, regression fits and figures, use the following in another copy.

    sh reproduce.sh

The reproduction script finishes by rebuilding the main note, which requires Open Sans Regular, Semibold and Bold plus DejaVu Sans in the font paths in the root note.py. The search is heuristic and can vary with the numerical environment. Intermediate binaries and caches are excluded. The checksum manifest refers to the supplied files before running any code.

## Related literature

- Xin Yu, Thiago Serra, Srikumar Ramalingam and Shandian Zhe (2022), [The Combinatorial Brain Surgeon](https://proceedings.mlr.press/v162/yu22f.html). Prior work on cancellation in joint weight pruning.
- Brandon Paulsen, Jingbo Wang and Chao Wang (2020), [ReluDiff](https://arxiv.org/abs/2001.03662). Prior work on bounding output differences for related neural networks.
- Dmitry Batenkov and Yosef Yomdin, [Geometry and Singularities of the Prony Mapping](https://arxiv.org/abs/1301.1336), section 6. Mathematical context for finite differences near colliding nodes.
- [Digits dataset and loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). The input arrays are reconstructed locally by scikit-learn.

These sources provide context. The specific numerical bounds and arguments for this experiment are given in this archive.
