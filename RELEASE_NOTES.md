# Ordered differences and neural compression · v1.0.0

A change of variable from ordered rational difference chains turns a rational activation with denominator (1+t^2)^4 into a finite Fourier series. This gives an exact formula for deleting one repeated quadratic factor and, with an adjustable output bias, a two-coordinate score.

On a panel of 1,472 rational responses from 20 frozen classifiers, 520 profiles pass the absolute error threshold 0.02 with a fixed bias and 590 with a free constant. With fixed linear maps and independent real inputs, the exact block optimum under a 0.02 budget per output coordinate totals 112 conversions. In an empirical distillation, a rank-16 input map with one shared quartic response cuts parameter storage by 50.58% with no changed test decision, while an unrestricted quartic performs about as well.

The release includes the English research note, proofs, interval certificates, verification code, data, trained models and CPU timing records. For a clean replay, extract the release ZIP, check the files with `sha256sum -c SHA256SUMS` and follow README.md.

The results are exploratory and await independent review. The frozen input arrays are the same as those of the companion study *Input Rank and Activation Degree in Rational Network Compression*; their original training history is unavailable.

Author — Gabriel Magalhães Nunes Guimarães · ORCID 0000-0001-6289-2233

License — CC BY 4.0

Repository — https://github.com/gabrielguimaraessani/phase-rank

Related work — https://doi.org/10.5281/zenodo.25727470
