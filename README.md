# A Linear-Fraction Cardinality Gap for Spectral Sets in $\mathbb{F}_p^3$

Peiwei Wu and Qian Peng · 10 December 2026 · [Zenodo DOI](https://doi.org/10.5281/zenodo.25050991)

[Read the paper](fuglede_fp3_linear_fraction_gap.pdf) · [LaTeX source](manuscript/fuglede_fp3_linear_fraction_gap.tex)

Suppose a spectral set in three dimensions over an odd prime field has size $kp$ with $2\le k<p$. Then $p-k>p/9$. This excludes the entire interval $[8p^2/9,p^2)$ for every odd prime. The spectral-to-tiling implication in dimension three remains open for arbitrary odd primes.

Projecting along a direction absent from the difference set gives $gp$ missing points in an affine plane, where $g=p-k$. An inverse theorem for polynomial moments forces these points onto full parallel lines when $g\le p/9$. The resulting plane counts contradict an incidence congruence. For $k=o(p)$, quadratic-character convolution bounds the first nonzero moment degree by $(p-1)/2+(1+o(1))k$. At $k=2$ the bound improves to $(p+1)/2$ for every prime $p\ge577$.

## Finite examples

Run the exact checks with Python 3.8 or later. The script uses the standard library.

```sh
python3 verify.py
```

The suite evaluates integer cyclotomic division, modular moments, quadratic-character convolution, projective polarity, plane pencils, directional variance, conic caps and four-dimensional spectral pairs at $p=3,5,7,11,13,17,19,23$. Additional examples exercise the second planar inverse hypothesis at $p=83$ and the four-shift character count at $p=1009$. The general theorems are proved in the manuscript.

## Building and checking the release

Compile the manuscript from the repository root with Tectonic.

```sh
tectonic --outdir . manuscript/fuglede_fp3_linear_fraction_gap.tex
```

The PDF, source archive and release checksums are available on [GitHub](https://github.com/zxcipo753/fuglede-fp3-linear-fraction-gap/releases/tag/v1.0.0) and [Zenodo](https://doi.org/10.5281/zenodo.25050991). To verify the downloads, put all three files in one directory and run the following command. The archive includes a second manifest for its unpacked contents.

```sh
shasum -a 256 -c SHA256SUMS.txt
```

The work is licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
