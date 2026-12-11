# Cardinality Gaps, Sublinear Moment Degrees, and Directions for Spectral Sets in $\mathbb{F}_p^3$

[Peiwei Wu](https://orcid.org/0009-0008-3096-1669) and [Qian Peng](https://orcid.org/0009-0009-2486-2485) · 11 December 2026 · [Zenodo DOI: 10.5281/zenodo.25077513](https://doi.org/10.5281/zenodo.25077513)

[Manuscript (PDF)](fuglede_fp3_linear_fraction_gap.pdf) · [LaTeX source](manuscript/fuglede_fp3_linear_fraction_gap.tex) · [GitHub release](https://github.com/zxcipo753/fuglede-fp3-linear-fraction-gap/releases/tag/v3.0.0)

## Mathematical results

Let $(S,A)$ be a spectral pair of size $kp$ in $\mathbb F_p^3$, where $p$ is an odd prime and $2\le k<p$. Write $d_X$ for the first nonzero homogeneous moment degree of $X$, $D(X)$ for its difference directions and $Z_X$ for its uniform plane normals.

- **Universal lower bound and cardinality gap.** Every spectral pair satisfies $d_S,d_A\ge k+1$ (and $d_S,d_A\ge 4$ at $k=2$, $p\ge 5$), $p-k>5p/21$ for every odd prime $p$, and $\liminf_{p\to\infty}(p-k)/p\ge\beta_*>0.241$, proved via indicator-gradient planar rigidity and coupled compulsory-energy incidence bounds.
- **Spectral pairs in $\mathbb F_{13}^3$.** Sizes $104$ ($k=8$) and $78$ ($k=6$) are excluded completely, and sizes $52$ ($k=4$) and $39$ ($k=3$) are restricted to $d_S,d_A\in\{6,7\}$ and $d_S,d_A\in\{5,6,7\}$, respectively, leaving only sizes $39$ and $52$ open in $\mathbb F_{13}^3$.
- **Order-$p$ affine symmetries and quadrics.** For every odd prime $p\ge 5$, no member of a spectral pair admits an affine symmetry of order $p$, lies on a smooth hyperbolic quadric, an elliptic paraboloid, a singular affine quadric (including parabolic cylinders), a cubic cylinder $y=x^3$ ($p\equiv 1\pmod 3$), or a quadratic carry lift, nor on any affine quadric when $k\ge(p-1)/2$. On the sole remaining secant-$H_\infty$ elliptic-quadric chart, plane sections are bounded by $(p+1)/2$ (elliptic) and $(p+3)/2$ (hyperbolic), with split-discriminant clique obstructions analyzed.
- **Fixed-$k$ sparsity and size $2p$.** For fixed $k$, both moment degrees are $o(p)$, all four direction sets $D(S),D(A),Z_S,Z_A$ have size $o(p^2)$, and neither member lies on a space curve of bounded degree for sufficiently large $p$. At $k=2$, every affine plane contains at most $2\lfloor(p+5)/4\rfloor$ points ($p\ge 11$), the parallel-chord product satisfies $H_SH_A\ge p((p^2-2)/Q)^2$ (with $p-1$ parallel chords on one side forcing $p$ on the other), and moment degrees lie between $\max(4,\lceil(2p)^{1/3}\rceil)$ and $(p+1)/2$ for $p\ge 5$, improving to $\lfloor p/4+19/2\rfloor$ for $p\ge 479$ and $\lfloor p/6+25/2\rfloor$ for $p\ge 2{,}400{,}000$.
- **Nonspectral $2p$-point caps.** For all sufficiently large primes, nonspectral $2p$-point caps exist with $O(\sqrt p)$ points per plane and $O(p^{3/2})$ directions. At $p=1009$ one such cap has exactly $305{,}707$ directions, no uniform normal and at most $106$ points per plane.

The spectral-to-tiling conjecture in dimension three remains open for general prime fields, including sizes $39$ and $52$ in $\mathbb F_{13}^3$ and the all-large-prime case at $k=2$.

## Reproducing the finite calculations

The standalone verifier uses the Python 3.8+ standard library. Run either command from the repository root. Both execute the full suite and produce identical output.

~~~sh
python3 -I -B verify.py
python3 -O -I -B verify.py
~~~

The suite checks the rational-interval and shifted-cubic inequalities for $p-k>5p/21$ and $\beta_*>0.241$, the finite edge cases $p=13,g\le 3$ and $p=17,g\le 4$, and all finite checks in $\mathbb F_{13}^3$ (size-$104$ charging, degree-$\le 4$ univariate energy spectra, quadratic pencil partitions, $14$ affine orbits of $6$-subsets and $7$ affine orbits of $4$-subsets for two-full-normal grids, degree-$7$/$8$ graph-moment checks, and all $39{,}600$ Type-C quartic pencils at $k=3,d=8$). It also verifies the split-discriminant clique construction for $5\le p\le 19$, harmonic resonances for $5\le p\le 13$, cyclotomic valuations and equality cases, Smith layers, planar enumerations, plane pencils, the two-conic semidefinite bound, four-dimensional spectral pairs, Hermitian examples, the two-copy hyperplane count, the six-conic example at $p=2{,}400{,}001$, and cap searches at seven small primes (including the $p=1009$ cap SHA-256 digest **b76fa0e7ce9ad09b00575128a1c83b1cfe46653b75f4e7aab731cef5bd62ec0c**). The uniform theorems are proved in the manuscript.

## Build and release files

~~~sh
tectonic --outdir . manuscript/fuglede_fp3_linear_fraction_gap.tex
~~~

The release contains the PDF, a source archive, the standalone verifier and a checksum manifest. Place all four downloads together and run the command below. The archive contains the TeX source, PDF, verifier and citation metadata.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
~~~

Correspondence may be sent to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au). The work is licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
