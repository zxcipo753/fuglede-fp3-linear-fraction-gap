# Cardinality Gaps, Sublinear Moment Degrees, and Directions for Spectral Sets in $\mathbb{F}_p^3$

[Peiwei Wu](https://orcid.org/0009-0008-3096-1669) and [Qian Peng](https://orcid.org/0009-0009-2486-2485) · 11 December 2026 · [Zenodo DOI: 10.5281/zenodo.25061668](https://doi.org/10.5281/zenodo.25061668)

[Manuscript (PDF)](fuglede_fp3_linear_fraction_gap.pdf) · [LaTeX source](manuscript/fuglede_fp3_linear_fraction_gap.tex) · [GitHub release](https://github.com/zxcipo753/fuglede-fp3-linear-fraction-gap/releases/tag/v2.0.0)

## Mathematical results

Let $(S,A)$ be a spectral pair of size $kp$ in $\mathbb F_p^3$, where $p$ is an odd prime and $2\le k<p$. Write $d_X$ for the first nonzero homogeneous moment degree of $X$, $D(X)$ for its difference directions and $Z_X$ for its uniform plane normals.

- Every pair satisfies $p-k>p/9$. For fixed $k$, both moment degrees are $o(p)$ and all four direction sets $D(S),D(A),Z_S,Z_A$ have size $o(p^2)$. Neither member lies on a space curve of bounded degree for sufficiently large $p$.
- At $k=2$, both moment degrees lie between $\lceil(2p)^{1/3}\rceil$ and $(p+1)/2$ for $p\ge5$. The upper bounds improve to $\lfloor p/4+19/2\rfloor$ for $p\ge479$ and $\lfloor p/6+25/2\rfloor$ for $p\ge2{,}400{,}000$. At $p=577$ the upper bound is $153$.
- Two disjoint parabolas attain the maximum planar moment strength $(p+1)/2$ for a non-striped $2p$-point set. If either member of a spectral pair is supported on an affine quadric, then $k\le(p-1)/2$.
- For all sufficiently large primes, nonspectral $2p$-point caps exist with $O(\sqrt p)$ points per plane and $O(p^{3/2})$ directions. At $p=1009$ one such cap has exactly $305{,}707$ directions, no uniform normal and at most $106$ points per plane.

The spectral-to-tiling conjecture in dimension three is open for general prime fields, including the all-large-prime case at $k=2$.

## Reproducing the finite calculations

The standalone verifier uses the Python 3.8+ standard library. Run either command from the repository root. Both execute the full suite and produce identical output.

~~~sh
python3 -I -B verify.py
python3 -O -I -B verify.py
~~~

The suite checks cyclotomic valuations and equality cases, Smith layers, planar enumerations, plane pencils, the two-conic semidefinite bound, four-dimensional spectral pairs and Hermitian examples. It also evaluates the two-copy hyperplane count, the six-conic example at $p=2{,}400{,}001$, and cap searches at seven small primes. It reconstructs the $p=1009$ cap in order and verifies its SHA-256 digest, **b76fa0e7ce9ad09b00575128a1c83b1cfe46653b75f4e7aab731cef5bd62ec0c**, on the concatenation of its unsigned coordinate bytes. The uniform theorems are proved in the manuscript.

## Build and release files

~~~sh
tectonic --outdir . manuscript/fuglede_fp3_linear_fraction_gap.tex
~~~

The release contains the PDF, a source archive, the standalone verifier and a checksum manifest. Place all four downloads together and run the command below. The archive contains the TeX source, PDF, verifier and citation metadata.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
~~~

Correspondence may be sent to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au). The work is licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
