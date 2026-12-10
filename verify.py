#!/usr/bin/env python3
"""Exact checks for spectral pairs, plane sections and directions. Python 3.8+."""

import argparse
import ast
import hashlib
import io
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import comb, gcd, isqrt
from pathlib import Path
from random import Random


def require(cond, msg="check failed"):
    if not cond:
        raise RuntimeError(msg)


def dot(left, right):
    if len(left) == 3:
        return left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
    if len(left) == 2:
        return left[0] * right[0] + left[1] * right[1]
    return sum(x * y for x, y in zip(left, right))


def projective(vector, p):
    pivot = next(x % p for x in vector if x % p)
    inverse = pow(pivot, -1, p)
    return tuple(x * inverse % p for x in vector)


def profile(points, normal, p):
    counts = [0] * p
    for point in points:
        counts[dot(point, normal) % p] += 1
    return counts


def chord_counts(points, p):
    counts = Counter()
    for left, right in combinations(points, 2):
        direction = projective(tuple(x - y for x, y in zip(left, right)), p)
        counts[direction] += 2
    return counts


def characters(p):
    squares = {x * x % p for x in range(1, p)}
    return [0] + [1 if x in squares else -1 for x in range(1, p)]


def valuation(coefficients, p):
    """Divide by 1-zeta in Z[T]/Phi_p(T) until the residue is a unit."""
    row = list(coefficients)
    if min(row) == max(row):
        return None
    order = 0
    while sum(row) % p == 0:
        # Subtracting a constant vector preserves the cyclotomic integer.
        mean = sum(row) // p
        partial = 0
        quotient = []
        for coefficient in row:
            partial += coefficient - mean
            quotient.append(partial)
        require(quotient[-1] == 0)
        require(all(quotient[i] - quotient[i - 1] == row[i] - mean for i in range(p)))
        row = quotient
        order += 1
    return order


def convolution(row, character):
    p = len(row)
    return [
        sum(a * character[(t - x) % p] for x, a in enumerate(row) if a)
        for t in range(p)
    ]


def fourier_determinant(p):
    """The Vandermonde product for the p-by-p Fourier matrix, modulo T^p-1."""
    det = [1] + [0] * (p - 1)
    for i, j in combinations(range(p), 2):
        det = [det[(t - j) % p] - det[(t - i) % p] for t in range(p)]
    require(2 * valuation(det, p) == p * (p - 1))
    norm_square = [sum(det[s] * det[(s - t) % p] for s in range(p)) for t in range(p)]
    norm_square[0] -= p**p
    require(len(set(norm_square)) == 1)


def check_profile(counts, p, character, powers):
    """Compare integer division, modular moments, support and energy."""
    k, remainder = divmod(sum(counts), p)
    require(remainder == 0 and 0 < k < p and 0 <= min(counts) <= max(counts) <= p)
    row = [n - k for n in counts]
    order = valuation(counts, p)
    if not any(row):
        require(order is None)
        return
    first = next((i for i in range(1, p - 1) if dot(counts, powers[i]) % p), None)
    if first is None:
        require(set(counts) == {0, p})
        require(order == p - 1)
    else:
        require(first == order)
    require(sum(a != 0 for a in row) >= order + 1)
    energy = dot(row, row)
    require(energy >= sum(abs(a) for a in row) >= 2 * order)
    require((p * energy) ** (p - 1) >= (p - 1) ** (p - 1) * p ** (2 * order))

    half = (p - 1) // 2
    if order > half:
        numerator = convolution(row, character)
        require(all(a % p == 0 for a in numerator))
        b = [a // p for a in numerator]
        require(sum(b) == 0 and valuation(b, p) == order - half)
        require(all(dot(b, powers[i]) % p == 0 for i in range(order - half)))
        require(row == [character[-1] * a for a in convolution(b, character)])
        require(energy == p * dot(b, b) and energy >= 2 * p * (order - half))


def profile_examples(p, character, powers, rng):
    for k in sorted({1, 2, p // 2, p - 1}):
        check_profile([k] * p, p, character, powers)
        check_profile([p] * k + [0] * (p - k), p, character, powers)
        counts = [k] * p
        for _ in range(4 * p):
            x, y = rng.sample(range(p), 2)
            if counts[x] and counts[y] < p:
                counts[x] -= 1
                counts[y] += 1
        check_profile(counts, p, character, powers)

    for order in (3, 4):
        if order > p - 2:
            continue
        row = [p // 2] * p
        for i in range(order + 1):
            row[i] += (-1) ** (order - i) * comb(order, i)
        if 0 <= min(row) <= max(row) <= p:
            require(valuation(row, p) == order)
            check_profile(row, p, character, powers)

    # Equality in the character-convolution bound with a non-extreme profile.
    for b, step in [([1, -1], 1), ([1, -1, -1, 1], 2)]:
        if p < (5 if step == 1 else 11):
            continue
        b += [0] * (p - len(b))
        k = 2 if step == 1 else p // 2
        counts = [k + character[-1] * z for z in convolution(b, character)]
        require(valuation(counts, p) == (p - 1) // 2 + step)
        require(sum((a - k) ** 2 for a in counts) == 2 * p * step)
        check_profile(counts, p, character, powers)


def directions3(p):
    return (
        [(1, x, y) for x in range(p) for y in range(p)]
        + [(0, 1, y) for y in range(p)]
        + [(0, 0, 1)]
    )


def polarity(p):
    directions = directions3(p)
    lines = {v: [u for u in directions if dot(u, v) % p == 0] for v in directions}
    for v in directions:
        require(len(lines[v]) == p + 1)
        twice = Counter(w for u in lines[v] for w in lines[u])
        require(len(twice) == p * p + p + 1)
        require(twice.pop(v) == p + 1 and set(twice.values()) == {1})
    return lines


def incidence_examples(points, p, lines, character, powers):
    size = len(points)
    k = size // p
    gap = p - k
    maximum = size * gap
    pencil = {u: profile(points, u, p) for u in lines}
    energy = {u: sum((a - k) ** 2 for a in counts) for u, counts in pencil.items()}
    chords = chord_counts(points, p)
    cap = max(max(a) for a in pencil.values()) <= p
    require(sum(energy.values()) == size * (p * p - k))
    require(sum(chords.values()) == size * (size - 1))
    anchor = points[0]
    for v, normals in lines.items():
        require(sum(energy[u] for u in normals) == maximum + p * chords[v])
        # Two distinct normal directions form coordinates on the quotient.
        a, b = normals[:2]
        at = (dot(a, anchor) % p, dot(b, anchor) % p)
        line_size = sum((dot(a, x) % p, dot(b, x) % p) == at for x in points)
        total = sum(pencil[u][dot(u, anchor) % p] for u in normals)
        require(total == size + p * line_size)
        if 0 < k < p:
            require(any(energy[u] for u in normals))
        if cap and all(energy[u] in (0, maximum) for u in normals):
            require((k * sum(energy[u] == 0 for u in normals)) % p == 0)
        if cap and k < p:
            check_profile(pencil[v], p, character, powers)
    q = len(lines)
    sum_chords = sum(chords.values())
    var_chords = q * sum(x * x for x in chords.values()) - sum_chords**2
    var_energy = q * sum(x * x for x in energy.values()) - sum(energy.values()) ** 2
    require(var_energy == p * var_chords)
    require(len(chords) * (var_chords + sum_chords**2) >= q * sum_chords**2)
    if cap and 0 < k < p:
        require(max(energy.values()) <= maximum)
        require(
            var_chords * (size - 1) ** 2
            <= (sum_chords**2 * (p * p - k) * ((gap - 1) * p + gap + 1))
        )
        first = next(
            (
                i
                for i in range(1, p - 1)
                if any(dot(row, powers[i]) % p for row in pencil.values())
            ),
            None,
        )
        if first is not None:
            require(sum(e == 0 for e in energy.values()) <= p * first)
            require((p - 1 - first) * (2 * min(k, gap) + 1) >= p)
        if (
            all(any(energy[u] == 0 for u in normals) for normals in lines.values())
            and k >= 2
        ):
            require(first is not None)
    return pencil, chords, energy


def conics(p, c):
    return [(x, x * x % p, 0) for x in range(p)] + [
        (y, c * y * y % p, 1) for y in range(p)
    ]


def check_conics(p, character):
    for c in range(1, p):
        points = conics(p, c)
        counts = chord_counts(points, p)
        expected = p * p + 1 if c == 1 else p * (p + 1) // 2 + p
        require(len(counts) == expected)
        for x in points:
            from_x = {
                projective(tuple(a - b for a, b in zip(y, x)), p)
                for y in points
                if y != x
            }
            require(len(from_x) == 2 * p - 1)
        if c == 1:
            continue
        for r, s, t in directions3(p):
            uniform = max(profile(points, (r, s, t), p)) == 2
            if s:
                criterion = (
                    character[c] == -1 and (4 * c * s * t - (1 - c) * r * r) % p == 0
                )
            else:
                criterion = r != 0
            require(uniform == criterion)


def moment_strength(points, p):
    """First nonzero bivariate monomial sum, truncated at p-1."""
    coords = list(points)
    powers = [[pow(x, i, p) for i in range(p - 1)] for x in range(p)]
    for degree in range(p - 1):
        for i in range(degree + 1):
            j = degree - i
            if sum(powers[x][i] * powers[y][j] for x, y in coords) % p:
                return degree
    return p - 1


def inverse_regimes(n, strength, p):
    first = 9 * n <= p * p and 8 * strength > 7 * p
    excess = 2 * strength - p
    second = excess > 0 and excess * excess > 32 * n
    return first, second


def planar_example(points, p):
    require(points and len(set(points)) == len(points))
    d = moment_strength(points, p)
    regimes = inverse_regimes(len(points), d, p)
    axes = [(1, i) for i in range(p)] + [(0, 1)]
    lines = any(set(profile(points, a, p)) <= {0, p} for a in axes)
    if any(regimes):
        require(lines)
    return d, regimes, lines


def planar_examples(p, rng):
    plane = set(product(range(p), repeat=2))
    for g in range(1, max(1, p // 9) + 1):
        stripes = {(x, (3 * x + t) % p) for t in range(g) for x in range(p)}
        d, regimes, striped = planar_example(stripes, p)
        require(striped and d == p - 1)
        if p >= 11:
            require(regimes[0])
        shifted = stripes - {(0, 0)} | {(0, g)}
        require(planar_example(shifted, p) == (1, (False, False), False))
        crossing = stripes | {(0, y) for y in range(p)}
        require(planar_example(crossing, p)[0] == 0)
    planar_example({(x, x * x % p) for x in range(p)}, p)
    planar_example(rng.sample(sorted(plane), 2 * p), p)


def check_quotients(points, p, pencils, chords, rng):
    plane = set(product(range(p), repeat=2))
    missing = [v for v in pencils if v not in chords]
    require(missing)
    for v in rng.sample(missing, min(3, len(missing))):
        a, b = pencils[v][:2]
        image = {(dot(x, a) % p, dot(x, b) % p) for x in points}
        require(len(image) == len(points))
        holes = plane - image
        require(len(holes) == p * (p - len(points) // p))
        occupied_strength, _, _ = planar_example(image, p)
        hole_strength, _, _ = planar_example(holes, p)
        require(occupied_strength == hole_strength)


def four_dimensional_pair(p, nu):
    a = (1 - pow(nu, -1, p)) * pow(4, -1, p) % p
    b = (nu - 1) * pow(4, -1, p) % p
    points = [(t, 0, t * t % p, 0) for t in range(p)] + [
        (0, t, nu * t * t % p, 1) for t in range(p)
    ]
    spectrum = [(i, i, 0, a * i * i % p) for i in range(p)] + [
        (j, nu * j % p, 1, b * j * j % p) for j in range(p)
    ]
    require(len(set(spectrum)) == len(set(points)) == 2 * p)
    matrix = [[dot(v, x) % p for x in points] for v in spectrum]
    for rows in (matrix, list(zip(*matrix))):
        for left, right in combinations(rows, 2):
            counts = Counter((x - y) % p for x, y in zip(left, right))
            require(len(counts) == p and set(counts.values()) == {2})
    require(p**4 % (2 * p) != 0)


def four_shift_counts(p, shifts, all_signs=False):
    character = characters(p)
    signs = [tuple(character[(t - x) % p] for x in shifts) for t in range(p)]
    for degree in range(1, 5):
        for indices in combinations(range(4), degree):
            terms = [1] * p
            for i in indices:
                terms = [term * row[i] for term, row in zip(terms, signs)]
            require(sum(terms) ** 2 <= (degree - 1) ** 2 * p)
    if all_signs:
        require({s for s in signs if 0 not in s} == set(product((-1, 1), repeat=4)))


def variance_constants(p):
    for gap in range(1, p // 9 + 1):
        k = p - gap
        numerator = (p * p - k) * ((gap - 1) * p + gap + 1)
        require(64 * numerator <= 9 * (k * p - 1) ** 2)
    require(8 * 64 > 7 * 73)


def run(p):
    rng = Random(1729 + p)
    character = characters(p)
    powers = [[pow(t, i, p) for t in range(p)] for i in range(p)]
    lines = polarity(p)
    fourier_determinant(p)
    profile_examples(p, character, powers, rng)
    check_conics(p, character)
    points = conics(p, p - 1)
    _, chords, _ = incidence_examples(points, p, lines, character, powers)
    check_quotients(points, p, lines, chords, rng)
    line = [(t, 0, 0) for t in range(p)]
    curve = [(t, t * t % p, t**3 % p) for t in range(p)]
    _, line_chords, line_energy = incidence_examples(line, p, lines, character, powers)
    _, curve_chords, curve_energy = incidence_examples(
        curve, p, lines, character, powers
    )
    require(all(line_energy[v] == 0 for v in curve_chords))
    require(all(curve_energy[v] == 0 for v in line_chords))
    mixed = sum(
        line_energy[v] * sum(curve_energy[u] for u in normals)
        for v, normals in lines.items()
    )
    require(mixed == p * (p - 1) * sum(line_energy.values()))
    # A graph above the coordinate plane has its two-dimensional Fourier spectrum.
    graph = [(x, y, (x * x + y * y) % p) for x, y in product(range(p), repeat=2)]
    flat = [(x, y, 0) for x, y in product(range(p), repeat=2)]
    for v in [(1, t, 0) for t in range(p)] + [(0, 1, 0)]:
        require(profile(graph, v, p) == profile(flat, v, p) == [p] * p)
    elliptical = [
        (x, y, (x * x - character.index(-1) * y * y) % p)
        for x, y in rng.sample(list(product(range(p), repeat=2)), 2 * p)
    ]
    incidence_examples(elliptical, p, lines, character, powers)
    planar_examples(p, rng)
    four_dimensional_pair(p, character.index(-1))
    variance_constants(p)
    if p >= 5:
        four_shift_counts(p, rng.sample(range(p), 4))
    print("p = {:2d}  passed".format(p))


def larger_profile_examples():
    # The second planar regime requires larger p even for a single line.
    p = 83
    stripes = {(x, (5 * x + y) % p) for x in range(p) for y in (0, 1)}
    require(planar_example(stripes, p) == (p - 1, (True, True), True))
    require(
        planar_example(stripes - {(0, 0)} | {(0, 2)}, p) == (1, (False, False), False)
    )
    single_line = {(x, 5 * x % p) for x in range(p)}
    require(moment_strength(single_line, p) >= 70)
    require(inverse_regimes(len(single_line), 70, p) == (False, True))
    for prime in (83, 101, 1009):
        variance_constants(prime)
    four_shift_counts(1009, [0, 1, 19, 137], all_signs=True)
    print("Planar inverse example at 83 and four-shift example at 1009 passed.")


def pair4(p):
    nu = characters(p).index(-1)
    a = (1 - pow(nu, -1, p)) * pow(4, -1, p)
    b = (nu - 1) * pow(4, -1, p)
    s = [(x, 0, x * x % p, 0) for x in range(p)]
    s += [(0, x, nu * x * x % p, 1) for x in range(p)]
    t = [(y, y, 0, a * y * y % p) for y in range(p)]
    t += [(y, nu * y % p, 1, b * y * y % p) for y in range(p)]
    return s, t


def exponents(s, a, p):
    return [[dot(u, x) % p for x in s] for u in a]


def balance(h, p):
    for matrix in (h, list(zip(*h))):
        for x, y in combinations(matrix, 2):
            bins = Counter((a - b) % p for a, b in zip(x, y))
            if len(bins) != p or len(set(bins.values())) != 1:
                return False
    return True


def dephase(h, p):
    return [
        [(v - row[0] - h[0][j] + h[0][0]) % p for j, v in enumerate(row)] for row in h
    ]


def rank_mod(rows, p):
    basis = {}
    for row in rows:
        v = [x % p for x in row]
        for j in sorted(basis):
            if v[j]:
                c = v[j]
                v = [(a - c * b) % p for a, b in zip(v, basis[j])]
        j = next((j for j, x in enumerate(v) if x), None)
        if j is not None:
            inv = pow(v[j], -1, p)
            basis[j] = [x * inv % p for x in v]
    return len(basis)


def trunc_mul(a, b, p):
    n = len(a)
    out = [0] * n
    for i, x in enumerate(a):
        if x:
            for j in range(n - i):
                out[i + j] += x * b[j]
    return [x % p for x in out]


def trunc_inv(a, p):
    out = [pow(a[0], -1, p)]
    for d in range(1, len(a)):
        out.append(-out[0] * sum(a[j] * out[d - j] for j in range(1, d + 1)) % p)
    return out


def smith_layers(h, p):
    """All exponents <p, computed without assuming orthogonality.

    Dephase, remove a unit pivot, divide the other entries by pi.
    O/(pi^(p-1)) = F_p[t]/(t^(p-1)) makes the remaining steps exact.
    """
    d = dephase(h, p)
    coeff = [
        [(-1) ** j * comb(t, j) % p if j <= t else 0 for j in range(1, p)]
        for t in range(p)
    ]
    mat = [[coeff[t][:] for t in row[1:]] for row in d[1:]]
    out = [1]
    for v in range(1, p):
        pivots = 0
        while mat and mat[0]:
            pivot = next(
                (
                    (i, j)
                    for i, row in enumerate(mat)
                    for j, x in enumerate(row)
                    if x[0]
                ),
                None,
            )
            if pivot is None:
                break
            i, j = pivot
            row = mat.pop(i)
            inv = trunc_inv(row[j], p)
            row = [trunc_mul(x, inv, p) for c, x in enumerate(row) if c != j]
            for i, other in enumerate(mat):
                c = other.pop(j)
                if any(c):
                    mat[i] = [
                        [(x - y) % p for x, y in zip(z, trunc_mul(c, u, p))]
                        for z, u in zip(other, row)
                    ]
            pivots += 1
        out.append(pivots)
        require(all(x[0] == 0 for row in mat for x in row))
        mat = [[x[1:] for x in row] for row in mat]
    return out


def toeplitz_layers(h, p):
    """Second calculation by F_p-ranks of multiplication on truncated modules."""
    centered = [row[1:] for row in dephase(h, p)[1:]]
    n = len(centered)
    coeff = [
        [[(-1) ** j * comb(x, j) % p if x >= j else 0 for x in row] for row in centered]
        for j in range(1, p)
    ]
    out = [1]
    prev_rank = prev_cumulative = 0
    for prec in range(1, p):
        rows = []
        for t in range(prec):
            for i in range(n):
                rows.append(
                    [
                        v
                        for j in range(prec)
                        for v in (coeff[t - j][i] if j <= t else [0] * n)
                    ]
                )
        rk = rank_mod(rows, p)
        cumulative = rk - prev_rank
        out.append(cumulative - prev_cumulative)
        prev_rank, prev_cumulative = rk, cumulative
    return out


def brute_minors_valuation(h, p):
    """Independent cyclotomic determinant computation on tiny minors."""
    from itertools import permutations

    rows = [0] * p
    for perm in permutations(range(len(h))):
        sign = (-1) ** sum(x > y for x, y in combinations(perm, 2))
        rows[sum(h[i][j] for i, j in enumerate(perm)) % p] += sign
    return valuation(rows, p)


def finite_smith():
    for p in (3, 5, 7, 11):
        s, a = pair4(p)
        h = exponents(s, a, p)
        require(balance(h, p))
        hist = smith_layers(h, p)
        require(hist == toeplitz_layers(h, p))
        require(hist == hist[::-1] and sum(hist) == 2 * p)
        require(hist[1] == rank_mod(dephase(h, p), p) == 4)
        line = [(x, 0, 0) for x in range(p)]
        curve = [(x, x * x % p, x**3 % p) for x in range(p)]
        f = exponents(line, curve, p)
        require(balance(f, p) and smith_layers(f, p) == [1] * p)
        flat = [(x, y, 0) for x, y in product(range(p), repeat=2)]
        graph = [(x, y, (x * x + y * y) % p) for x, y, _ in flat]
        plane = exponents(graph, flat, p)
        # The full plane matrix is an exact tensor product, including its upper half.
        require(
            all(
                plane[i][j] == (f[i // p][j // p] + f[i % p][j % p]) % p
                for i in range(p * p)
                for j in range(p * p)
            )
        )
        if p <= 7:
            require(balance(plane, p))
            require(smith_layers(plane, p) == list(range(1, p + 1)))
        require(all(sum(hist[: r + 1]) <= comb(r + 4, 4) for r in range(p)))
        print("Smith p={}, 4D={}, 3D line=one in every degree".format(p, hist))
    rng = Random(230911)
    for p in (3, 5, 7):
        for _ in range(4):
            n = 4
            h = [[rng.randrange(p) for j in range(n)] for i in range(n)]
            hist = smith_layers(h, p)
            real = []
            for k in range(1, n + 1):
                vals = [
                    brute_minors_valuation([[h[i][j] for j in cols] for i in rows], p)
                    for rows in combinations(range(n), k)
                    for cols in combinations(range(n), k)
                ]
                vals = [v for v in vals if v is not None]
                if not vals:
                    break
                real.append(min(vals))
            elementary = [a - b for a, b in zip(real, [0] + real)]
            require(hist == [elementary.count(i) for i in range(p)])


def dirs(p, dim=3):
    return [
        tuple([0] * i + [1] + list(tail))
        for i in range(dim)
        for tail in product(range(p), repeat=dim - i - 1)
    ]


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def profiles(s, p):
    out = {}
    for u in dirs(p, len(next(iter(s)))):
        row = [0] * p
        for x in s:
            row[dot(u, x) % p] += 1
        out[u] = row
    return out


def chords(s, p):
    return Counter(projective(sub(x, y), p) for x, y in combinations(s, 2))


def polynomial_rows(points, p, deg, homogeneous=False):
    n = len(points[0])

    def powers(k, total):
        if k == 1:
            yield (total,)
        else:
            for e in range(total + 1):
                for rest in powers(k - 1, total - e):
                    yield (e,) + rest

    indices = [
        v
        for i in (range(deg, deg + 1) if homogeneous else range(deg + 1))
        for v in powers(n, i)
    ]
    result = []
    for point in points:
        row = []
        for powers_at in indices:
            value = 1
            for x, i in zip(point, powers_at):
                value = value * pow(x, i, p) % p
            row.append(value)
        result.append(row)
    return result


def first_degree(points, p):
    for d in range(p - 1):
        rows = polynomial_rows(points, p, d, homogeneous=True)
        if any(sum(col) % p for col in zip(*rows)):
            return d
    return p - 1


def profile_check(row, p, k, chi):
    centered = [x - k for x in row]
    j = valuation(row, p)
    if j is None:
        require(not any(centered))
        return
    e = sum(x * x for x in centered)
    local = next(
        (i for i in range(1, p - 1) if sum(t**i * n for t, n in enumerate(row)) % p),
        p - 1,
    )
    require(j == local and (j == p - 1) == (set(row) == {0, p}))
    require(sum(x != 0 for x in centered) >= j + 1)
    require(e >= sum(abs(x) for x in centered) >= 2 * j)
    require((p * e) ** (p - 1) >= (p - 1) ** (p - 1) * p ** (2 * j))
    if j > (p - 1) // 2:
        conv = lambda seq: [
            sum(a * chi[(t - x) % p] for x, a in enumerate(seq)) for t in range(p)
        ]
        b = conv(centered)
        require(all(x % p == 0 for x in b))
        b = [x // p for x in b]
        require([chi[-1] * x for x in conv(b)] == centered)
        require(e == p * sum(x * x for x in b) and e >= 2 * p * (j - (p - 1) // 2))


def max_square(total, maximum):
    full, rem = divmod(total, maximum)
    return full * maximum**2 + rem**2


def plane_stats(s, p, pencils, *, all_profiles=True):
    rows = profiles(s, p)
    k, rem = divmod(len(s), p)
    require(not rem)
    c = chords(s, p)
    e = {u: sum((x - k) ** 2 for x in row) for u, row in rows.items()}
    n, q = len(s), len(e)
    M = n * (p - k)
    require(sum(e.values()) == n * (p * p - k))
    require(2 * sum(c.values()) == n * (n - 1))
    for v, pencil in pencils.items():
        require(sum(e[u] for u in pencil) == M + 2 * p * c[v])
    var_num = lambda a: q * sum(v * v for v in a) - sum(a) ** 2
    require(var_num(list(e.values())) == p * var_num([2 * c[v] for v in e]))
    require(len(c) * sum(x * x for x in c.values()) >= sum(c.values()) ** 2)
    if k < p and all(max(row) <= p for row in rows.values()):
        require(max(e.values()) <= M)
        s1 = n * (n - 1)
        require(
            var_num([2 * c[v] for v in e]) * (k * p - 1) ** 2
            <= (s1 * s1 * (p * p - k) * ((p - k - 1) * p + p - k + 1))
        )
        require(sum(x * x for x in e.values()) <= max_square(sum(e.values()), M))
        if all_profiles:
            chi = characters(p)
            for row in rows.values():
                profile_check(row, p, k, chi)
    return rows, c, e


def two_conic_lp(p, pencils):
    chi = characters(p)
    for c in range(1, p):
        s = conics(p, c)
        rows = profiles(s, p)
        mask = {u for u, row in rows.items() if row == [2] * p}
        orbit1 = {(1, 0, t) for t in range(p)}
        orbit2 = set()
        if chi[c] == -1:
            alpha = (pow(c, -1, p) - 1) * pow(4, -1, p) % p
            orbit2 = {projective((r, 1, alpha * r * r), p) for r in range(p)}
            clique = [(r, 0, (-alpha * r * r) % p) for r in range(p)] + [(0, 1, 0)]
            require(set(chords(clique, p)) <= mask)
        require(mask == orbit1 | orbit2)
        types = {
            (len(set(line) & orbit1), len(set(line) & orbit2))
            for line in pencils.values()
        }
        if orbit2:
            require({(0, 1), (1, 0)} <= types)
        else:
            require((0, 0) in types)
        # Nonzero eigenvalues at the candidate orbital LP optimum a=b=1/p.
        for i, j in types:
            require(1 + i + j - (len(orbit1) + len(orbit2)) // p >= 0)
        optimum = 1 + (p - 1) * (len(orbit1) + len(orbit2)) // p
        require(optimum == (2 * p - 1 if orbit2 else p))
    # Independently enumerate cliques in the smallest Cayley graph (up to translation).
    if p in (3, 5):
        c = chi.index(-1)
        allowed = {u for u, row in profiles(conics(p, c), p).items() if row == [2] * p}
        rays = [tuple(t * x % p for x in u) for u in allowed for t in range(1, p)]
        adj = [
            sum(
                1 << j
                for j, y in enumerate(rays)
                if i != j and projective(sub(x, y), p) in allowed
            )
            for i, x in enumerate(rays)
        ]

        def larger(mask, needed):
            if not needed:
                return True
            while mask.bit_length() and bin(mask).count("1") >= needed:
                bit = mask & -mask
                mask ^= bit
                if larger(mask & adj[bit.bit_length() - 1], needed - 1):
                    return True
            return False

        require(larger((1 << len(rays)) - 1, p))
        require(not larger((1 << len(rays)) - 1, p + 1))


def pencil_range(p, k=2):
    require(k == 2)
    m = (p - 1) // 2
    return [
        z
        for z in range(p + 1)
        if z <= p - 1 - (p + 4) // 5 and (z <= m or (z - m) * (p + 1 - z) <= 2 * p - 2)
    ]


def square_layer_tests(p):
    # For full affine span on both sides, the second layer is obtained by
    # compressing the quadratic kernel to the nullspaces of the linear part.
    rng = Random(8501 + p)
    linear_quad_points = [
        tuple((sgn if j == i else 0) % p for j in range(3))
        for i in range(3)
        for sgn in (1, -1)
    ]
    linear_quad_points += [
        tuple(int(j in pair) for j in range(3)) for pair in combinations(range(3), 2)
    ]
    raw_binom = [
        [comb(dot(a, x) % p, 2) % p for x in linear_quad_points]
        for a in linear_quad_points
    ]
    require(rank_mod(raw_binom, p) == 9)
    for n, d in [(min(2 * p, 14), 3), (2 * p, 4)]:
        if d == 4:
            s, a = pair4(p)
        else:
            grid = list(product(range(p), repeat=d))
            s, a = rng.sample(grid, n), rng.sample(grid, n)
        h = dephase(exponents(s, a, p), p)
        X = [sub(x, s[0]) for x in s[1:]]
        Y = [sub(x, a[0]) for x in a[1:]]
        if rank_mod(X, p) != d or rank_mod(Y, p) != d:
            continue
        h = [row[1:] for row in h[1:]]
        layers = smith_layers(exponents(s, a, p), p)
        # Rank of the bordered form is 2d plus the rank of its compression.
        border = [[0] * d + [x[i] for x in X] for i in range(d)]
        border += [list(y) + [x * x % p for x in row] for y, row in zip(Y, h)]
        require(layers[1] == d)
        require(all(sum(layers[: r + 1]) <= comb(r + d, d) for r in range(p)))
        require(layers[2] == rank_mod(border, p) - 2 * d)
        if all(
            rank_mod(polynomial_rows(points, p, 2), p) == comb(d + 2, 2)
            for points in (s, a)
        ):
            require(layers[2] == comb(d + 1, 2))


def local_controls(p, pencils):
    chi = characters(p)
    n = 2 * p
    conic = conics(p, chi.index(-1))
    rows, c, e = plane_stats(conic, p, pencils)
    require(len(c) == p * (p + 1) // 2 + p)
    require(max(c.values()) <= p and max(map(max, rows.values())) == p)
    require(first_degree(conic, p) == min(p - 1, (p + 1) // 2))
    for v, pencil in pencils.items():
        z = sum(e[u] == 0 for u in pencil)
        for u in pencil:
            if e[u] and set(rows[u]) != {0, p}:
                require(valuation(rows[u], p) >= min(z, p - 1))
        if not any(set(rows[u]) == {0, p} for u in pencil):
            if z:
                require(z in pencil_range(p))
    # Exact equality in the two integer energy bounds on explicit profiles.
    row = [2] * p
    row[0], row[1] = 1, 3
    profile_check(row, p, 2, chi)
    require(sum((x - 2) ** 2 for x in row) == 2 * valuation(row, p))
    row = [2 + chi[t] - chi[(t - 1) % p] for t in range(p)]
    profile_check(row, p, 2, chi)
    require(sum((x - 2) ** 2 for x in row) == 2 * p)
    require(valuation(row, p) == (p + 1) // 2)
    # All pointed projections of the two-conics near-extremizer admit the
    # predicted line times conic, while its p-point plane violates the spectral cap.
    for center in conic:
        pointed = [projective(sub(x, center), p) for x in conic if x != center]
        require(len(set(pointed)) == n - 1)
        require(rank_mod(polynomial_rows(pointed, p, 3, True), p) < 10)
        require(rank_mod(polynomial_rows(pointed, p, 4, True), p) <= 13)
    rng = Random(709 + p)
    nu = chi.index(-1)
    sample = rng.sample(list(product(range(p), repeat=2)), n)
    cap = [(x, y, (x * x - nu * y * y) % p) for x, y in sample]
    plane_stats(cap, p, pencils)
    # Random projections in homogeneous coordinates. Repeated projections may
    # occur at small primes; the rank test itself is valid in either case.
    center = conic[0]
    z = (1, 1, 2)
    for t in range(p):
        projected = [
            z
            if x == center
            else tuple((a - b - t * h) % p for a, b, h in zip(x, center, z))
            for x in conic
        ]
        require(rank_mod(polynomial_rows(projected, p, 4, True), p) < 15)
        require(rank_mod(polynomial_rows(projected, p, 5, True), p) < 21)
    # Relaxed integer energy bound for every multiplier. Equality in this
    # one-variable optimization is attained by the vector of endpoints and remainder.
    for k in range(2, p):
        T, M = k * p * (p * p - k), k * p * (p - k)
        H = max_square(T, M)
        require(H <= T * M and T * T <= len(pencils) * H)
    print(
        "p={} |D(two conics)|={}, raw second-moment/envelope={}, pencil z<={}, LP={}".format(
            p,
            len(c),
            Fraction(
                sum(x * x for x in e.values()), max_square(n * (p * p - 2), n * (p - 2))
            ),
            max(pencil_range(p)),
            2 * p - 1,
        )
    )


def quadric_checks(p):
    """Representatives with and without rational lines, also tangent at infinity."""
    nu = characters(p).index(-1)
    aff = list(product(range(p), repeat=3))
    horiz = dirs(p)
    # q(x) = x^T M x + l.x + c in diagonal coordinates.
    models = [
        ((1, -nu, 0), (0, 0, -1), 0),
        ((1, -1, 0), (0, 0, -1), 0),
        ((1, 1, 1), (0, 0, 0), -1),
        ((1, 1, 1), (0, 0, 0), -nu),
        ((1, 1, 1), (0, 0, 0), 0),
        ((1, -nu, 0), (0, 0, 0), -1),
        ((1, -1, 0), (0, 0, 0), 0),
        ((1, -nu, 0), (0, 0, 0), 0),
    ]
    for diag, linear, const in models:
        q2 = lambda v: sum(a * x * x for a, x in zip(diag, v)) % p
        X = {x for x in aff if (q2(x) + dot(linear, x) + const) % p == 0}
        Xinf = [v for v in horiz if q2(v) == 0]
        require(Xinf)
        sample = sorted(X)[:2]
        if not sample:
            continue
        x = sample[0]
        pol = tuple(2 * a * b + l for a, b, l in zip(diag, x, linear))
        tangent = [v for v in horiz if dot(pol, v) % p == 0]
        generators = [v for v in tangent if v in Xinf]
        if generators:
            v = generators[0]
            require(
                all(
                    tuple((x[i] + t * v[i]) % p for i in range(3)) in X
                    for t in range(p)
                )
            )
            # Every plane through the generator cuts the remaining quadric in
            # at most one line, unless the whole plane is a component.
            for normal in [n for n in horiz if dot(n, v) % p == 0]:
                plane = [y for y in X if dot(normal, sub(y, x)) % p == 0]
                if len(plane) == p * p:
                    continue
                off = [y for y in plane if y != x and projective(sub(y, x), p) != v]
                if len(off) >= 2:
                    delta = projective(sub(off[1], off[0]), p)
                    require(
                        all(
                            y == off[0] or projective(sub(y, off[0]), p) == delta
                            for y in off
                        )
                    )
        elif any(a % p for a in pol):
            # No line through this rational point. For these smooth models
            # this is the elliptic case. The counts also check the projection proof.
            require(len(X) + len(Xinf) == p * p + 1)
            require(1 <= len(Xinf) <= p + 1)
            require(len(tangent) == p + 1)
            for v in tangent:
                qv = q2(v)
                require(qv)
                a = tuple(2 * t * s for t, s in zip(diag, v))
                lv = dot(linear, v)
                fixed = {y for y in X if (dot(a, y) + lv) % p == 0}
                require(x in fixed and len(fixed) <= p + 1)
                num_images = (len(X) + len(fixed)) // 2
                require(2 * num_images == len(X) + len(fixed))
                require(2 * (num_images - 1) < p * (p + 1))
                if p <= 7:

                    def reflect(y):
                        step = (dot(a, y) + lv) * pow(qv, -1, p)
                        return tuple((t - step * s) % p for t, s in zip(y, v))

                    require({reflect(y) for y in X} == X)
                    require(all(reflect(reflect(y)) == y for y in X))
                    require(len({min(y, reflect(y)) for y in X}) == num_images)
        else:
            # A singular rational point with no rational line through it
            # cannot coexist with a second rational point.
            require(len(X) + len(Xinf) == 1)
    for k in range((p + 1) // 2, p):
        require((p + 2) * (p - k) < k * p)


def planar_exhaustive(p):
    """Meet in the middle for *all* planar subsets at p=3,5 by weight and degree."""
    grid = list(product(range(p), repeat=2))
    n = len(grid)
    result = {}
    for D in range(1, p):
        row = polynomial_rows(grid, p, D - 1)
        width = len(row[0])

        def half(rows):
            partial = [((0,) * width, 0)]
            for x in rows:
                partial += [
                    (tuple((a + b) % p for a, b in zip(s, x)), w + 1)
                    for s, w in partial
                ]
            bykey = {}
            for s, w in partial:
                bykey.setdefault(s, Counter())[w] += 1
            return bykey

        left, right = half(row[: n // 2]), half(row[n // 2 :])
        counts = Counter()
        for s, ws in left.items():
            opposite = tuple(-x % p for x in s)
            for w, a in ws.items():
                for v, b in right.get(opposite, {}).items():
                    counts[w + v] += a * b
        require(counts[0] == counts[n] == 1)
        require(all(w % p == 0 for w in counts))
        require(all(counts[w] == counts[n - w] for w in counts))
        if D == 1:
            require(all(counts[w] == comb(n, w) for w in range(0, n + 1, p)))
        for k in range(1, p):
            striped = (p + 1) * comb(p, k)
            require(counts[k * p] >= striped)
            if counts[k * p] > striped:
                result[k] = D
    print(
        "Entire plane p={}, max non-striped D (truncated at p-1) {}".format(p, result)
    )
    return result


def planar_tests(p):
    plane = set(product(range(p), repeat=2))
    half = (p - 1) // 2
    stripes = {(x, y) for x, y in plane if (y - 2 * x) % p < 2}
    carry = {(x, y) for x, y in plane if x + y >= p}
    parabola = {(x, x * x % p) for x in range(p)}
    c = characters(p).index(-1)
    b = next(
        t for t in range(1, p) if characters(p)[(-t * pow(c - 1, -1, p)) % p] == -1
    )
    pair = parabola | {(x, (c * x * x + b) % p) for x in range(p)}
    require(len(pair) == 2 * p)
    examples = [stripes, carry, parabola, pair, plane - pair]
    for S in examples:
        d = first_degree(sorted(S), p)
        n = len(S)
        rows = profiles(S, p)
        striped = any(set(row) <= {0, p} for row in rows.values())
        require(d == first_degree(sorted(plane - S), p))
        if (9 * n <= p * p and 8 * d > 7 * p) or (
            2 * d > p and (2 * d - p) ** 2 > 32 * n
        ):
            require(striped)
        if not striped and n % p == 0:
            k = n // p
            z = sum(min(row) == max(row) for row in rows.values())
            E = [sum((t - k) ** 2 for t in row) for row in rows.values()]
            require(d <= p - 2 and z <= d and sum(E) == p * k * (p - k))
            if d > half:
                require(2 * (d - half) * (p + 1 - d) <= k * (p - k))
            if min(k, p - k) == 2:
                require(d <= half + 1)
        if S == carry:
            require(d == p - 2 and not striped)
            require(sum(len(set(row)) > 1 for row in rows.values()) == 3)
        if S == parabola:
            require(d == half and not striped)
        if S == pair:
            require(d == half + 1 and not striped)
        if S == stripes:
            require(d == p - 1 and striped)
    # Genuinely nonempty inverse hypotheses, even at primes where only lines fit.
    if p >= 11:
        require(9 * p <= p * p and 8 * (p - 1) > 7 * p)


def hermitian():
    # K = F_r[w]/(w^2-nu), q=r^2. Enumerate the trace fibers directly.
    for r in (3, 37):
        q = r * r
        nu = characters(r).index(-1)
        K = list(product(range(r), repeat=2))
        mul = lambda x, y: (
            (x[0] * y[0] + nu * x[1] * y[1]) % r,
            (x[0] * y[1] + x[1] * y[0]) % r,
        )

        def power(x, n):
            acc = (1, 0)
            while n:
                if n % 2:
                    acc = mul(acc, x)
                x = mul(x, x)
                n //= 2
            return acc

        norm = {x: power(x, r + 1)[0] for x in K}
        require(
            all(
                power(x, r) == (x[0], -x[1] % r)
                and power(x, r + 1) == ((x[0] ** 2 - nu * x[1] ** 2) % r, 0)
                for x in K
            )
        )
        U = [(x, (norm[x] * pow(2, -1, r) % r, t)) for x in K for t in range(r)]
        require(len(set(U)) == q * r)
        # Test the indicator as a function of its trace-minus-norm argument.
        require(all(1 - (pow(z, r - 1, r)) == int(z == 0) for z in range(r)))
        if r == 3:
            for i in range(q - 1):
                for j in range(q - 1 - i):
                    vals = [mul(power(x, i), power(y, j)) for x, y in U]
                    require(all(sum(z) % r == 0 for z in zip(*vals)))
            for a, b in product(K, repeat=2):
                count = sum(
                    ((2 * ((mul(a, x)[0] + b[0]) % r) - norm[x]) % r == 0) for x in K
                )
                require(count <= r + 1)
        else:
            require((r + 1) * (r - 1) == q - 1 and r + 1 < q)
            require(9 * len(U) <= q * q and 8 * (q - 1) > 7 * q)
            require((2 * (q - 1) - q) ** 2 > 32 * len(U))
    print(
        "Hermitian controls q=9,1369 passed, both inverse hypotheses active at q=1369."
    )


def numerical_implications():
    from math import isqrt

    for p in range(257, 8001, 2):
        if any(p % t == 0 for t in range(3, isqrt(p) + 1, 2)):
            continue
        m = (p - 1) // 2
        # Check the successive inequalities exactly at the least possible d.
        d = 2 * p // 5 + 6
        Rmax = isqrt(4 * p)
        require(d + Fraction(5, 2) > 3 * Rmax and d >= 2 * Rmax - 2)
        require(all(R * (2 * d - 3 * R + 5) > 4 * p for R in range(5, Rmax + 1)))
        require(3 * (m + 4) < 2 * p - 1 and p + 2 + m + 4 < 2 * p - 1)
        require(3 * (p + 2) + 6 < 2 * (2 * p - 1))
        require(5 * (m - 7) > 2 * p - 2)
        require(d > 15)
    for p in (257, 577):
        chi = characters(p)
        nu = chi.index(-1)
        a = (1 - pow(nu, -1, p)) * pow(4, -1, p) % p
        b = (nu - 1) * pow(4, -1, p) % p
        m = (p - 1) // 2
        for c, e in [(1, nu), (a, b)]:
            require((pow(c, m, p) + pow(e, m, p)) % p == 0)
            require(sum(pow((e * x * x) % p, m, p) for x in range(p)) % p != 0)
        require(
            m + 1 > Fraction(2 * p, 5) + 5 and m + 1 > Fraction(p, 3) + Fraction(13, 2)
        )
        # A high-strength cap which fails precisely the needed p-point-plane
        # exclusion is a nonvacuous projection test at the large primes.
        X = conics(p, nu)
        T = [projective(sub(x, X[0]), p) for x in X[1:]]
        require(len(set(T)) == 2 * p - 1)
        require(rank_mod(polynomial_rows(T, p, 3, True), p) < 10)
        require(rank_mod(polynomial_rows(T, p, 5, True), p) <= 19)
    for p in range(577, 10001, 2):
        if any(p % t == 0 for t in range(3, isqrt(p) + 1, 2)):
            continue
        m = (p - 1) // 2
        d = (2 * p + 39) // 6 + 1
        Rmax = isqrt(4 * p)
        require(d > Fraction(p, 3) + Fraction(13, 2))
        require(d + Fraction(5, 2) > 3 * Rmax and d >= 2 * Rmax - 2)
        require(all(R * (2 * d - 3 * R + 5) > 4 * p for R in range(6, Rmax + 1)))
        require(11 * Fraction(p, 5) - 110 > 2 * p and 90 < 2 * p)
        n = 2 * p - 1
        require(Fraction(8 * p, 5) + 40 < n)
        require(Fraction(6 * p, 5) + 21 + m + 4 < n)
        require(p + 2 + m + 4 + Fraction(p, 5) < n)
        require(m + 4 + 3 * Fraction(p, 5) < n)
        require(Fraction(2 * p, 15) > 34 and d > 24)


def direct_cubics(p):
    for abc in [(0, 0, 0), (0, 1, 1), (1, 0, 1), (2, 3, 1)]:
        a, b, c = abc
        pts = [
            (x, y, z)
            for x, y, z in dirs(p)
            if (y * y * z - x**3 - a * x * x * z - b * x * z * z - c * z**3) % p == 0
        ]
        require(2 * len(pts) <= 3 * (p + 2) + 6)


def wronskian_quartic(p):
    # Work in the function field of the explicit curves y=x^r. The
    # determinant is then an ordinary polynomial in x, including at all jets.
    def plus(a, b, sign=1):
        out = a.copy()
        for e, c in b.items():
            out[e] = (out.get(e, 0) + sign * c) % p
            if not out[e]:
                del out[e]
        return out

    def times(a, b):
        out = {}
        for i, v in a.items():
            for j, w in b.items():
                out[i + j] = (out.get(i + j, 0) + v * w) % p
        return {e: c for e, c in out.items() if c}

    from itertools import permutations

    for r in (3, 4):
        powers_at = (0, 1, r, 2, r + 1, 2 * r)
        rows = [[{e * p: 1} for e in powers_at]]
        for j in range(5):
            row = []
            for e in powers_at:
                coeff = 1
                for t in range(j):
                    coeff = coeff * (e - t) % p
                row.append({e - j: coeff} if coeff else {})
            rows.append(row)
        det = {}
        for perm in permutations(range(6)):
            term = {0: 1}
            for i, j in enumerate(perm):
                term = times(term, rows[i][j])
            det = plus(det, term, (-1) ** sum(a > b for a, b in combinations(perm, 2)))
        require(det)
        for x in range(p):
            require(
                all(
                    sum(
                        c * comb(e, j) * pow(x, e - j, p)
                        for e, c in det.items()
                        if e >= j
                    )
                    % p
                    == 0
                    for j in range(5)
                )
            )
        require(5 * p <= max(det))
    for r in (3, 4):
        for a, b in ((1, 1), (1, 2), (2, 1)):
            count = sum((x**r + a * y**r + b * z**r) % p == 0 for x, y, z in dirs(p))
            require(5 * count <= 2 * r * p + 5 * (3 * r * r - 2 * r))


def conic_parity_and_cones(p, pencils):
    P = dirs(p)
    C1 = {v for v in P if (v[0] * v[2] - v[1] ** 2) % p == 0}
    C2 = {v for v in P if (v[0] * v[2] - v[1] ** 2 - v[0] ** 2) % p == 0}
    require(len(C1) == len(C2) == p + 1)
    U = set(sorted(C1 | C2)[: 2 * p - 1])
    E = U ^ (C1 ^ C2)
    require(len(E) <= 3)
    for u, line in pencils.items():
        line = set(line)
        if len(line & U) == 1:
            require(len(line & C1) == 1 or len(line & C2) == 1 or line & E)
        for conic, shift in ((C1, 0), (C2, 1)):
            dual = (u[1] ** 2 - 4 * (u[0] + shift * u[2]) * u[2]) % p == 0
            require(dual == (len(line & conic) == 1))
    # Pulling the same conic of directions back from a second pole gives
    # the same affine conic section only for poles on one affine line.
    # Use z=0, Q(d)=d_x*d_z-d_y^2.
    sections = {}
    for h in range(1, p):
        for s in range(p):
            for t in range(p):
                # y^2 - 2t y + h x + t^2-h s = 0
                key = (h, -2 * t % p, (t * t - h * s) % p)
                sections.setdefault(key, []).append((s, t, h))
    require(max(map(len, sections.values())) == 1)
    nu = characters(p).index(-1)
    alternate = {}
    for z in range(1, p):
        for x, y in product(range(p), repeat=2):
            key = (-2 * x % p, 2 * nu * y % p, (x * x - nu * y * y - z * z) % p)
            alternate.setdefault(key, []).append((x, y, z))
    require(
        all(
            len(v) == 2 and v[0][:2] == v[1][:2] and (v[0][2] + v[1][2]) % p == 0
            for v in alternate.values()
        )
    )
    if p <= 7:
        # A nondegenerate ternary quadratic has no two-dimensional
        # totally isotropic subspace. Adjacent vertices on its null cone
        # can form a triangle only when their affine displacements are collinear.
        for u, v in combinations(C1, 2):
            for t in range(1, p):
                w = tuple(x - t * y for x, y in zip(u, v))
                require((w[0] * w[2] - w[1] ** 2) % p != 0)
    for ys in (C1, C1 | C2):
        require(rank_mod(polynomial_rows(sorted(ys), p, 4, True), p) < 15)


def ramsey_six():
    edges = list(combinations(range(6), 2))
    patterns = []
    for triangle in combinations(range(6), 3):
        patterns.append(sum(1 << edges.index(e) for e in combinations(triangle, 2)))
    require(
        all(
            any((x & mask) in (0, mask) for mask in patterns)
            for x in range(1 << len(edges))
        )
    )


def exact_profile_envelope(p):
    """Exhaust every profile residue polynomial of degree at most four,
    modulo translation of the input. Both lifts of each zero are permitted.
    """
    chi = characters(p)
    minima = {}
    for degree in range(1, min(4, p - 2) + 1):
        for a in range(1, p):
            for middle in product(range(p), repeat=max(0, degree - 2)):
                base = [
                    (a * t**degree + sum(c * t**i for i, c in enumerate(middle, 1))) % p
                    for t in range(p)
                ]
                for c0 in range(p) if degree > 1 else [0]:
                    row = [(v + c0) % p for v in base]
                    total, squares = sum(row), sum(x * x for x in row)
                    require(total % p == 0)
                    for b in range(1 + row.count(0)):
                        k = total // p + b
                        energy = squares + b * p * p - p * k * k
                        key = (k, p - 1 - degree)
                        if key not in minima or energy < minima[key]:
                            minima[key] = energy
        for k in range(1, p):
            j = p - 1 - degree
            if (k, j) in minima:
                require(minima[k, j] == minima[p - k, j])
                e = minima[k, j]
                require(
                    e >= 2 * j
                    and (p * e) ** (p - 1) >= (p - 1) ** (p - 1) * p ** (2 * j)
                )
                if 2 * j > p - 1:
                    require(e >= 2 * p * (j - (p - 1) // 2) and e % (2 * p) == 0)
    half = (p - 1) // 2
    require({k for k in range(1, p) if (k, p - 2) in minima} == {half, half + 1})
    if p == 5:
        # Independent enumeration of every admissible integer profile of mean 2.
        exact = {}
        for row in product(range(p + 1), repeat=p):
            if sum(row) != 2 * p or min(row) == max(row):
                continue
            j = valuation(row, p)
            e = sum((v - 2) ** 2 for v in row)
            exact[j] = min(exact.get(j, e), e)
            profile_check(row, p, 2, chi)
        require(all(minima[2, j] == e for j, e in exact.items() if j < p - 1))
    print(
        "p={} exact profile minima for k=2, residue degree <=4: {}".format(
            p, sorted((j, e) for (k, j), e in minima.items() if k == 2)
        )
    )


def supports_up_to_affine_equivalence(p, size):
    """Represent supports modulo translation and dilation of the input."""
    if size == p:
        yield tuple(range(p))
        return
    seen = set()
    for support in combinations(range(p), size):
        # Size is invertible, so the zero-sum translate exists and is unique.
        if sum(support) % p or support in seen:
            continue
        seen.update(tuple(sorted(c * x % p for x in support)) for c in range(1, p))
        yield support


def exact_support_equality(p):
    witnesses = {}
    for size in range(2, p + 1):
        j = size - 1
        missing = set(range(1, p))
        for support in supports_up_to_affine_equivalence(p, size):
            weights = []
            for x in support:
                denominator = 1
                for y in support:
                    if y != x:
                        denominator = denominator * (x - y) % p
                weights.append(pow(denominator, -1, p))
            for multiplier in range(1, p):
                residues = [multiplier * w % p for w in weights]
                for k in sorted(missing):
                    values = [(k + r) % p for r in residues]
                    lifts, remainder = divmod(k * size - sum(values), p)
                    require(remainder == 0)
                    if not 0 <= lifts <= values.count(0):
                        continue
                    row = [k] * p
                    for x, value in zip(support, values):
                        if value == 0 and lifts:
                            value = p
                            lifts -= 1
                        row[x] = value
                    witnesses[k, j] = row
                    missing.remove(k)
            if not missing:
                break
    return witnesses


def equal_moment_subsets(p, size):
    powers = [[pow(x, i, p) for x in range(p)] for i in range(size)]
    groups = {}
    for support in combinations(range(p), size):
        if size > 1 and sum(support) % p:
            continue
        signature = tuple(sum(power[x] for x in support) % p for power in powers[2:])
        groups.setdefault(signature, []).append(support)
    for group in groups.values():
        yield from combinations(group, 2)


def exact_energy_equalities(p):
    half = (p - 1) // 2
    chi = characters(p)
    direct, deconvolved, norm = {}, {}, {}
    for t in range(1, half + 1):
        for positive, negative in equal_moment_subsets(p, t):
            require(set(positive).isdisjoint(negative))
            signed = [int(x in positive) - int(x in negative) for x in range(p)]
            for k in range(1, p):
                if (k, t) not in direct:
                    direct[k, t] = [k + a for a in signed]
            centered = [
                chi[-1]
                * (
                    sum(chi[(x - y) % p] for y in positive)
                    - sum(chi[(x - y) % p] for y in negative)
                )
                for x in range(p)
            ]
            for sign in (1, -1):
                values = [sign * a for a in centered]
                for k in range(max(1, -min(values)), min(p - 1, p - max(values)) + 1):
                    if (k, half + t) not in deconvolved:
                        deconvolved[k, half + t] = [k + a for a in values]
    for k in range(1, p):
        norm[k, half] = [k + a for a in chi]
        if k in (1, p - 1):
            norm[k, p - 1] = [p if x < k else 0 for x in range(p)]
    return direct, deconvolved, norm


def classify_profile_equality(p):
    """Exact attainability across all admissible integer rows, separately by k and j."""
    half = (p - 1) // 2
    chi = characters(p)
    direct, deconvolved, norm = exact_energy_equalities(p)
    support = exact_support_equality(p)
    families = (support, direct, deconvolved, norm)

    def attained(row, k, j):
        energy = sum((a - k) ** 2 for a in row)
        return (
            sum(a != k for a in row) == j + 1,
            energy == 2 * j,
            j > half and energy == 2 * p * (j - half),
            (p * energy) ** (p - 1) == (p - 1) ** (p - 1) * p ** (2 * j),
        )

    for i, family in enumerate(families):
        require(set(family) == {(p - k, j) for k, j in family})
        for (k, j), row in family.items():
            require(sum(row) == k * p and min(row) >= 0 and max(row) <= p)
            require(valuation(row, p) == j and attained(row, k, j)[i])
            profile_check(row, p, k, chi)
    if p == 5:
        exhaustive = [set() for _ in families]
        for row in product(range(p + 1), repeat=p):
            k, remainder = divmod(sum(row), p)
            if remainder or min(row) == max(row):
                continue
            j = valuation(row, p)
            for values, equality in zip(exhaustive, attained(row, k, j)):
                if equality:
                    values.add((k, j))
        require(exhaustive == [set(family) for family in families])
    indices = [sorted(j for k, j in family if k == 2) for family in families]
    print(
        "p={} all mean-two equality indices (support, integer, deconvolved, norm): {}".format(
            p, indices
        )
    )
    return tuple(set(family) for family in families)


def ray_cover_check(p):
    # A genuine boundary spectral pair exercises the off-set Fourier frame
    # identity independently of the line/plane incidence calculation.
    s = [(x, x * x % p, x**3 % p) for x in range(p)]
    a = [(u, 0, 0) for u in range(p)]
    for X, Y in [(s, a), (a, s)]:
        rows = profiles(Y, p)
        e = {u: sum((v - 1) ** 2 for v in row) for u, row in rows.items()}
        for z in product(range(p), repeat=3):
            value = sum(e[projective(sub(x, z), p)] for x in X if x != z)
            require(value == (0 if z in X else p * (p - 1)))


def arithmetic_control():
    # Multiplication in F_l[T]/Phi_p. Check the Frobenius/conjugation
    # argument on all elements of the small rings with self-conjugate primes.
    for p, l in [(3, 2), (5, 2), (5, 3), (7, 3)]:
        s = next(i for i in range(1, p) if pow(l, i, p) == p - 1)

        def ring_mul(x, y):
            row = [0] * p
            for i, a in enumerate(x):
                for j, b in enumerate(y):
                    row[(i + j) % p] += a * b
            return tuple((a - row[-1]) % l for a in row[:-1])

        for x in product(range(l), repeat=p - 1):
            y = [0] * p
            for i, a in enumerate(x):
                y[i * pow(l, s, p) % p] = a
            conjugate = tuple((a - y[-1]) % l for a in y[:-1])
            require(any(ring_mul(x, conjugate)) == any(x))
    require(pow(3, 9, 37) == 36 and pow(3, 18, 37) == 1)
    for p in (5, 7, 11, 13, 17, 19, 37, 257, 577):
        m = (p - 1) // 2
        require(all(t * (m + 2 - t) >= p - 1 for t in range(2, m + 1)))


def small_algebra_checks():
    finite_smith()
    arithmetic_control()
    ramsey_six()
    for p in (5, 7, 11):
        square_layer_tests(p)
    require(planar_exhaustive(3) == {1: 1, 2: 1})
    require(planar_exhaustive(5) == {1: 2, 2: 3, 3: 3, 4: 2})


def prime_geometry_checks(p):
    normals = dirs(p)
    pencils = {v: [u for u in normals if dot(u, v) % p == 0] for v in normals}
    for v, line in pencils.items():
        counts = Counter(w for u in line for w in pencils[u])
        require(
            counts.pop(v) == p + 1
            and len(counts) == len(normals) - 1
            and set(counts.values()) == {1}
        )
    two_conic_lp(p, pencils)
    local_controls(p, pencils)
    planar_tests(p)
    quadric_checks(p)
    if p <= 11:
        ray_cover_check(p)
    direct_cubics(p)
    conic_parity_and_cones(p, pencils)
    if p >= 11:
        wronskian_quartic(p)


PRIMES = (11, 13, 17, 19, 23, 29, 31)


def is_prime(n):
    return n >= 2 and all(n % i for i in range(2, isqrt(n) + 1))


class Geometry:
    def __init__(self, p):
        self.p = p
        self.normals = directions3(p)
        self.index = {v: i for i, v in enumerate(self.normals)}
        inv = [0] + [pow(x, -1, p) for x in range(1, p)]
        self.lookup = [-1] * (p**3)
        for x, y, z in product(range(p), repeat=3):
            if x or y or z:
                t = inv[x or y or z]
                v = (t * x % p, t * y % p, t * z % p)
                self.lookup[(x * p + y) * p + z] = self.index[v]

    def idir(self, a, b):
        p = self.p
        return self.lookup[
            (((a[0] - b[0]) % p) * p + (a[1] - b[1]) % p) * p + (a[2] - b[2]) % p
        ]

    def analyze(self, pts):
        p = self.p
        require(len(pts) == len(set(pts)))
        n = len(pts)
        chords = Counter(self.idir(a, b) for a, b in combinations(pts, 2))
        cap = all(len({self.idir(a, b) for b in pts if a != b}) == n - 1 for a in pts)
        rows = []
        for i, (s, t, u) in enumerate(self.normals):
            row = [0] * p
            for x, y, z in pts:
                row[(s * x + t * y + u * z) % p] += 1
            rows.append(row)
        return cap, chords, rows

    def check_pencils(self, chords, rows):
        p = self.p
        require(sum(chords.values()) == p * (2 * p - 1))
        uniform = set()
        for i, (u, row) in enumerate(zip(self.normals, rows)):
            pencil_count = sum(
                c for j, c in chords.items() if dot(u, self.normals[j]) % p == 0
            )
            energy = sum((n - 2) ** 2 for n in row)
            require(2 * pencil_count == sum(n * (n - 1) for n in row) == 2 * p + energy)
            if energy == 0:
                uniform.add(i)
        require(
            sum(sum((n - 2) ** 2 for n in row) for row in rows) == 2 * p * (p * p - 2)
        )
        return uniform


def nonsquare(p):
    return next(x for x in range(2, p) if pow(x, (p - 1) // 2, p) == p - 1)


def primitive(p):
    return next(
        g for g in range(2, p) if len({pow(g, i, p) for i in range(p - 1)}) == p - 1
    )


def paraboloid(p):
    nu = nonsquare(p)
    return [(x, y, (x * x - nu * y * y) % p) for x, y in product(range(p), repeat=2)]


def surfaces(p):
    q = paraboloid(p)
    take = 2 * p
    width = isqrt(take)
    s = sorted(q, key=lambda a: (max(a[0], a[1]), a[0] + a[1], a[0]))
    yield "grid", s[:take]
    g = primitive(p)
    # Ordered multiplicative subgroup cosets in each axis; truncate to exactly 2p.
    divisors = [i for i in range(2, p) if (p - 1) % i == 0]
    step = min(divisors, key=lambda i: abs((p - 1) // i - width))
    order = [
        pow(g, a + b * step, p) for a in range(step) for b in range((p - 1) // step)
    ] + [0]
    rank = {x: i for i, x in enumerate(order)}
    s = sorted(
        q,
        key=lambda a: (
            max(rank[a[0]], rank[a[1]]),
            rank[a[0]] + rank[a[1]],
            rank[a[0]],
        ),
    )
    yield "subgroup-grid", s[:take]
    # Nonzero levels of this norm are plane conics, with p+1 points each.
    layers = [[a for a in q if a[2] == z] for z in range(1, 5)]
    require(all(len(layer) == p + 1 for layer in layers))
    for nlayer in (3, 4):
        yield (
            f"{nlayer}-conics",
            [a for batch in zip(*layers[:nlayer]) for a in batch][:take],
        )
    # The vertical cylinder over (t,t^2) meets a nonvertical line in <=2 points.
    for c in (1, nonsquare(p)):
        yield (
            f"twisted-{c}",
            (
                [(t, t * t % p, t**3 % p) for t in range(p)]
                + [(t, t * t % p, (t**3 + c) % p) for t in range(p)]
            ),
        )


def improve(geo, steps):
    p = geo.p
    rng = Random(902027 + p)
    pool = paraboloid(p)
    seed = next(s for name, s in surfaces(p) if name == "grid")
    pts = seed[:]
    occupied = set(pts)
    tally = Counter(geo.idir(a, b) for a, b in combinations(pts, 2))
    best = pts[:]
    best_count = count = len(tally)
    for i in range(steps):
        j = rng.randrange(len(pts))
        old = pts[j]
        new = rng.choice(pool)
        if new in occupied:
            continue
        change = Counter()
        for b in pts:
            if old != b:
                change[geo.idir(old, b)] -= 1
                change[geo.idir(new, b)] += 1
        delta = sum((tally[d] + v > 0) - (tally[d] > 0) for d, v in change.items())
        if delta <= 0 or (delta <= 2 and rng.randrange(9) == 0):
            tally.update(change)
            occupied.remove(old)
            occupied.add(new)
            pts[j] = new
            count += delta
            if count < best_count:
                best, best_count = pts[:], count
    require(len({geo.idir(a, b) for a, b in combinations(best, 2)}) == best_count)
    return best


def free_search(geo, steps):
    """Swaps in the entire affine space, retaining a cap and penalizing planes above floor(p/2)."""
    p = geo.p
    rng = Random(376621 + p)
    pts = next(pts for name, pts in surfaces(p) if name == "twisted-1")
    occupied = set(pts)
    _, tally, rows = geo.analyze(pts)
    m = p // 2
    cost = sum(max(n - m, 0) for row in rows for n in row)
    nd = len(tally)
    best = (cost, nd)
    best_pts = pts[:]
    for trial in range(steps):
        j = rng.randrange(len(pts))
        old = pts[j]
        new = tuple(rng.randrange(p) for _ in range(3))
        if new in occupied:
            continue
        keep = pts[:j] + pts[j + 1 :]
        added = {geo.idir(new, v) for v in keep}
        if len(added) != len(keep):
            continue
        deleted = {geo.idir(old, v) for v in keep}
        pos, neg = added - deleted, deleted - added
        delta = sum(tally[v] == 0 for v in pos) - sum(tally[v] == 1 for v in neg)
        # When the plane constraint is already met only occasional uphill moves are useful.
        if not cost and delta > 0 and (delta > 2 or rng.randrange(11) != 0):
            continue
        transitions = []
        extra = 0
        for row, (a, b, c) in zip(rows, geo.normals):
            left = (a * old[0] + b * old[1] + c * old[2]) % p
            right = (a * new[0] + b * new[1] + c * new[2]) % p
            if left != right:
                extra += (row[right] >= m) - (row[left] > m)
                transitions.append((row, left, right))
        if extra > 0 or (cost and extra == 0 and delta > 0 and rng.randrange(4)):
            continue
        for row, left, right in transitions:
            row[left] -= 1
            row[right] += 1
        for v in pos:
            tally[v] += 1
        for v in neg:
            tally[v] -= 1
        occupied.remove(old)
        occupied.add(new)
        pts[j] = new
        cost += extra
        nd += delta
        if (cost, nd) < best:
            best, best_pts = (cost, nd), pts[:]
    return best_pts


def experiment(p, steps):
    geo = Geometry(p)
    data = list(surfaces(p)) + [
        ("local", improve(geo, steps)),
        ("free", free_search(geo, steps)),
    ]
    result = []
    for name, pts in data:
        cap, c, rows = geo.analyze(pts)
        require(cap and len(pts) == 2 * p)
        m = max(map(max, rows))
        result.append((name, len(c), m))
        if name == "local":
            geo.check_pencils(c, rows)
        b = 1
        while (b + 1) ** 3 < 2 * p:
            b += 1
        evals = polynomial_rows([geo.normals[j] for j in c], p, b, homogeneous=True)
        require(rank_mod(evals, p) == comb(b + 2, 2))
    print("caps", p, result, flush=True)


def lifted_cap(p, q, target=None):
    """Greedy over an auxiliary prime paraboloid, independently retesting collinearity mod p."""
    target = 2 * p if target is None else target
    pool = paraboloid(q)
    Random(782331 + 3 * p + q).shuffle(pool)
    inv = [0] + [pow(x, -1, p) for x in range(1, p)]

    def direction(x, y, z):
        if x:
            h = inv[x % p]
            return ((y * h) % p) * p + (z * h) % p
        if y:
            return p * p + (z * inv[y % p]) % p
        return p * p + p

    pts, used_dirs = [], set()
    for x, y, z in pool:
        seen = set()
        for a, b, c in pts:
            d = direction(x - a, y - b, z - c)
            if d in seen:
                break
            seen.add(d)
        else:
            pts.append((x, y, z))
            used_dirs.update(seen)
            if len(pts) == target:
                break
    return pts, len(used_dirs)


def copy_moments(p):
    """Count the affine lifted hyperplanes independently for two explicit projective closures."""
    normals = directions3(p)
    for case in ("two conics", "twisted cubic"):
        if case == "two conics":
            aff = {(t, t * t % p, 0) for t in range(p)} | {
                (0, t, (1 + t * t) % p) for t in range(p)
            }
            infinity = [(0, 1, 0), (0, 0, 1)]
        else:
            aff = {(t, t * t % p, t**3 % p) for t in range(p)}
            infinity = [(0, 0, 1)]

        p1 = p2 = misses = 0
        for u in normals:
            at_infty = any(sum(a * b for a, b in zip(u, v)) % p == 0 for v in infinity)
            vals = {sum(a * b for a, b in zip(u, x)) % p for x in aff}
            holes = 0 if at_infty else p - len(vals)
            p1 += holes
            p2 += holes * holes
            misses += int(holes == 0)
        # A separate traversal uses the projective dual chart in four-space.
        # Its last affine coordinate has coefficient b. The two layer offsets
        # seen by the underlying three-dimensional curve are t and t-b.
        count = 0
        for i in range(3):
            for tail in product(range(p), repeat=3 - i):
                coeff = (0,) * i + (1,) + tail
                u, b = coeff[:3], coeff[3]
                if any(sum(a * c for a, c in zip(u, v)) % p == 0 for v in infinity):
                    continue
                vals = {sum(a * c for a, c in zip(u, x)) % p for x in aff}
                vals |= {(a + b) % p for a in vals}
                count += p - len(vals)
        require(count == p2 and 0 < p1 <= len(normals) * p)
        require(p2 * len(normals) >= p1 * p1)
        print("lifted holes", p, case, p1, p2, misses)


def conic_discriminants(p):
    """Test binary quadratic parametrizations, including two poles at infinity."""
    # Entry order is X,Y,Z,W; each form has coefficients of s^2, s*t, t^2.
    zero, s2, st, t2 = (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)
    conics = [(st, s2, zero, t2), (zero, st, s2, t2), (s2, t2, st, st)]
    dirs = directions3(p)

    def disc(f):
        return (f[1] ** 2 - 4 * f[0] * f[2]) % p

    def subtract(f, g, n):
        return tuple((a - n * b) % p for a, b in zip(f, g))

    sq = {i * i % p for i in range(1, p)}
    checked = 0
    for u in dirs:
        polys, values = [], []
        for forms in conics:
            part = tuple(
                sum(u[i] * forms[i][j] for i in range(3)) % p for j in range(3)
            )
            den = forms[3]
            ds = [disc(subtract(part, den, t)) for t in range(p)]
            # Recover the degree <=2 polynomial independently from three values.
            a = (ds[2] - 2 * ds[1] + ds[0]) * pow(2, -1, p) % p
            b = (ds[1] - ds[0] - a) % p
            polys.append((ds[0], b, a))
            require(all((a * t * t + b * t + ds[0]) % p == ds[t] for t in range(p)))
            image = set()
            for s, t in [(k, 1) for k in range(p)] + [(1, 0)]:
                mon = (s * s, s * t, t * t)
                d, numerator = (
                    sum(v * w for v, w in zip(f, mon)) % p for f in (den, part)
                )
                if d:
                    image.add(numerator * pow(d, -1, p) % p)
            require(all(ds[t] == 0 or ds[t] in sq for t in image))
            values.append(ds)

        def strip(a):
            a = list(a)
            while a and not a[-1]:
                a.pop()
            return a

        def coprime(a, b):
            a, b = strip(a), strip(b)
            while b:
                while len(a) >= len(b):
                    k = len(a) - len(b)
                    c = a[-1] * pow(b[-1], -1, p) % p
                    for i, w in enumerate(b):
                        a[k + i] = (a[k + i] - c * w) % p
                    a = strip(a)
                a, b = b, a
            return len(a) == 1

        if any(
            len(strip(f)) < 2 or not coprime(f, (f[1], 2 * f[2] % p)) for f in polys
        ):
            continue
        if not all(coprime(f, g) for f, g in combinations(polys, 2)):
            continue
        for mask in range(1, 1 << len(polys)):
            chosen = [i for i in range(len(polys)) if (mask >> i) & 1]
            total = 0
            for t in range(p):
                v = 1
                for i in chosen:
                    v = v * values[i][t] % p
                total += 0 if v == 0 else (1 if v in sq else -1)
            deg = sum(len(strip(polys[i])) - 1 for i in chosen)
            require(total * total <= (deg - 1) ** 2 * p)
        checked += 1
    require(checked)
    print("squarefree conic tests", p, checked)


def six_conic_count():
    # Six conics z=i, y=x^2+i. The normal (0,1,0) has six distinct
    # linear discriminants 4(t-i). Check a nonvacuous simultaneous bound.
    p = 2400001
    require(is_prime(p))
    squares = bytearray(p)
    for t in range((p + 1) // 2):
        squares[t * t % p] = 1
    # Each offset contributes exactly when the preceding six entries, cyclically,
    # are all zero. Advance one position so overlapping six-runs are counted.
    circular = squares[-5:] + squares
    window = bytes(6)
    holes = 0
    start = circular.find(window)
    while start >= 0:
        holes += 1
        start = circular.find(window, start + 1)
    shortfall = p - 64 * (holes + 12)
    require(holes > 0 and (shortfall <= 0 or shortfall**2 <= 704**2 * p))
    require(holes == 37296, "six-conic offset count")
    print("six conics at", p, "empty parallel sections", holes)


def cube_energy_and_translation_tests():
    for p, q in ((101, 5), (211, 7), (521, 11)):
        seed = paraboloid(q)
        exact = Counter()

        for a, b in combinations(seed, 2):
            delta = tuple(x - y for x, y in zip(a, b))
            g = gcd(gcd(abs(delta[0]), abs(delta[1])), abs(delta[2]))
            if next(x for x in delta if x) < 0:
                g = -g
            exact[tuple(x // g for x in delta)] += 1
        geom_dirs = set()
        for u, c in exact.items():
            inv = pow(next(x % p for x in u if x % p), -1, p)
            geom_dirs.add(tuple(x * inv % p for x in u))
            require(c <= q * ((q - 1) // max(map(abs, u))))
        require(len(geom_dirs) == len(exact))
        require(sum(c * c for c in exact.values()) <= 26 * q**5)
    # Enumerate every relative shift. Each parallel pair of base secants
    # is on the same line in exactly p of the p^3 relative positions.
    p = 11
    small = paraboloid(3)
    geo = Geometry(p)
    lines = []

    def line_key(a, v):
        x, y, z = a
        b, c, d = v
        return ((y * d - z * c) % p, (z * b - x * d) % p, (x * c - y * b) % p)

    for a, b in combinations(small, 2):
        j = geo.idir(a, b)
        lines.append((a, j))
    keys = {(j, line_key(a, geo.normals[j])) for a, j in lines}
    require(len(keys) == len(lines))
    total = 0
    for shift in product(range(p), repeat=3):
        for a, j in lines:
            pt = tuple(v + w for v, w in zip(a, shift))
            total += (j, line_key(pt, geo.normals[j])) in keys
    require(total == p * sum(v * v for v in Counter(j for a, j in lines).values()))


def constants():
    # Endpoint tests accompany the monotonicity proofs in the manuscript.
    require((577 + 38) // 4 == 153, "one-quarter bound at 577")
    for p in (479, 577, 1009, 2400000, 2400001, 10000019):
        require((p + 48) ** 2 > 576 * p and 2 * p > 7**3)
        d = (p + 38) // 4 + 1
        require(8 * (2 * d + 5 - 3 * 8) > 4 * p)
        for r in range(2, 8):
            twice_n = r * (2 * d - 14 + 5 - r)
            require(twice_n > p + 9 and twice_n - 2 > 2 * (r - 1) * d)
    p = 2400000
    require(168**3 < 2 * p and p > 168**2)
    require((p - 64 * 12) ** 2 > (64 * 11) ** 2 * p)
    d = (p + 75) // 6 + 1
    require(13 * (2 * d + 5 - 3 * 13) > 4 * p)
    require((2 * d + 5) ** 2 > 144 * p)
    for r in range(1, 13):
        twice_n = r * (2 * d - 24 + 5 - r)
        require(twice_n > 2 * r * 144)
        require(twice_n - 2 > 2 * (r - 1) * d)
        if r >= 3:
            require(twice_n > p + 9)
    # Positive coefficients after translating p to the endpoint certify
    # the squared inequalities throughout the two unbounded prime ranges.
    for a, b, c, start in (
        (1, -480, 2304, 479),  # (p+48)^2-576p
        (1, -1116, 8100, 2400000),  # (p+90)^2-1296p
        (1, -(1536 + 704**2), 768**2, 2400000),
    ):
        require(a > 0 and 2 * a * start + b > 0 and a * start**2 + b * start + c > 0)


def box_certificate():
    p, q = 1009, 53
    pts, count = lifted_cap(p, q)
    require(len(pts) == 2 * p and count == 305707 and 3 * count < p * p)
    # Independent verifier starts from each endpoint, normalizing by the LAST
    # nonzero coordinate instead of the first. Also records a nonspectrality witness.
    inv = [0] + [pow(t, -1, p) for t in range(1, p)]
    # Coordinates are in [0,q). Signed displacements can be tabulated once.
    # Packing is linear, so subtracting two keys and adding the bias indexes
    # (dz,dy,dx) without a carry into an adjacent coordinate.
    span = 2 * q - 1
    differences = range(1 - q, q)
    direction_ids = []
    for dz in differences:
        for dy in differences:
            if dz:
                h = inv[dz % p]
                direction_ids.extend(
                    (dx * h % p) * p + dy * h % p for dx in differences
                )
            elif dy:
                direction_ids.extend(p * p + dx * inv[dy % p] % p for dx in differences)
            else:
                direction_ids.extend(p * p + p if dx else -1 for dx in differences)
    packed = [(z * span + y) * span + x for x, y, z in pts]
    bias = (q - 1) * (span * span + span + 1)
    all_dirs = bytearray(p * p + p + 1)
    for origin in packed:
        offset = bias - origin
        seen = {direction_ids[offset + point] for point in packed if point != origin}
        require(len(seen) == 2 * p - 1, "repeated projective ray through a box point")
        for j in seen:
            all_dirs[j] = 1
    require(sum(all_dirs) == count)
    vector_sum = tuple(sum(c) % p for c in zip(*pts))
    require(vector_sum == (158, 652, 158))
    # A uniform normal must annihilate the vector sum. Enumerate this
    # entire projective line; a third point in any slice rules it out.
    a, b, c = vector_sum
    h = pow(c, -1, p)
    pencil = [(1, t, -(a + b * t) * h % p) for t in range(p)] + [(0, 1, -b * h % p)]
    require(len(set(pencil)) == p + 1)
    for u, v, w in pencil:
        require((a * u + b * v + c * w) % p == 0)
        bins = bytearray(p)
        for x, y, z in pts:
            t = (u * x + v * y + w * z) % p
            bins[t] += 1
            if bins[t] > 2:
                break
        require(max(bins) > 2, "unexpected uniform projection for the box certificate")
    require(all(0 <= c < q for x in pts for c in x) and 2 * q == 106 and 2 * q < p // 2)
    digest = hashlib.sha256(bytes(v for pt in pts for v in pt)).hexdigest()
    require(
        digest == "b76fa0e7ce9ad09b00575128a1c83b1cfe46653b75f4e7aab731cef5bd62ec0c"
    )
    print(
        "box certificate",
        p,
        q,
        len(pts),
        count,
        2 * q,
        vector_sum,
        "uniform normals",
        0,
        digest,
        flush=True,
    )


def geometry_controls(p):
    geo = Geometry(p)

    t = [(x, x * x % p, x**3 % p) for x in range(p)]
    cap, chords, rows = geo.analyze(t)
    require(cap and max(chords.values()) == 1 and max(map(max, rows)) <= 3)
    # Cones on a twisted cubic from different points have distinct direction conics.
    direction_conics = []
    for a in range(p):
        dirs = {geo.idir(t[a], x) for x in t if x != t[a]}
        conic = {
            i
            for i, (x, y, z) in enumerate(geo.normals)
            if (x * z - y * y + a * x * y - a * a * x * x) % p == 0
        }
        require(dirs <= conic and len(conic) == p + 1)
        direction_conics.append(frozenset(conic))
    require(len(set(direction_conics)) == p)
    # Equation (6) on samples of both a cubic and a rational quartic.
    # Full rank means that no form of the tested degree vanishes on all secants.
    for r in (3, 4):
        curve = [(x, x * x % p, pow(x, r, p)) for x in range(p)]
        for b in (1, 2, 3):
            n = (r - 1) * b + 2
            if n <= p:
                sample = Random(301 * p + 5 * r + b).sample(curve, n)
                directions = {
                    geo.normals[geo.idir(x, y)] for x, y in combinations(sample, 2)
                }
                rows = polynomial_rows(sorted(directions), p, b, homogeneous=True)
                require(rank_mod(rows, p) == comb(b + 2, 2))
    # A rational line may cut a plane cubic in one simple rational point.
    simple = [
        (a, b)
        for a, b in product(range(p), repeat=2)
        if (4 * a**3 - 27 * b * b) % p
        and sum((x**3 - a * x - b) % p == 0 for x in range(p)) == 1
    ]
    require(simple)
    # Dense planar pieces lead to homothetic copies of the direction curve.
    # All off-plane centers giving the same conic lie on one spatial line.
    plane_conic = [(t, t * t % p, 0) for t in range(p)]
    groups = {}
    for a, b, c in product(range(p), range(p), range(1, p)):
        # W=(a-x)/c, V=(b-y)/c => V=(b-a^2)/c + 2aW - cW^2.
        key = -c % p, 2 * a % p, (b - a * a) * pow(c, -1, p) % p
        groups.setdefault(key, []).append((a, b, c))
        if a == 0 and b == 0:
            require(
                all(
                    (b - y) * pow(c, -1, p) % p
                    == (
                        key[0] * ((a - x) * pow(c, -1, p)) ** 2
                        + key[1] * (a - x) * pow(c, -1, p)
                        + key[2]
                    )
                    % p
                    for x, y, _ in plane_conic
                )
            )
    require(all(len(v) == 1 for v in groups.values()))
    # The centered hyperbola xy=1 gives a nontrivial stabilizer of order two.
    groups = {}
    for a, b, c in product(range(p), range(p), range(1, p)):
        inv = pow(c, -1, p)
        key = (a * inv % p, b * inv % p, inv * inv % p)
        groups.setdefault(key, []).append((a, b, c))
    for centers in groups.values():
        require(
            len(centers) == 2
            and tuple((a + b) % p for a, b in zip(*centers))
            == (
                0,
                0,
                0,
            )
        )
    for c in (1, nonsquare(p)):
        pairs = conics(p, c)
        cap, counts, rows = geo.analyze(pairs)
        require(cap)
        uniform = geo.check_pencils(counts, rows)
        require(len(uniform) == p * (1 + (c != 1)))
        require(len(counts) == (p * p + 1 if c == 1 else p * (p + 3) // 2))
    b = (-nonsquare(p)) % p
    nonparallel = [((t * t + b) % p, t, 0) for t in range(p)] + [
        (0, t, (t * t + b) % p) for t in range(p)
    ]
    cap, _, rows = geo.analyze(nonparallel)
    require(cap and max(map(max, rows)) == p)
    s, a = pair4(p)
    require(balance(exponents(s, a, p), p))
    for side in (s, a):
        require(first_degree(side, p) == (p + 1) // 2)


def run_check(job):
    # Independent jobs return their output in input order in both interpreter modes.
    function, arguments = job
    output = io.StringIO()
    with redirect_stdout(output):
        function(*arguments)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps", type=int, default=4500, help="proposals per small-prime cap search"
    )
    parser.add_argument(
        "--box",
        nargs=2,
        type=int,
        metavar=("P", "Q"),
        help="explore a single auxiliary-prime box",
    )
    args = parser.parse_args()
    syntax = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    require(
        not any(isinstance(node, ast.Assert) for node in ast.walk(syntax)),
        "bare assertion in verifier",
    )
    if args.box:
        p, q = args.box
        if not (is_prime(p) and is_prime(q) and 2 < q < p):
            parser.error("--box needs odd primes Q < P")
        points, directions = lifted_cap(p, q)
        print(
            "lifted box",
            p,
            q,
            len(points),
            directions,
            "plane bound",
            2 * q,
            "below third",
            3 * directions < p * p,
        )
        return
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    jobs = [(box_certificate, ())]
    for p in (19, 17, 13, 11, 7, 5):
        jobs.extend(
            (fn, (p,))
            for fn in (
                prime_geometry_checks,
                exact_profile_envelope,
                classify_profile_equality,
            )
        )
    jobs.extend((experiment, (p, args.steps)) for p in reversed(PRIMES))
    jobs.extend((run, (p,)) for p in (23, 19, 17, 13, 11, 7, 5, 3))
    jobs.extend(
        (fn, ())
        for fn in (
            larger_profile_examples,
            small_algebra_checks,
            hermitian,
            numerical_implications,
            constants,
            cube_energy_and_translation_tests,
            six_conic_count,
        )
    )
    jobs.extend(
        (fn, (p,)) for p in (5, 7, 11, 13) for fn in (geometry_controls, copy_moments)
    )
    jobs.extend((conic_discriminants, (p,)) for p in (31, 17, 11))
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        for output in pool.map(run_check, jobs):
            print(output, end="")
    print("All exact finite checks passed.")


if __name__ == "__main__":
    main()
