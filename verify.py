#!/usr/bin/env python3
"""Exact finite examples for spectral sets, plane profiles and moment bounds."""

from collections import Counter
from itertools import combinations, product
from math import comb
from random import Random
from time import perf_counter


def dot(left, right):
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
        assert quotient[-1] == 0
        assert all(quotient[i] - quotient[i - 1] == row[i] - mean
                   for i in range(p))
        row = quotient
        order += 1
    return order


def convolution(row, character):
    p = len(row)
    return [sum(a * character[(t - x) % p] for x, a in enumerate(row) if a)
            for t in range(p)]


def fourier_determinant(p):
    """The Vandermonde product for the p-by-p Fourier matrix, modulo T^p-1."""
    det = [1] + [0] * (p - 1)
    for i, j in combinations(range(p), 2):
        det = [det[(t - j) % p] - det[(t - i) % p] for t in range(p)]
    assert 2 * valuation(det, p) == p * (p - 1)
    norm_square = [sum(det[s] * det[(s - t) % p] for s in range(p))
                   for t in range(p)]
    norm_square[0] -= p ** p
    assert len(set(norm_square)) == 1


def check_profile(counts, p, character, powers):
    """Compare integer division, modular moments, support and energy."""
    k, remainder = divmod(sum(counts), p)
    assert remainder == 0 and 0 < k < p and 0 <= min(counts) <= max(counts) <= p
    row = [n - k for n in counts]
    order = valuation(counts, p)
    if not any(row):
        assert order is None
        return
    first = next((i for i in range(1, p - 1) if dot(counts, powers[i]) % p), None)
    if first is None:
        assert set(counts) == {0, p}
        assert order == p - 1
    else:
        assert first == order
    assert sum(a != 0 for a in row) >= order + 1
    energy = dot(row, row)
    assert energy >= sum(abs(a) for a in row) >= 2 * order
    assert (p * energy) ** (p - 1) >= (p - 1) ** (p - 1) * p ** (2 * order)

    half = (p - 1) // 2
    if order > half:
        numerator = convolution(row, character)
        assert all(a % p == 0 for a in numerator)
        b = [a // p for a in numerator]
        assert sum(b) == 0 and valuation(b, p) == order - half
        assert all(dot(b, powers[i]) % p == 0 for i in range(order - half))
        assert row == [character[-1] * a for a in convolution(b, character)]
        assert energy == p * dot(b, b) and energy >= 2 * p * (order - half)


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
            assert valuation(row, p) == order
            check_profile(row, p, character, powers)

    # Equality in the character-convolution bound with a non-extreme profile.
    for b, step in [([1, -1], 1), ([1, -1, -1, 1], 2)]:
        if p < (5 if step == 1 else 11):
            continue
        b += [0] * (p - len(b))
        k = 2 if step == 1 else p // 2
        counts = [k + character[-1] * z for z in convolution(b, character)]
        assert valuation(counts, p) == (p - 1) // 2 + step
        assert sum((a - k) ** 2 for a in counts) == 2 * p * step
        check_profile(counts, p, character, powers)


def directions3(p):
    return ([(1, x, y) for x in range(p) for y in range(p)] +
            [(0, 1, y) for y in range(p)] + [(0, 0, 1)])


def polarity(p):
    directions = directions3(p)
    lines = {v: [u for u in directions if dot(u, v) % p == 0]
             for v in directions}
    for v in directions:
        assert len(lines[v]) == p + 1
        twice = Counter(w for u in lines[v] for w in lines[u])
        assert len(twice) == p * p + p + 1
        assert twice.pop(v) == p + 1 and set(twice.values()) == {1}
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
    assert sum(energy.values()) == size * (p * p - k)
    assert sum(chords.values()) == size * (size - 1)
    anchor = points[0]
    for v, normals in lines.items():
        assert sum(energy[u] for u in normals) == maximum + p * chords[v]
        # Two distinct normal directions form coordinates on the quotient.
        a, b = normals[:2]
        at = (dot(a, anchor) % p, dot(b, anchor) % p)
        line_size = sum((dot(a, x) % p, dot(b, x) % p) == at for x in points)
        total = sum(pencil[u][dot(u, anchor) % p] for u in normals)
        assert total == size + p * line_size
        if 0 < k < p:
            assert any(energy[u] for u in normals)
        if cap and all(energy[u] in (0, maximum) for u in normals):
            assert (k * sum(energy[u] == 0 for u in normals)) % p == 0
        if cap and k < p:
            check_profile(pencil[v], p, character, powers)
    q = len(lines)
    sum_chords = sum(chords.values())
    var_chords = q * sum(x * x for x in chords.values()) - sum_chords ** 2
    var_energy = q * sum(x * x for x in energy.values()) - sum(energy.values()) ** 2
    assert var_energy == p * var_chords
    assert len(chords) * (var_chords + sum_chords ** 2) >= q * sum_chords ** 2
    if cap and 0 < k < p:
        assert max(energy.values()) <= maximum
        assert var_chords * (size - 1) ** 2 <= (
            sum_chords ** 2 * (p * p - k) * ((gap - 1) * p + gap + 1))
        first = next((i for i in range(1, p - 1)
                      if any(dot(row, powers[i]) % p for row in pencil.values())), None)
        if first is not None:
            assert sum(e == 0 for e in energy.values()) <= p * first
            assert (p - 1 - first) * (2 * min(k, gap) + 1) >= p
        if all(any(energy[u] == 0 for u in normals) for normals in lines.values()) and k >= 2:
            assert first is not None
    return pencil, chords, energy


def conics(p, c):
    return ([(x, x * x % p, 0) for x in range(p)] +
            [(y, c * y * y % p, 1) for y in range(p)])


def check_conics(p, character):
    for c in range(1, p):
        points = conics(p, c)
        counts = chord_counts(points, p)
        expected = p * p + 1 if c == 1 else p * (p + 1) // 2 + p
        assert len(counts) == expected
        for x in points:
            from_x = {projective(tuple(a - b for a, b in zip(y, x)), p)
                      for y in points if y != x}
            assert len(from_x) == 2 * p - 1
        if c == 1:
            continue
        for r, s, t in directions3(p):
            uniform = max(profile(points, (r, s, t), p)) == 2
            if s:
                criterion = character[c] == -1 and (4 * c * s * t - (1 - c) * r * r) % p == 0
            else:
                criterion = r != 0
            assert uniform == criterion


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
    assert points and len(set(points)) == len(points)
    d = moment_strength(points, p)
    regimes = inverse_regimes(len(points), d, p)
    axes = [(1, i) for i in range(p)] + [(0, 1)]
    lines = any(set(profile(points, a, p)) <= {0, p} for a in axes)
    if any(regimes):
        assert lines
    return d, regimes, lines


def planar_examples(p, rng):
    plane = set(product(range(p), repeat=2))
    for g in range(1, max(1, p // 9) + 1):
        stripes = {(x, (3 * x + t) % p) for t in range(g) for x in range(p)}
        d, regimes, striped = planar_example(stripes, p)
        assert striped and d == p - 1
        if p >= 11:
            assert regimes[0]
        shifted = stripes - {(0, 0)} | {(0, g)}
        assert planar_example(shifted, p) == (1, (False, False), False)
        crossing = stripes | {(0, y) for y in range(p)}
        assert planar_example(crossing, p)[0] == 0
    planar_example({(x, x * x % p) for x in range(p)}, p)
    planar_example(rng.sample(sorted(plane), 2 * p), p)


def check_quotients(points, p, pencils, chords, rng):
    plane = set(product(range(p), repeat=2))
    missing = [v for v in pencils if v not in chords]
    assert missing
    for v in rng.sample(missing, min(3, len(missing))):
        a, b = pencils[v][:2]
        image = {(dot(x, a) % p, dot(x, b) % p) for x in points}
        assert len(image) == len(points)
        holes = plane - image
        assert len(holes) == p * (p - len(points) // p)
        occupied_strength, _, _ = planar_example(image, p)
        hole_strength, _, _ = planar_example(holes, p)
        assert occupied_strength == hole_strength


def four_dimensional_pair(p, nu):
    a = (1 - pow(nu, -1, p)) * pow(4, -1, p) % p
    b = (nu - 1) * pow(4, -1, p) % p
    points = ([(t, 0, t * t % p, 0) for t in range(p)] +
              [(0, t, nu * t * t % p, 1) for t in range(p)])
    spectrum = ([(i, i, 0, a * i * i % p) for i in range(p)] +
                [(j, nu * j % p, 1, b * j * j % p) for j in range(p)])
    assert len(set(spectrum)) == len(set(points)) == 2 * p
    matrix = [[dot(v, x) % p for x in points] for v in spectrum]
    for rows in (matrix, list(zip(*matrix))):
        for left, right in combinations(rows, 2):
            counts = Counter((x - y) % p for x, y in zip(left, right))
            assert len(counts) == p and set(counts.values()) == {2}
    assert p ** 4 % (2 * p) != 0


def four_shift_counts(p, shifts, all_signs=False):
    character = characters(p)
    signs = [tuple(character[(t - x) % p] for x in shifts) for t in range(p)]
    for degree in range(1, 5):
        for indices in combinations(range(4), degree):
            terms = [1] * p
            for i in indices:
                terms = [term * row[i] for term, row in zip(terms, signs)]
            assert sum(terms) ** 2 <= (degree - 1) ** 2 * p
    if all_signs:
        assert {s for s in signs if 0 not in s} == set(product((-1, 1), repeat=4))


def variance_constants(p):
    for gap in range(1, p // 9 + 1):
        k = p - gap
        numerator = (p * p - k) * ((gap - 1) * p + gap + 1)
        assert 64 * numerator <= 9 * (k * p - 1) ** 2
    assert 8 * 64 > 7 * 73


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
    curve = [(t, t * t % p, t ** 3 % p) for t in range(p)]
    _, line_chords, line_energy = incidence_examples(line, p, lines, character, powers)
    _, curve_chords, curve_energy = incidence_examples(curve, p, lines, character, powers)
    assert all(line_energy[v] == 0 for v in curve_chords)
    assert all(curve_energy[v] == 0 for v in line_chords)
    mixed = sum(line_energy[v] * sum(curve_energy[u] for u in normals)
                for v, normals in lines.items())
    assert mixed == p * (p - 1) * sum(line_energy.values())
    # A graph above the coordinate plane has its two-dimensional Fourier spectrum.
    graph = [(x, y, (x * x + y * y) % p) for x, y in product(range(p), repeat=2)]
    flat = [(x, y, 0) for x, y in product(range(p), repeat=2)]
    for v in [(1, t, 0) for t in range(p)] + [(0, 1, 0)]:
        assert profile(graph, v, p) == profile(flat, v, p) == [p] * p
    elliptical = [(x, y, (x * x - character.index(-1) * y * y) % p)
                  for x, y in rng.sample(list(product(range(p), repeat=2)), 2 * p)]
    incidence_examples(elliptical, p, lines, character, powers)
    planar_examples(p, rng)
    four_dimensional_pair(p, character.index(-1))
    variance_constants(p)
    if p >= 5:
        four_shift_counts(p, rng.sample(range(p), 4))
    print("p = {:2d}  passed".format(p))


def main():
    if not __debug__:
        raise SystemExit("Run without -O so that all exact checks are enabled.")
    started = perf_counter()
    for p in (3, 5, 7, 11, 13, 17, 19, 23):
        run(p)
    # The second planar regime requires larger p even for a single line.
    p = 83
    stripes = {(x, (5 * x + y) % p) for x in range(p) for y in (0, 1)}
    assert planar_example(stripes, p) == (p - 1, (True, True), True)
    assert planar_example(stripes - {(0, 0)} | {(0, 2)}, p) == (1, (False, False), False)
    single_line = {(x, 5 * x % p) for x in range(p)}
    assert moment_strength(single_line, p) >= 70
    assert inverse_regimes(len(single_line), 70, p) == (False, True)
    for prime in (83, 101, 1009):
        variance_constants(prime)
    four_shift_counts(1009, [0, 1, 19, 137], all_signs=True)
    print("Planar inverse example at 83 and four-shift example at 1009 passed.")
    print("All exact checks passed in {:.2f} s.".format(perf_counter() - started))


if __name__ == "__main__":
    main()
