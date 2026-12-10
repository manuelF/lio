"""Octahedral Lebedev angular quadrature rules for DFT XC and COSX grids.

Provides exact spherical quadrature nodes and weights (`w_ang` already scaled
by ``4 * pi``) matching ``lioamber/grid.f90`` bit-for-bit for 50, 116, and 194
angular points, plus the 26-point octahedral rule (exact through ``L = 7``)
used by coarse COSX grids (`GridX1`).
"""

from __future__ import annotations

import math

import numpy as np

from lio_jax.core.constants import PI

__all__ = [
    "build_lebedev_26",
    "build_lebedev_grid",
    "orbit_a6",
    "orbit_b12",
    "orbit_c8",
    "orbit_d24",
    "orbit_e24",
    "orbit_f48",
]


def orbit_a6() -> np.ndarray:
    """Return the 6-point octahedral axis orbit ``(±1, 0, 0)`` permutations.

    Returns:
        Unit-sphere Cartesian coordinates of shape ``(6, 3)``, dtype ``float64``.
    """
    return np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )


def orbit_b12() -> np.ndarray:
    """Return the 12-point octahedral edge-midpoint orbit ``(±1/sqrt(2), ±1/sqrt(2), 0)``.

    Returns:
        Unit-sphere Cartesian coordinates of shape ``(12, 3)``, dtype ``float64``.
    """
    sq2 = math.sqrt(0.5)
    return np.array(
        [
            [sq2, sq2, 0.0], [sq2, -sq2, 0.0], [-sq2, -sq2, 0.0], [-sq2, sq2, 0.0],
            [sq2, 0.0, sq2], [sq2, 0.0, -sq2], [-sq2, 0.0, -sq2], [-sq2, 0.0, sq2],
            [0.0, sq2, sq2], [0.0, sq2, -sq2], [0.0, -sq2, -sq2], [0.0, -sq2, sq2],
        ],
        dtype=np.float64,
    )


def orbit_c8() -> np.ndarray:
    """Return the 8-point octahedral vertex orbit ``(±1/sqrt(3), ±1/sqrt(3), ±1/sqrt(3))``.

    Returns:
        Unit-sphere Cartesian coordinates of shape ``(8, 3)``, dtype ``float64``.
    """
    s = 1.0 / math.sqrt(3.0)
    return np.array(
        [
            [s, s, s], [-s, s, s], [-s, -s, s], [-s, -s, -s],
            [s, -s, -s], [s, -s, s], [s, s, -s], [-s, s, -s],
        ],
        dtype=np.float64,
    )


def orbit_d24(el: float, em: float) -> np.ndarray:
    """Return the 24-point octahedral ``(±el, ±el, ±em)`` permutation orbit.

    Args:
        el: Repeated coordinate magnitude satisfying ``2 * el**2 + em**2 = 1``.
        em: Distinct coordinate magnitude.

    Returns:
        Unit-sphere Cartesian coordinates of shape ``(24, 3)``, dtype ``float64``.
    """
    signs = [
        (1, 1, 1), (-1, 1, 1), (-1, -1, 1), (-1, -1, -1),
        (1, -1, -1), (1, -1, 1), (1, 1, -1), (-1, 1, -1),
    ]
    pts = []
    for sx, sy, sz in signs:
        pts.append([sx * el, sy * el, sz * em])
    for sx, sy, sz in signs:
        pts.append([sx * el, sy * em, sz * el])
    for sx, sy, sz in signs:
        pts.append([sx * em, sy * el, sz * el])
    return np.array(pts, dtype=np.float64)


def orbit_e24(p1: float, q1: float) -> np.ndarray:
    """Return the 24-point octahedral ``(±p1, ±q1, 0)`` permutation orbit.

    Args:
        p1: First nonzero coordinate magnitude satisfying ``p1**2 + q1**2 = 1``.
        q1: Second nonzero coordinate magnitude.

    Returns:
        Unit-sphere Cartesian coordinates of shape ``(24, 3)``, dtype ``float64``.
    """
    pts = []
    for a, b in ((p1, q1), (q1, p1)):
        pts.extend([
            [a, b, 0.0], [a, -b, 0.0], [-a, -b, 0.0], [-a, b, 0.0],
            [a, 0.0, b], [a, 0.0, -b], [-a, 0.0, -b], [-a, 0.0, b],
            [0.0, a, b], [0.0, a, -b], [0.0, -a, -b], [0.0, -a, b],
        ])
    return np.array(pts, dtype=np.float64)


def orbit_f48(r1: float, u1: float, w1: float) -> np.ndarray:
    """Return the 48-point general octahedral ``(±r1, ±u1, ±w1)`` permutation orbit.

    Args:
        r1: First coordinate magnitude satisfying ``r1**2 + u1**2 + w1**2 = 1``.
        u1: Second coordinate magnitude.
        w1: Third coordinate magnitude.

    Returns:
        Unit-sphere Cartesian coordinates of shape ``(48, 3)``, dtype ``float64``.
    """
    signs = [
        (1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1),
        (1, -1, -1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1),
    ]
    perms = [
        (r1, u1, w1), (r1, w1, u1),
        (u1, r1, w1), (u1, w1, r1),
        (w1, u1, r1), (w1, r1, u1),
    ]
    pts = []
    for a, b, c in perms:
        for sx, sy, sz in signs:
            pts.append([sx * a, sy * b, sz * c])
    return np.array(pts, dtype=np.float64)


def build_lebedev_26() -> tuple[np.ndarray, np.ndarray]:
    """Return the 26-point octahedral Lebedev rule (exact through ``L = 7``).

    Returns:
        Tuple ``(pts, weights)`` where ``pts`` has shape ``(26, 3)`` and
        ``weights`` has shape ``(26,)`` (dtype ``float64``), summing to
        ``4 * pi``.
    """
    pts = np.concatenate([orbit_a6(), orbit_b12(), orbit_c8()], axis=0)
    w = np.concatenate([
        np.full(6, 4.0 * PI / 21.0, dtype=np.float64),
        np.full(12, 16.0 * PI / 105.0, dtype=np.float64),
        np.full(8, 9.0 * PI / 70.0, dtype=np.float64),
    ])
    return pts, w


def build_lebedev_grid(n_ang: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(e_xyz, w_ang)`` matching ``lioamber/grid.f90`` bit-for-bit.

    Args:
        n_ang: Number of angular grid points. Supported values are
            ``26``, ``50``, ``116``, and ``194``.

    Returns:
        Tuple ``(e_xyz, w_ang)`` with unit-sphere coordinates ``(n_ang, 3)``
        and solid-angle weights ``(n_ang,)`` summing to ``4 * pi`` (``float64``).

    Raises:
        ValueError: If ``n_ang`` is not one of the supported rule orders.
    """
    if n_ang == 26:
        return build_lebedev_26()

    pi4 = 4.0 * PI
    if n_ang == 50:
        e = np.concatenate([
            orbit_a6(),
            orbit_b12(),
            orbit_c8(),
            orbit_d24(0.301511344578, 0.904534033733),
        ], axis=0)
        w = np.concatenate([
            np.full(6, 0.0126984126985),
            np.full(12, 0.0225749559083),
            np.full(8, 0.02109375),
            np.full(24, 0.0201733355379),
        ]) * pi4
        return e, w

    if n_ang == 116:
        e = np.concatenate([
            orbit_b12(),
            orbit_c8(),
            orbit_d24(0.162263300152, 0.973314565209),
            orbit_d24(0.383386152638, 0.840255982384),
            orbit_d24(0.686647945709, 0.238807866929),
            orbit_e24(0.878158910604, 0.478369028812),
        ], axis=0)
        w = np.concatenate([
            np.full(12, 0.00200918797730),
            np.full(8, 0.00988550016044),
            np.full(24, 0.00844068048232),
            np.full(24, 0.00987390742389),
            np.full(24, 0.0093573216900),
            np.full(24, 0.00969499636166),
        ]) * pi4
        return e, w

    if n_ang == 194:
        e = np.concatenate([
            orbit_a6(),
            orbit_b12(),
            orbit_c8(),
            orbit_d24(0.444693317871, 0.777493219315),
            orbit_d24(0.289246562758, 0.912509096867),
            orbit_d24(0.671297344270, 0.314196994183),
            orbit_d24(0.129933544765, 0.982972302707),
            orbit_e24(0.938319218138, 0.345770219761),
            orbit_f48(0.836036015482, 0.159041710538, 0.525118572443),
        ], axis=0)
        w = np.concatenate([
            np.full(6, 0.00178234044724),
            np.full(12, 0.00571690594988),
            np.full(8, 0.00557338317884),
            np.full(24, 0.00551877146727),
            np.full(24, 0.00515823771181),
            np.full(24, 0.00560870408259),
            np.full(24, 0.00410677702817),
            np.full(24, 0.00505184606462),
            np.full(48, 0.00553024891623),
        ]) * pi4
        return e, w

    raise ValueError(f"Unsupported angular grid size {n_ang}")
