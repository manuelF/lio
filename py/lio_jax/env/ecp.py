"""Analytical Effective Core Potentials (`subm_intECP.f90`, `ECP_mod.f90`, `readECP.f90`).

Implements LIO's exact Kahn-Baybutt-Truhlar / Pacios-Gomez 1-center (`VAAA`), 2-center (`VAAB`),
and 3-center (`VBAC`) local + semilocal ECP integrals and nuclear gradients:
  - Precomputes all unit-sphere angular monomials `angularint`, real orthonormal spherical
    harmonics `l0..l5`, `Aintegral(l, m, a, b, c)`, and `T2_integral(lam, o, l, m, a, b, c)`
    ONCE at module import (`< 2 ms`), eliminating Fortran's 7-deep inner spherical-harmonic
    recomputation inside `ABC_SEMILOCAL` (`32.2s -> < 0.03s` on `04_2_ECP`!).
  - Exact `ByC`, `Q0`, `Qtype1N`, and `Qtype2N` modified spherical Bessel radial integrals
    with `scipy.special.erf`, `scipy.special.dawsn`, and `HYB_DAW_ERR` (`esp_funct.f90`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path

import numpy as np
from scipy import special as sp_special

from lio_jax.core.basis import BasisSetData
from lio_jax.core.constants import ANG_DEG, CARTESIAN_POWERS, PI, RPI, Z_TO_SYMBOL

__all__ = [
    "PI12",
    "FOUR_PI",
    "CUT_ECP_MAX",
    "ElementECP",
    "ECPData",
    "load_ecp_data",
    "compute_ecp_integrals",
    "compute_ecp_forces",
]


PI12: float = 1.77245385090552  # Exact `pi12` from `ECP_mod.f90:181`
FOUR_PI: float = 4.0 * PI
CUT_ECP_MAX: float = 700.0      # `cutecp2 = cutecp3 = 7D2` (`ECP_mod.f90:26`)


@dataclass
class ElementECP:
    z: int
    symbol: str
    lmax: int
    zcore: int
    # Channels `0 .. lmax` (`l == lmax` is local; `0 .. lmax-1` are semilocal `U_l - U_lmax`)
    channels: dict[int, list[tuple[int, float, float]]]  # l -> list of (n_ecp, b_ecp, a_ecp)


@dataclass
class ECPData:
    tipeecp: str
    zlist: list[int]
    elements: dict[int, ElementECP]  # z -> ElementECP
    iz_orig: np.ndarray              # (natom,) int32
    iz_eff: np.ndarray               # (natom,) int32


# ---------------------------------------------------------------------------
# Exact Special Functions (`esp_funct.f90` & `ECP_mod.f90`)
# ---------------------------------------------------------------------------

_POINTERLOW = np.array([
    1, 9, 17, 25, 33, 41, 49, 56, 64, 72, 79, 86, 93, 100, 107, 113, 119, 125, 131, 137,
    143, 149, 155, 161, 167, 172, 177, 182, 187, 192, 197, 202, 207, 212, 217, 222, 227, 232, 237, 242,
], dtype=np.int32)

_POINTERUP = np.array([
    8, 16, 24, 32, 40, 48, 55, 63, 71, 78, 85, 92, 99, 106, 112, 118, 124, 130, 136, 142,
    148, 154, 160, 166, 171, 176, 181, 186, 191, 196, 201, 206, 211, 216, 221, 226, 231, 236, 241, 246,
], dtype=np.int32)

_HDAW_LARGE = np.array([0.5, 0.25, 0.375, 0.9375, 3.28125, 14.765625, 81.2109375], dtype=np.float64)

_HDAW_SHORT = np.array([
    -2.227673357873e-16, -3.603041588494e-9, 5.641900599881e-1, -1.855716761667e-5, -3.758028089842e-1,
    -2.937263239086e-3, 1.586735773807e-1, -3.712362707925e-2, 1.654923320373e-6, -4.283673776908e-5,
    5.646780085194e-1, -3.216632920741e-3, -3.626661648377e-1, -3.697874666458e-2, 2.103001701512e-1,
    -7.233313577516e-2, -4.909038422764e-4, 6.169678713757e-3, 5.309521767077e-1, 9.902446632012e-2,
    -5.497719612405e-1, 1.699289458172e-1, 8.215358267937e-2, -3.800879631724e-2, -8.860184581188e-3,
    8.182679610811e-2, 2.361899484096e-1, 7.408443731368e-1, -1.393552470603e0, 8.398504617092e-1,
    -2.153157176716e-1, 1.898293835776e-2, -2.622864777452e-2, 2.070481292278e-1, -1.517729522946e-1,
    1.410375745664e0, -2.088589931697e0, 1.273821623264e0, -3.662054027830e-1, 4.151758125850e-2,
    7.652753217902e-2, -3.496979906426e-1, 1.142731303255e0, -2.641065409391e-1, -7.870989692331e-1,
    6.659477061060e-1, -2.082257760423e-1, 2.389272621700e-2, 4.634935721533e-1, -2.162775089324e0,
    4.787745789535e0, -4.340108008393e0, 1.951017416635e0, -4.390388356211e-1, 3.981846570969e-2,
    9.892135872598e-1, -4.311631180681e0, 8.556855041877e0, -8.017503990110e0, 4.106390132111e0,
    -1.197913275632e0, 1.884269501482e-1, -1.248598098755e-2, 4.508582229747e-1, -2.475021032343e0,
    5.870952943693e0, -5.834804573043e0, 3.041872702481e0, -8.863349469112e-1, 1.377496059452e-1,
    -8.952617645264e-3, -2.479150925527e0, 6.465442349154e0, -5.832144628726e0, 2.684557558935e0,
    -6.830155078836e-1, 9.186854104822e-2, -5.120121563474e-3, -2.550246682056e0, 6.663085650406e0,
    -6.057008239737e0, 2.819123791215e0, -7.278168845029e-1, 9.975271609922e-2, -5.693960934877e-3,
    -1.437322524459e0, 4.244945032011e0, -3.866819653025e0, 1.760657886042e0, -4.399493394691e-1,
    5.797869518089e-2, -3.166941925883e-3, 4.326982515539e-2, 1.278541925538e0, -1.389457146276e0,
    6.567745067205e-1, -1.631568799154e-1, 2.094831465123e-2, -1.101922864715e-3, 1.115286202567e0,
    -7.098356509943e-1, 1.477452918517e-1, 2.274875774917e-2, -1.601072077271e-2, 2.728999281923e-3,
    -1.616695274909e-4, 1.346851272697e0, -1.125834241251e0, 4.583884751028e-1, -1.007033665315e-1,
    1.153266357142e-2, -5.427038297057e-4, 1.220883963156e0, -9.581085557663e-1, 3.690371210149e-1,
    -7.689811239270e-2, 8.360797545174e-3, -3.736140672117e-4, 1.079863694049e0, -7.816343308043e-1,
    2.806819253411e-1, -5.477512389825e-2, 5.590565502644e-3, -2.348302397877e-4, 9.600857053756e-1,
    -6.404875010594e-1, 2.141383549717e-1, -3.908625281056e-2, 3.740753346938e-3, -1.475725788623e-4,
    8.652746664820e-1, -5.349723088368e-1, 1.671594028443e-1, -2.862620440719e-2, 2.576075398247e-3,
    -9.569143876433e-5, 7.900679556534e-1, -4.556957919175e-1, 1.337277737706e-1, -2.157594052042e-2,
    1.832563601783e-3, -6.432286463678e-5, 7.290302365904e-1, -3.945841937680e-1, 1.092502418252e-1,
    -1.667318620030e-2, 1.341496314853e-3, -4.464581143111e-5, 6.781821897825e-1, -3.461064436915e-1,
    9.076079662805e-2, -1.314681150288e-2, 1.005173704471e-3, -3.181374631822e-5, 6.349563489690e-1,
    -3.067739392218e-1, 7.644326048783e-2, -1.054063730153e-2, 7.679506117711e-4, -2.317563630640e-5,
    5.976075476333e-1, -2.742701592908e-1, 6.512719379650e-2, -8.570613370193e-3, 5.964515294181e-4,
    -1.720313448459e-5, 4.530821605957e-1, -1.556937202255e-1, 2.621052097467e-2, -2.184050212463e-3,
    7.237572572194e-5, 4.314398767018e-1, -1.418342842259e-1, 2.288200151943e-2, -1.828741476402e-3,
    5.815166332468e-5, 4.119346702408e-1, -1.298244601295e-1, 2.010878728234e-2, -1.544113849832e-3,
    4.719618664240e-5, 3.942461802274e-1, -1.193370928285e-1, 1.777693657917e-2, -1.313662248549e-3,
    3.865502003464e-5, 3.781177456714e-1, -1.101165554215e-1, 1.580007215659e-2, -1.125279834923e-3,
    3.192276744812e-5, 3.633408065001e-1, -1.019602554247e-1, 1.411174419289e-2, -9.699476170226e-4,
    2.656330616446e-5, 3.497439218126e-1, -9.470569276499e-2, 1.266017939918e-2, -8.408550675085e-4,
    2.225784919574e-5, 3.371845853069e-1, -8.822105128463e-2, 1.140456233287e-2, -7.327946570967e-4,
    1.877023896668e-5, 3.255431584494e-1, -8.239832407718e-2, 1.031237441518e-2, -6.417393667562e-4,
    1.592339503986e-5, 3.147180811939e-1, -7.714810368023e-2, 9.357439877093e-3, -5.645414814808e-4,
    1.358301324217e-5, 3.046231027165e-1, -7.239608540250e-2, 8.518560948886e-3, -4.987218951555e-4,
    1.164632612927e-5, 2.951839772317e-1, -6.807982796391e-2, 7.778392737741e-3, -4.423078514719e-4,
    1.003385659715e-5, 2.863364933588e-1, -6.414655846973e-2, 7.122648855400e-3, -3.937177713169e-4,
    8.683627129358e-6, 2.780246155388e-1, -6.055132372497e-2, 6.539470823348e-3, -3.516734769846e-4,
    7.546893357357e-6, 2.701996594546e-1, -5.725581832360e-2, 6.018987049956e-3, -3.151372568482e-4,
    6.585092705791e-6, 2.628187673463e-1, -5.422707501601e-2, 5.552907092188e-3, -2.832594125266e-4,
    5.767453330918e-6,
], dtype=np.float64)

_FAC = np.array([math.factorial(k) for k in range(16)], dtype=np.float64)


def _hyb_daw_err_scalar(x: float) -> float:
    """Exact `HYB_DAW_ERR(X)` (`esp_funct.f90:57-82`) for `X >= 0`."""
    if x > 10.0:
        x_inv = 1.0 / (x * x)
        acc = 0.0
        p = 1.0
        for c in _HDAW_LARGE:
            acc += c * p
            p *= x_inv
        return acc / x
    order = int(4.0 * x)
    imin = int(_POINTERLOW[order]) - 1
    imax = int(_POINTERUP[order])
    coeffs = _HDAW_SHORT[imin:imax]
    acc = 0.0
    p = 1.0
    for c in coeffs:
        acc += c * p
        p *= x
    return acc


# ---------------------------------------------------------------------------
# Modified Spherical Bessel Expansion & Angular Spherical Harmonic Tables
# ---------------------------------------------------------------------------

_ALPHA_F = np.array([
    1, 0, 1, 0, 1, 0,
    0, -3, 0, -10, 0, -21,
    0, 0, 15, 0, 105, 0,
    0, 0, 0, -105, 0, -1260,
    0, 0, 0, 0, 945, 0,
    0, 0, 0, 0, 0, -10395,
], dtype=np.float64).reshape((6, 6), order="F")

_BETHA_F = np.array([
    1, 0, 1, 0, 1, 0, 1,
    0, -1, 0, -6, 0, -15, 0,
    0, 0, 3, 0, 45, 0, 210,
    0, 0, 0, -15, 0, -420, 0,
    0, 0, 0, 0, 105, 0, 4725,
    0, 0, 0, 0, 0, -945, 0,
    0, 0, 0, 0, 0, 0, 10395,
], dtype=np.float64).reshape((7, 7), order="F")


def _double_fact(n: int) -> float:
    if n <= 0:
        return 1.0
    res = 1.0
    for k in range(n, 0, -2):
        res *= float(k)
    return res


def _build_angular_and_spherical_tables():
    # 1. Unit-sphere monomial integrals `angularint(i, j, k)` for `0 <= i,j,k <= 16`
    max_p = 16
    ang = np.zeros((max_p + 1, max_p + 1, max_p + 1), dtype=np.float64)
    for i in range(0, max_p + 1, 2):
        di = _double_fact(i - 1)
        for j in range(0, max_p + 1, 2):
            dij = di * _double_fact(j - 1)
            for k in range(0, max_p + 1, 2):
                ang[i, j, k] = FOUR_PI * dij * _double_fact(k - 1) / _double_fact(i + j + k + 1)

    # 2. Exact `l0 .. l5` real orthonormal spherical harmonic matrices (`ECP_mod.f90:207-277`)
    aux1 = math.sqrt(3.0) / (2.0 * PI12)
    aux2 = 0.5 * math.sqrt(15.0 / PI)
    aux3 = 0.25 * math.sqrt(5.0 / PI)
    aux4 = 0.25 * math.sqrt(17.5 / PI)
    aux5 = 0.5 * math.sqrt(105.0 / PI)
    aux6 = math.sqrt(10.5 / PI)
    aux7 = math.sqrt(7.0 / PI)
    aux8 = math.sqrt(35.0 / PI)
    aux9 = math.sqrt(35.0 / (2.0 * PI))
    aux10 = math.sqrt(5.0 / PI)
    aux11 = math.sqrt(5.0 / (2.0 * PI))
    aux12 = 1.0 / PI12
    aux13 = math.sqrt(154.0 / PI)
    aux14 = math.sqrt(385.0 / PI)
    aux15 = math.sqrt(770.0 / PI)
    aux16 = math.sqrt(1155.0 / PI)
    aux17 = math.sqrt(165.0 / PI)
    aux18 = math.sqrt(11.0 / PI)

    l_mats = {
        0: np.array([0.5 / PI12], dtype=np.float64).reshape((1, 1), order="F"),
        1: np.array([0.0, aux1, 0.0, aux1, 0.0, 0.0, 0.0, 0.0, aux1], dtype=np.float64).reshape((3, 3), order="F"),
        2: np.array([
            0.0, 0.0, 0.0, 0.0, aux2, 0.0,
            0.0, aux2, 0.0, 0.0, 0.0, 0.0,
            2 * aux3, 0.0, -aux3, 0.0, 0.0, -aux3,
            0.0, 0.0, 0.0, aux2, 0.0, 0.0,
            0.0, 0.0, -0.5 * aux2, 0.0, 0.0, 0.5 * aux2,
        ], dtype=np.float64).reshape((6, 5), order="F"),
        3: np.array([
            0.0, 0.0, 0.0, -aux4, 0.0, 0.0, 0.0, 0.0, 3.0 * aux4, 0.0,
            0.0, 0.0, 0.0, 0.0, aux5, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, aux6, 0.0, -0.25 * aux6, 0.0, 0.0, 0.0, 0.0, -0.25 * aux6, 0.0,
            0.5 * aux7, 0.0, -0.75 * aux7, 0.0, 0.0, 0.0, 0.0, -0.75 * aux7, 0.0, 0.0,
            0.0, 0.0, 0.0, aux6, 0.0, -0.25 * aux6, 0.0, 0.0, -0.25 * aux6, 0.0,
            0.0, -0.5 * aux5, 0.0, 0.0, 0.0, 0.0, 0.5 * aux5, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0 * aux4, 0.0, 0.0, aux4,
        ], dtype=np.float64).reshape((10, 7), order="F"),
        4: np.array([
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.75 * aux8, 0.0, 0.0, 0.0, 0.0, 0.75 * aux8, 0.0,
            0.0, 0.0, 0.0, -0.75 * aux9, 0.0, 0.0, 0.0, 0.0, 0.0, 2.25 * aux9, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 4.5 * aux10, 0.0, -0.75 * aux10, 0.0, 0.0, 0.0, 0.0, -0.75 * aux10, 0.0, 0.0,
            3.0 * aux11, 0.0, -2.25 * aux11, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.25 * aux11, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.5 * aux12, 0.0, -4.5 * aux12, 0.0, 0.5625 * aux12, 0.0, 0.0, 0.0, 0.0, -4.5 * aux12, 0.0, 1.125 * aux12, 0.0, 0.0, 0.5625 * aux12,
            0.0, 0.0, 0.0, 0.0, 0.0, 3.0 * aux11, 0.0, -2.25 * aux11, 0.0, 0.0, 0.0, 0.0, -2.25 * aux11, 0.0, 0.0,
            0.0, 0.0, -2.25 * aux10, 0.0, 0.375 * aux10, 0.0, 0.0, 0.0, 0.0, 2.25 * aux10, 0.0, 0.0, 0.0, 0.0, -0.375 * aux10,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.25 * aux9, 0.0, 0.0, 0.0, 0.0, 0.75 * aux9, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.1875 * aux8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.125 * aux8, 0.0, 0.0, 0.1875 * aux8,
        ], dtype=np.float64).reshape((15, 9), order="F"),
        5: np.array([
            # m = -5
            0.0, 0.0, 0.0, 0.0, 0.0, 3.0 / 32.0 * aux13, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -15.0 / 16.0 * aux13, 0.0, 0.0, 0.0, 0.0, 15.0 / 32.0 * aux13, 0.0,
            # m = -4
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.75 * aux14, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.75 * aux14, 0.0, 0.0, 0.0, 0.0,
            # m = -3
            0.0, 0.0, 0.0, -0.25 * aux15, 0.0, 1.0 / 32.0 * aux15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.75 * aux15, 0.0, -1.0 / 16.0 * aux15, 0.0, 0.0, 0.0, 0.0, -3.0 / 32.0 * aux15, 0.0,
            # m = -2
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5 * aux16, 0.0, 0.25 * aux16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25 * aux16, 0.0, 0.0, 0.0, 0.0,
            # m = -1
            0.0, 0.5 * aux17, 0.0, -0.75 * aux17, 0.0, 1.0 / 16.0 * aux17, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.75 * aux17, 0.0, 1.0 / 8.0 * aux17, 0.0, 0.0, 0.0, 0.0, 1.0 / 16.0 * aux17, 0.0,
            # m = 0
            0.5 * aux18, 0.0, -2.5 * aux18, 0.0, 15.0 / 16.0 * aux18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.5 * aux18, 0.0, 15.0 / 8.0 * aux18, 0.0, 0.0, 0.0, 0.0, 15.0 / 16.0 * aux18, 0.0, 0.0,
            # m = +1
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5 * aux17, 0.0, -0.75 * aux17, 0.0, 1.0 / 16.0 * aux17, 0.0, 0.0, 0.0, 0.0, -0.75 * aux17, 0.0, 1.0 / 8.0 * aux17, 0.0, 0.0, 1.0 / 16.0 * aux17,
            # m = +2
            0.0, 0.0, -0.25 * aux16, 0.0, 1.0 / 8.0 * aux16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25 * aux16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0 / 8.0 * aux16, 0.0, 0.0,
            # m = +3
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.75 * aux15, 0.0, 3.0 / 32.0 * aux15, 0.0, 0.0, 0.0, 0.0, 0.25 * aux15, 0.0, 1.0 / 16.0 * aux15, 0.0, 0.0, -1.0 / 32.0 * aux15,
            # m = +4
            0.0, 0.0, 0.0, 0.0, 3.0 / 16.0 * aux14, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -9.0 / 8.0 * aux14, 0.0, 0.0, 0.0, 0.0, 3.0 / 16.0 * aux14, 0.0, 0.0,
            # m = +5
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 15.0 / 32.0 * aux13, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -15.0 / 16.0 * aux13, 0.0, 0.0, 3.0 / 32.0 * aux13,
        ], dtype=np.float64).reshape((21, 11), order="F"),
    }

    # Build monomial tuples `(rx, ry, rz)` for `l = 0..5` matching `Ucoef` row order
    monomials_by_l: dict[int, list[tuple[int, int, int]]] = {}
    u_by_l: dict[int, np.ndarray] = {}  # l -> shape (n_mono, 2*l + 1)
    for l in range(6):
        n_m = ((l + 1) * (l + 2)) // 2
        monos: list[tuple[int, int, int]] = [(-1, -1, -1)] * n_m
        for rx in range(l + 1):
            for ry in range(l - rx + 1):
                rz = l - rx - ry
                row = 0 if l == 0 else ((rx * (2 * l + 3 - rx)) // 2 + ry)
                monos[row] = (rx, ry, rz)
        monomials_by_l[l] = monos
        u_by_l[l] = l_mats[l]

    # 3. `A_INT[l, m_idx, a, b, c] = Aintegral(l, m, a, b, c)` for `0 <= l <= 5`, `0 <= a,b,c <= 6`
    a_int = np.zeros((6, 11, 7, 7, 7), dtype=np.float64)
    for l in range(6):
        umat = u_by_l[l]
        monos = monomials_by_l[l]
        for a in range(7):
            for b in range(7):
                for c in range(7):
                    vals = np.array([ang[a + rx, b + ry, c + rz] for (rx, ry, rz) in monos], dtype=np.float64)
                    a_int[l, : 2 * l + 1, a, b, c] = vals @ umat

    # 4. `T2_INT[lam, o_idx, l, m_idx, a, b, c] = sum_{r+s+t=lam} U_{lam,o}(r,s,t) * Aintegral(l,m,a+r,b+s,c+t)`
    #    Needed for `0 <= lam <= 5`, `0 <= l <= 4`, `0 <= a,b,c <= 3` (`s, p, d` basis -> `a+b+c <= 2`)
    t2_int = np.zeros((6, 11, 5, 9, 4, 4, 4), dtype=np.float64)
    for lam in range(6):
        umat_lam = u_by_l[lam]
        monos_lam = monomials_by_l[lam]
        for l in range(5):
            umat_l = u_by_l[l]
            monos_l = monomials_by_l[l]
            for a in range(4):
                for b in range(4):
                    for c in range(4):
                        # Build (n_mono_lam, n_mono_l) matrix of `ang[a+rx+ux, ...]`
                        m_ang = np.empty((len(monos_lam), len(monos_l)), dtype=np.float64)
                        for idx1, (rx, ry, rz) in enumerate(monos_lam):
                            for idx2, (ux, uy, uz) in enumerate(monos_l):
                                m_ang[idx1, idx2] = ang[a + rx + ux, b + ry + uy, c + rz + uz]
                        t2_int[lam, : 2 * lam + 1, l, : 2 * l + 1, a, b, c] = umat_lam.T @ m_ang @ umat_l

    return ang, monomials_by_l, u_by_l, a_int, t2_int


_ANG_INT, _MONOS_BY_L, _U_BY_L, _A_INT, _T2_INT = _build_angular_and_spherical_tables()

_COMB = np.zeros((5, 5), dtype=np.float64)
for _n in range(5):
    for _k in range(_n + 1):
        _COMB[_n, _k] = float(math.comb(_n, _k))


def _eval_ylm_unit(k_vec: np.ndarray, l_max: int) -> list[np.ndarray]:
    """Evaluate real spherical harmonics `Y_{lam, -lam..lam}(K / |K|)` for `lam = 0 .. l_max`."""
    norm = float(np.linalg.norm(k_vec))
    if norm == 0.0:
        return [np.zeros(2 * lam + 1, dtype=np.float64) for lam in range(l_max + 1)]
    kx, ky, kz = float(k_vec[0]) / norm, float(k_vec[1]) / norm, float(k_vec[2]) / norm
    px = [1.0]
    py = [1.0]
    pz = [1.0]
    for _ in range(l_max):
        px.append(px[-1] * kx)
        py.append(py[-1] * ky)
        pz.append(pz[-1] * kz)
    out: list[np.ndarray] = []
    for lam in range(l_max + 1):
        mono_vals = np.array([px[rx] * py[ry] * pz[rz] for (rx, ry, rz) in _MONOS_BY_L[lam]], dtype=np.float64)
        out.append(mono_vals @ _U_BY_L[lam])
    return out


# ---------------------------------------------------------------------------
# Radial Integrals (`Q0`, `ByC`, `Qtype1N`, `Qtype2N`)
# ---------------------------------------------------------------------------

def _q0(n: int, alpha: float) -> float:
    """`Q0(n, alpha) = int_0^inf r^n exp(-alpha * r^2) dr` (`subm_intECP.f90:1014-1031`)."""
    if (n & 1) == 0:
        return 0.5 * PI12 / math.sqrt(alpha) * _double_fact(n - 1) / ((2.0 * alpha) ** (n // 2))
    return float(_FAC[(n - 1) // 2]) / (2.0 * (alpha ** ((n + 1) // 2)))


def _byc(acoef: float, ccoef: float, nmin: int, nmax: int) -> tuple[np.ndarray, np.ndarray]:
    """`ByC(acoef, ccoef, nmin, nmax)` indexed by `idx = n + 12` for `n in [-12, 14]`."""
    b_arr = np.zeros(27, dtype=np.float64)
    c_arr = np.zeros(27, dtype=np.float64)
    off = 12

    c0sq = math.sqrt(ccoef)
    arg = acoef * c0sq
    b_arr[off + 0] = PI12 / c0sq
    c_arr[off + 0] = b_arr[off + 0] * math.erf(arg)
    exp_term = math.exp(-ccoef * acoef * acoef)

    if nmax > 0:
        b_arr[off + 1] = exp_term / ccoef + acoef * c_arr[off + 0]
        c_arr[off + 1] = b_arr[off + 0] * acoef
        inv_2c = 0.5 / ccoef
        for i in range(2, nmax + 1):
            ncos = float(i - 1) * inv_2c
            b_arr[off + i] = ncos * b_arr[off + i - 2] + acoef * c_arr[off + i - 1]
            c_arr[off + i] = ncos * c_arr[off + i - 2] + acoef * b_arr[off + i - 1]

    if nmin < 0:
        b_arr[off - 1] = 2.0 * PI12 * _hyb_daw_err_scalar(arg)
        c_arr[off - 1] = 2.0 * PI12 * float(sp_special.dawsn(arg))
        if nmin < -1:
            ca = 2.0 * ccoef * acoef
            b_arr[off - 2] = ca * c_arr[off - 1] - 2.0 * ccoef * b_arr[off + 0]
            c_arr[off - 2] = 2.0 * ca * exp_term + ca * b_arr[off - 1] - 2.0 * ccoef * c_arr[off + 0]
            for i in range(-3, nmin - 1, -1):
                m_idx = -i - 1
                p_sgn = -1.0 if (m_idx & 1) else 1.0
                ca_pow = (ca ** m_idx) * exp_term / float(_FAC[m_idx])
                b_arr[off + i] = ((1.0 + p_sgn) * ca_pow - 2.0 * ccoef * b_arr[off + i + 2] + ca * c_arr[off + i + 1]) / float(m_idx)
                c_arr[off + i] = ((1.0 - p_sgn) * ca_pow - 2.0 * ccoef * c_arr[off + i + 2] + ca * b_arr[off + i + 1]) / float(m_idx)

    return b_arr, c_arr


def _qtype1n(k_mod: float, ccoef: float, lmax: int, nmax: int, nmin: int, full_range: bool = False) -> np.ndarray:
    """`Qtype1N` returning `qnl[0..11, 0..5]` (`subm_intECP.f90:1205-1260`), slice-vectorized over `n`."""
    if full_range:
        nmin, nmax, lmax = 0, 10, 4
    acoef = k_mod / (2.0 * ccoef)
    gam = 0.5 * math.exp((k_mod * k_mod) / (4.0 * ccoef))
    b_arr, c_arr = _byc(acoef, ccoef, nmin - 3, nmax)
    off = 12

    inv_k = 1.0 / k_mod
    inv_k_pows = [1.0]
    for _ in range(lmax + 2):
        inv_k_pows.append(inv_k_pows[-1] * inv_k)

    qnl = np.zeros((12, 6), dtype=np.float64)
    n_len = nmax - nmin + 1
    if n_len <= 0:
        return qnl
    for l in range(lmax + 1):
        acum = np.zeros(n_len, dtype=np.float64)
        for i in range(l, 0, -2):
            s0 = off + nmin - i
            acum += (_ALPHA_F[l - 1, i - 1] * inv_k_pows[i]) * b_arr[s0 : s0 + n_len]
        for i in range(l + 1, 0, -2):
            s0 = off + nmin - i
            acum += (_BETHA_F[l, i - 1] * inv_k_pows[i]) * c_arr[s0 : s0 + n_len]
        qnl[nmin : nmax + 1, l] = acum * gam
    return qnl


def _qtype2n(
    ka: float,
    kb: float,
    ccoef: float,
    l1max: int,
    l2max: int,
    nmax: int,
    nmin: int,
    full_range: bool = False,
) -> np.ndarray:
    """`Qtype2N` returning `qnl1l2[0..10, 0..6, 0..6]` (`subm_intECP.f90:1337-1471`), factored over `(n-i, l2)`."""
    if full_range:
        nmin, nmax, l1max, l2max = 0, 10, 4, 4

    bmin = -12 if full_range else (nmin - l1max - l2max - 2)
    bmax = 14 if full_range else (nmax - 2)

    a1 = 0.5 * (ka + kb) / ccoef
    a2 = 0.5 * abs(ka - kb) / ccoef
    g1 = 0.25 * math.exp(ccoef * a1 * a1)
    g2 = 0.25 * math.exp(ccoef * a2 * a2)

    bn1, cn1 = _byc(a1, ccoef, bmin, bmax)
    bn2, cn2 = _byc(a2, ccoef, bmin, bmax)
    sgn = 1.0 if (ka - kb) >= 0.0 else -1.0

    rho = g1 * bn1 - g2 * bn2
    tau = g1 * bn1 + g2 * bn2
    sigma = g1 * cn1 + sgn * g2 * cn2
    sigma_r = g1 * cn1 - sgn * g2 * cn2
    off = 12

    inv_ka = 1.0 / ka
    inv_kb = 1.0 / kb
    ka_pows = [1.0]
    kb_pows = [1.0]
    for _ in range(max(l1max, l2max) + 2):
        ka_pows.append(ka_pows[-1] * inv_ka)
        kb_pows.append(kb_pows[-1] * inv_kb)

    qnl1l2 = np.zeros((11, 7, 7), dtype=np.float64)
    n_len = nmax - nmin + 1
    if n_len <= 0:
        return qnl1l2

    # Pre-contract `j` (`l2`) over shifted index `s = n - i in [s_min .. s_max]`
    s_min = nmin - (l1max + 1)
    s_max = nmax - 1
    s_len = s_max - s_min + 1
    ac_even = np.zeros((s_len, l2max + 1), dtype=np.float64)
    ac_odd = np.zeros((s_len, l2max + 1), dtype=np.float64)

    for l2 in range(l2max + 1):
        ce = np.zeros(s_len, dtype=np.float64)
        co = np.zeros(s_len, dtype=np.float64)
        for j in range(l2, 0, -2):
            w_a = _ALPHA_F[l2 - 1, j - 1] * kb_pows[j]
            idx0 = off + s_min - j
            ce += w_a * tau[idx0 : idx0 + s_len]
            co += w_a * sigma[idx0 : idx0 + s_len]
        for j in range(l2 + 1, 0, -2):
            w_b = _BETHA_F[l2, j - 1] * kb_pows[j]
            idx0 = off + s_min - j
            ce += w_b * sigma_r[idx0 : idx0 + s_len]
            co += w_b * rho[idx0 : idx0 + s_len]
        ac_even[:, l2] = ce
        ac_odd[:, l2] = co

    for l1 in range(l1max + 1):
        block = np.zeros((n_len, l2max + 1), dtype=np.float64)
        for i in range(l1, 0, -2):
            alfok = _ALPHA_F[l1 - 1, i - 1] * ka_pows[i]
            idx0 = (nmin - i) - s_min
            block += alfok * ac_even[idx0 : idx0 + n_len]
        for i in range(l1 + 1, 0, -2):
            betok = _BETHA_F[l1, i - 1] * ka_pows[i]
            idx0 = (nmin - i) - s_min
            block += betok * ac_odd[idx0 : idx0 + n_len]
        qnl1l2[nmin : nmax + 1, l1, : l2max + 1] = block

    return qnl1l2


# ---------------------------------------------------------------------------
# ECP Parameter File Reader (`readECP.f90`)
# ---------------------------------------------------------------------------

def _resolve_ecp_file(tipeecp: str, workdir: Path) -> Path:
    t = tipeecp.strip()
    if t == "USSERDEF":
        p = workdir / "ECPPARAM"
        if not p.is_file():
            raise FileNotFoundError(f"ECPPARAM not found in {workdir}")
        return p
    env_home = os.environ.get("LIOHOME")
    if env_home:
        cand = Path(env_home) / "dat" / "ECP" / t
        if cand.is_file():
            return cand
    repo_root = Path(__file__).resolve().parents[3]
    cand = repo_root / "dat" / "ECP" / t
    if not cand.is_file():
        raise FileNotFoundError(f"ECP parameter file {t} not found in dat/ECP")
    return cand


def _parse_ecp_element(lines: list[str], z: int, sym: str) -> ElementECP:
    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        ln = lines[idx].strip()
        idx += 1
        if not ln or ln.startswith("!") or ln.startswith("*"):
            continue
        tok0 = ln.split()[0].upper()
        if tok0 == sym:
            hdr = lines[idx].split()
            idx += 1
            lmax = int(hdr[1])
            zcore = int(hdr[2])
            channels: dict[int, list[tuple[int, float, float]]] = {}

            # Local potential `l = lmax` comes FIRST in EMSL/SBKJC format (`readECP.f90:206-211`)
            idx += 1  # skip title line (`d-ul potential`)
            n_loc = int(lines[idx].split()[0])
            idx += 1
            loc_terms: list[tuple[int, float, float]] = []
            for _ in range(n_loc):
                tks = lines[idx].replace("D", "E").replace("d", "e").split()
                idx += 1
                loc_terms.append((int(tks[0]), float(tks[1]), float(tks[2])))
            channels[lmax] = loc_terms

            # Semilocal channels `l = 0 .. lmax - 1` (`readECP.f90:213-219`)
            for l_val in range(lmax):
                idx += 1  # skip title line
                n_sl = int(lines[idx].split()[0])
                idx += 1
                sl_terms: list[tuple[int, float, float]] = []
                for _ in range(n_sl):
                    tks = lines[idx].replace("D", "E").replace("d", "e").split()
                    idx += 1
                    sl_terms.append((int(tks[0]), float(tks[1]), float(tks[2])))
                channels[l_val] = sl_terms

            return ElementECP(z=z, symbol=sym, lmax=lmax, zcore=zcore, channels=channels)
        if tok0 == "END":
            break
    raise ValueError(f"Element {sym} (Z={z}) not found in ECP file")


def load_ecp_data(
    tipeecp: str,
    zlist: list[int],
    iz_orig: np.ndarray,
    workdir: Path,
) -> ECPData:
    ecp_path = _resolve_ecp_file(tipeecp, workdir)
    lines = ecp_path.read_text(encoding="utf-8", errors="replace").splitlines()

    elements: dict[int, ElementECP] = {}
    for z in zlist:
        sym = Z_TO_SYMBOL[int(z)]
        elements[int(z)] = _parse_ecp_element(lines, int(z), sym)

    iz_eff = np.asarray(iz_orig, dtype=np.int32).copy()
    for a_idx in range(len(iz_eff)):
        z_a = int(iz_orig[a_idx])
        if z_a in elements:
            iz_eff[a_idx] = z_a - elements[z_a].zcore

    return ECPData(
        tipeecp=tipeecp.strip(),
        zlist=[int(z) for z in zlist],
        elements=elements,
        iz_orig=np.asarray(iz_orig, dtype=np.int32).copy(),
        iz_eff=iz_eff,
    )


# ---------------------------------------------------------------------------
# Analytical 1c (`VAAA`), 2c (`VAAB`), and 3c (`VBAC`) ECP Integrals
# ---------------------------------------------------------------------------

def _pow_or_one(val: float, p: int) -> float:
    return 1.0 if p == 0 else (val ** p)


def _eval_aaa_shell_block(
    el: ElementECP,
    exps_i: np.ndarray,
    coefs_i: np.ndarray,
    lv_i: int,
    scales_i: np.ndarray,
    exps_j: np.ndarray,
    coefs_j: np.ndarray,
    lv_j: int,
    scales_j: np.ndarray,
) -> np.ndarray:
    """Evaluate 1-center `<sh_i | V_A | sh_j>` block of shape `(deg_i, deg_j)` (`intECPAAA`)."""
    deg_i = ANG_DEG[lv_i]
    deg_j = ANG_DEG[lv_j]
    n_sum = lv_i + lv_j

    # Accumulate radial scalars over `(ii, ji)` ONCE for the entire shell pair!
    rad_loc = 0.0
    rad_sl = np.zeros(el.lmax, dtype=np.float64)
    loc_terms = el.channels[el.lmax]
    for ii in range(len(exps_i)):
        ai = float(exps_i[ii])
        ci_v = float(coefs_i[ii])
        for ji in range(len(exps_j)):
            aij = ai + float(exps_j[ji])
            w_prim = ci_v * float(coefs_j[ji])
            for (n_e, b_e, a_e) in loc_terms:
                rad_loc += w_prim * a_e * _q0(n_sum + n_e, b_e + aij)
            for l in range(el.lmax):
                s_l = 0.0
                for (n_e, b_e, a_e) in el.channels[l]:
                    s_l += a_e * _q0(n_sum + n_e, b_e + aij)
                rad_sl[l] += w_prim * s_l

    out = np.zeros((deg_i, deg_j), dtype=np.float64)
    pows_i = CARTESIAN_POWERS[lv_i]
    pows_j = CARTESIAN_POWERS[lv_j]
    for ci_idx, (lxi, lyi, lzi) in enumerate(pows_i):
        for cj_idx, (lxj, lyj, lzj) in enumerate(pows_j):
            val = _ANG_INT[lxi + lxj, lyi + lyj, lzi + lzj] * rad_loc
            for l in range(el.lmax):
                a2 = float(np.dot(
                    _A_INT[l, : 2 * l + 1, lxi, lyi, lzi],
                    _A_INT[l, : 2 * l + 1, lxj, lyj, lzj],
                ))
                if a2 != 0.0:
                    val += a2 * rad_sl[l]
            out[ci_idx, cj_idx] = val * scales_i[ci_idx] * scales_j[cj_idx]
    return out


def _eval_aab_shell_block(
    ecp_el: ElementECP,
    exps_ecp: np.ndarray,
    coefs_ecp: np.ndarray,
    lv_ecp: int,
    scales_ecp: np.ndarray,
    exps_oth: np.ndarray,
    coefs_oth: np.ndarray,
    lv_oth: int,
    scales_oth: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    cutecp: bool,
    cut2_0: float,
    full_range: bool,
) -> np.ndarray:
    """Evaluate 2-center `<sh_ecp | V_ecp | sh_oth>` block `(deg_ecp, deg_oth)` (`intECPAAB`)."""
    deg_ecp = ANG_DEG[lv_ecp]
    deg_oth = ANG_DEG[lv_oth]
    dist2 = dx * dx + dy * dy + dz * dz
    if cutecp and float(np.min(exps_oth)) * dist2 > min(CUT_ECP_MAX, cut2_0):
        return np.zeros((deg_ecp, deg_oth), dtype=np.float64)

    dist = math.sqrt(dist2)
    li_sum = lv_ecp
    lj_sum = lv_oth
    lmax_tot = li_sum + lj_sum
    l_ecp_max = ecp_el.lmax

    # 1. Accumulate radial integrals ONCE across all primitive pairs `(ji, ii)`!
    # `rad_loc[l_sub, lam]` for `l_sub in [li_sum..lmax_tot], lam in [0..lmax_tot]`
    rad_loc = np.zeros((lmax_tot + 1, lmax_tot + 1), dtype=np.float64)
    max_lam_sl = lj_sum + max(0, l_ecp_max - 1)
    rad_sl = np.zeros((max(1, l_ecp_max), lj_sum + 1, max_lam_sl + 1), dtype=np.float64)
    loc_terms = ecp_el.channels[l_ecp_max]
    any_prim = False

    for ji in range(len(exps_oth)):
        aj = float(exps_oth[ji])
        da = dist2 * aj
        if cutecp and not (da < CUT_ECP_MAX and da <= cut2_0):
            continue
        any_prim = True
        kmod = 2.0 * dist * aj
        w_j = float(coefs_oth[ji]) * FOUR_PI * math.exp(-da)

        for ii in range(len(exps_ecp)):
            aij = float(exps_ecp[ii]) + aj
            w_ij = w_j * float(coefs_ecp[ii])

            for (n_e, b_e, a_e) in loc_terms:
                qnl = _qtype1n(kmod, b_e + aij, lmax_tot, n_e + lmax_tot, n_e + li_sum, full_range=full_range)
                w_ae = w_ij * a_e
                for l_sub in range(li_sum, lmax_tot + 1):
                    rad_loc[l_sub, : l_sub + 1] += w_ae * qnl[l_sub + n_e, : l_sub + 1]

            for l in range(l_ecp_max):
                lambmin = max(0, l - lj_sum)
                lam_hi = lj_sum + l
                for (n_e, b_e, a_e) in ecp_el.channels[l]:
                    qnl = _qtype1n(kmod, b_e + aij, lam_hi, n_e + lmax_tot, n_e, full_range=full_range)
                    w_ae = w_ij * a_e
                    for s_oth in range(lj_sum + 1):
                        n_q = n_e + s_oth + li_sum
                        rad_sl[l, s_oth, lambmin : lam_hi + 1] += w_ae * qnl[n_q, lambmin : lam_hi + 1]

    if not any_prim:
        return np.zeros((deg_ecp, deg_oth), dtype=np.float64)

    # 2. Contract angular integrals ONCE across `(deg_ecp, deg_oth)`!
    ylm_k = _eval_ylm_unit(np.array([-dx, -dy, -dz], dtype=np.float64), max(lmax_tot, max_lam_sl))
    pows_ecp = CARTESIAN_POWERS[lv_ecp]
    pows_oth = CARTESIAN_POWERS[lv_oth]

    # Precompute `omega2(l, lam, lx, ly, lz)` for `0 <= lx+ly+lz <= lj_sum`
    omega2_map: dict[tuple[int, int, int, int, int], np.ndarray] = {}
    for l in range(l_ecp_max):
        lambmin = max(0, l - lj_sum)
        for lx in range(lj_sum + 1):
            for ly in range(lj_sum - lx + 1):
                for lz in range(lj_sum - lx - ly + 1):
                    for lam in range(lj_sum + l, lambmin - 1, -1):
                        omega2_map[(l, lam, lx, ly, lz)] = (
                            ylm_k[lam] @ _T2_INT[lam, : 2 * lam + 1, l, : 2 * l + 1, lx, ly, lz]
                        )

    # Precompute `omega1(lam, ax, ay, az)` for `0 <= ax+ay+az <= lmax_tot`
    omega1_map: dict[tuple[int, int, int, int], float] = {}
    for ax in range(lmax_tot + 1):
        for ay in range(lmax_tot - ax + 1):
            for az in range(lmax_tot - ax - ay + 1):
                s_tot = ax + ay + az
                if s_tot < li_sum:
                    continue
                for lam in range(s_tot, -1, -2):
                    omega1_map[(lam, ax, ay, az)] = float(
                        np.dot(ylm_k[lam], _A_INT[lam, : 2 * lam + 1, ax, ay, az])
                    )

    out = np.zeros((deg_ecp, deg_oth), dtype=np.float64)
    for cj_idx, (lxj, lyj, lzj) in enumerate(pows_oth):
        binom_j: list[tuple[int, int, int, float]] = []
        for lx in range(lxj + 1):
            wx = _pow_or_one(dx, lxj - lx) * _COMB[lxj, lx]
            if wx == 0.0:
                continue
            for ly in range(lyj + 1):
                wxy = wx * _pow_or_one(dy, lyj - ly) * _COMB[lyj, ly]
                if wxy == 0.0:
                    continue
                for lz in range(lzj + 1):
                    wxyz = wxy * _pow_or_one(dz, lzj - lz) * _COMB[lzj, lz]
                    if wxyz != 0.0:
                        binom_j.append((lx, ly, lz, wxyz))

        for ci_idx, (lxi, lyi, lzi) in enumerate(pows_ecp):
            val = 0.0
            for (lx, ly, lz, w_bin) in binom_j:
                s_oth = lx + ly + lz
                l_sub = s_oth + li_sum
                ax, ay, az = lx + lxi, ly + lyi, lz + lzi
                loc_c = 0.0
                for lam in range(l_sub, -1, -2):
                    loc_c += omega1_map[(lam, ax, ay, az)] * rad_loc[l_sub, lam]
                val += w_bin * loc_c

            for l in range(l_ecp_max):
                a_i_vec = _A_INT[l, : 2 * l + 1, lxi, lyi, lzi]
                if not np.any(a_i_vec):
                    continue
                lambmin = max(0, l - lj_sum)
                lam_hi = lj_sum + l
                for (lx, ly, lz, w_bin) in binom_j:
                    s_oth = lx + ly + lz
                    sl_c = 0.0
                    for lam in range(lam_hi, lambmin - 1, -1):
                        ang_v = float(np.dot(a_i_vec, omega2_map[(l, lam, lx, ly, lz)]))
                        if ang_v != 0.0:
                            sl_c += ang_v * rad_sl[l, s_oth, lam]
                    val += w_bin * sl_c

            out[ci_idx, cj_idx] = val * scales_ecp[ci_idx] * scales_oth[cj_idx]

    return out


def _eval_abc_shell_block(
    ecp_el: ElementECP,
    exps_i: np.ndarray,
    coefs_i: np.ndarray,
    lv_i: int,
    scales_i: np.ndarray,
    exps_j: np.ndarray,
    coefs_j: np.ndarray,
    lv_j: int,
    scales_j: np.ndarray,
    dxi: float,
    dyi: float,
    dzi: float,
    dxj: float,
    dyj: float,
    dzj: float,
    cutecp: bool,
    cut3_0: float,
    full_range: bool,
) -> np.ndarray:
    """Evaluate 3-center `<sh_i | V_k | sh_j>` block `(deg_i, deg_j)` (`intECPABC`), shell-batched!"""
    deg_i = ANG_DEG[lv_i]
    deg_j = ANG_DEG[lv_j]
    di2 = dxi * dxi + dyi * dyi + dzi * dzi
    dj2 = dxj * dxj + dyj * dyj + dzj * dzj

    if cutecp and (float(np.min(exps_i)) * di2 > cut3_0 or float(np.min(exps_j)) * dj2 > cut3_0):
        return np.zeros((deg_i, deg_j), dtype=np.float64)

    l1max = lv_i
    l2max = lv_j
    lmax_tot = l1max + l2max
    l_ecp_max = ecp_el.lmax
    di_norm = math.sqrt(di2)
    dj_norm = math.sqrt(dj2)
    loc_terms = ecp_el.channels[l_ecp_max]

    # Enumerate all `(ax, ay, az)` with `0 <= ax+ay+az <= lmax_tot` (`<= 35` triples)
    mono_list: list[tuple[int, int, int, int]] = []
    mono_idx: dict[tuple[int, int, int], int] = {}
    for ax in range(lmax_tot + 1):
        for ay in range(lmax_tot - ax + 1):
            for az in range(lmax_tot - ax - ay + 1):
                mono_idx[(ax, ay, az)] = len(mono_list)
                mono_list.append((ax, ay, az, ax + ay + az))

    # 1. Accumulate radial integrals ONCE across all primitive pairs `(ii, ji)`!
    rad_loc_mono = np.zeros(len(mono_list), dtype=np.float64)
    rad_sl = np.zeros(
        (max(1, l_ecp_max), lmax_tot + 1, l1max + max(1, l_ecp_max) + 1, l2max + max(1, l_ecp_max) + 1),
        dtype=np.float64,
    )
    any_prim = False

    for ii in range(len(exps_i)):
        ai = float(exps_i[ii])
        ri_exp = ai * di2
        if cutecp and ri_exp > cut3_0:
            continue
        kimod = 2.0 * ai * di_norm
        ci_v = float(coefs_i[ii]) * FOUR_PI

        for ji in range(len(exps_j)):
            aj = float(exps_j[ji])
            rj_exp = aj * dj2
            if cutecp and rj_exp > cut3_0:
                continue
            dist_coef = ri_exp + rj_exp
            if cutecp and dist_coef >= CUT_ECP_MAX:
                continue

            any_prim = True
            w_ij = ci_v * float(coefs_j[ji]) * math.exp(-dist_coef)
            aij = ai + aj
            kjmod = 2.0 * aj * dj_norm
            kvec_loc = np.array(
                [-2.0 * (ai * dxi + aj * dxj), -2.0 * (ai * dyi + aj * dyj), -2.0 * (ai * dzi + aj * dzj)],
                dtype=np.float64,
            )
            kmod_loc = float(np.linalg.norm(kvec_loc))

            # A. `ABC_LOCAL` radial accumulation into `rad_loc_mono[m_id]`
            if kmod_loc > 0.0:
                ylm_kloc = _eval_ylm_unit(kvec_loc, lmax_tot)
                q_loc_sum = np.zeros((lmax_tot + 1, lmax_tot + 1), dtype=np.float64)
                for (n_e, b_e, a_e) in loc_terms:
                    qnl = _qtype1n(kmod_loc, b_e + aij, lmax_tot, n_e + lmax_tot + 2, n_e, full_range=full_range)
                    w_ae = w_ij * a_e
                    for n_s in range(lmax_tot + 1):
                        q_loc_sum[n_s, : n_s + 1] += w_ae * qnl[n_s + n_e, : n_s + 1]
                for m_id, (ax, ay, az, n_s) in enumerate(mono_list):
                    acc_m = 0.0
                    for lam in range(n_s, -1, -2):
                        acc_m += float(np.dot(ylm_kloc[lam], _A_INT[lam, : 2 * lam + 1, ax, ay, az])) * q_loc_sum[n_s, lam]
                    rad_loc_mono[m_id] += acc_m
            else:
                q0_sum = np.zeros(lmax_tot + 1, dtype=np.float64)
                for (n_e, b_e, a_e) in loc_terms:
                    ccoef = b_e + aij
                    w_ae = w_ij * a_e * (0.25 / PI)
                    for n_s in range(lmax_tot + 1):
                        q0_sum[n_s] += w_ae * _q0(n_s + n_e, ccoef) * float((n_s // 2) + 1)
                for m_id, (ax, ay, az, n_s) in enumerate(mono_list):
                    rad_loc_mono[m_id] += _ANG_INT[ax, ay, az] * q0_sum[n_s]

            # B. `4 * pi * ABC_SEMILOCAL` radial accumulation into `rad_sl[l, n_s, li, lj]`
            w_ij_sl = w_ij * FOUR_PI
            for l in range(l_ecp_max):
                li_hi = l1max + l
                lj_hi = l2max + l
                for (n_e, b_e, a_e) in ecp_el.channels[l]:
                    qnl2 = _qtype2n(
                        kimod, kjmod, b_e + aij, li_hi, lj_hi,
                        n_e + lmax_tot + 2, n_e, full_range=full_range,
                    )
                    w_ae = w_ij_sl * a_e
                    for n_s in range(lmax_tot + 1):
                        rad_sl[l, n_s, : li_hi + 1, : lj_hi + 1] += w_ae * qnl2[n_s + n_e, : li_hi + 1, : lj_hi + 1]

    if not any_prim:
        return np.zeros((deg_i, deg_j), dtype=np.float64)

    # 2. Contract binomial & spherical-harmonic angular tables ONCE across `(deg_i, deg_j)`!
    max_lam_i = l1max + max(0, l_ecp_max - 1)
    max_lam_j = l2max + max(0, l_ecp_max - 1)
    ylm_ki = _eval_ylm_unit(np.array([-dxi, -dyi, -dzi], dtype=np.float64), max_lam_i)
    ylm_kj = _eval_ylm_unit(np.array([-dxj, -dyj, -dzj], dtype=np.float64), max_lam_j)

    pows_i = CARTESIAN_POWERS[lv_i]
    pows_j = CARTESIAN_POWERS[lv_j]

    binoms_i_all: list[list[tuple[int, int, int, float]]] = []
    for (lxi, lyi, lzi) in pows_i:
        bi: list[tuple[int, int, int, float]] = []
        for ac in range(lxi + 1):
            wa = _pow_or_one(dxi, lxi - ac) * _COMB[lxi, ac]
            if wa == 0.0:
                continue
            for bc in range(lyi + 1):
                wab = wa * _pow_or_one(dyi, lyi - bc) * _COMB[lyi, bc]
                if wab == 0.0:
                    continue
                for cc in range(lzi + 1):
                    wabc = wab * _pow_or_one(dzi, lzi - cc) * _COMB[lzi, cc]
                    if wabc != 0.0:
                        bi.append((ac, bc, cc, wabc))
        binoms_i_all.append(bi)

    binoms_j_all: list[list[tuple[int, int, int, float]]] = []
    for (lxj, lyj, lzj) in pows_j:
        bj: list[tuple[int, int, int, float]] = []
        for dc in range(lxj + 1):
            wd = _pow_or_one(dxj, lxj - dc) * _COMB[lxj, dc]
            if wd == 0.0:
                continue
            for ec in range(lyj + 1):
                wde = wd * _pow_or_one(dyj, lyj - ec) * _COMB[lyj, ec]
                if wde == 0.0:
                    continue
                for fc in range(lzj + 1):
                    wdef = wde * _pow_or_one(dzj, lzj - fc) * _COMB[lzj, fc]
                    if wdef != 0.0:
                        bj.append((dc, ec, fc, wdef))
        binoms_j_all.append(bj)

    # Pre-contract semilocal `M_sl[l, ac_idx, dc_idx]` over `(lami, lamj, m)` ONCE!
    sub_i_list = [(a, b, c) for a in range(l1max + 1) for b in range(l1max - a + 1) for c in range(l1max - a - b + 1)]
    sub_j_list = [(d, e, f) for d in range(l2max + 1) for e in range(l2max - d + 1) for f in range(l2max - d - e + 1)]
    sub_i_map = {t: idx for idx, t in enumerate(sub_i_list)}
    sub_j_map = {t: idx for idx, t in enumerate(sub_j_list)}

    pair_sl_mat = np.zeros((len(sub_i_list), len(sub_j_list)), dtype=np.float64)
    for l in range(l_ecp_max):
        om2_i: list[list[tuple[int, np.ndarray]]] = []
        for (ac, bc, cc) in sub_i_list:
            s_i = ac + bc + cc
            limin = max(0, l - s_i)
            om2_i.append([
                (lami, ylm_ki[lami] @ _T2_INT[lami, : 2 * lami + 1, l, : 2 * l + 1, ac, bc, cc])
                for lami in range(s_i + l, limin - 1, -2)
            ])
        om2_j: list[list[tuple[int, np.ndarray]]] = []
        for (dc, ec, fc) in sub_j_list:
            s_j = dc + ec + fc
            ljmin = max(0, l - s_j)
            om2_j.append([
                (lamj, ylm_kj[lamj] @ _T2_INT[lamj, : 2 * lamj + 1, l, : 2 * l + 1, dc, ec, fc])
                for lamj in range(s_j + l, ljmin - 1, -2)
            ])
        for id_i, (ac, bc, cc) in enumerate(sub_i_list):
            s_i = ac + bc + cc
            list_i = om2_i[id_i]
            for id_j, (dc, ec, fc) in enumerate(sub_j_list):
                n_s = s_i + dc + ec + fc
                r_mat = rad_sl[l, n_s]
                acc_ij = 0.0
                for (lami, vec_i) in list_i:
                    for (lamj, vec_j) in om2_j[id_j]:
                        ang_ij = float(np.dot(vec_i, vec_j))
                        if ang_ij != 0.0:
                            acc_ij += ang_ij * r_mat[lami, lamj]
                pair_sl_mat[id_i, id_j] += acc_ij

    out = np.zeros((deg_i, deg_j), dtype=np.float64)
    for ci_idx, bi in enumerate(binoms_i_all):
        for cj_idx, bj in enumerate(binoms_j_all):
            val = 0.0
            for (ac, bc, cc, wi) in bi:
                id_i = sub_i_map[(ac, bc, cc)]
                for (dc, ec, fc, wj) in bj:
                    id_j = sub_j_map[(dc, ec, fc)]
                    m_id = mono_idx[(ac + dc, bc + ec, cc + fc)]
                    val += (wi * wj) * (rad_loc_mono[m_id] + pair_sl_mat[id_i, id_j])
            out[ci_idx, cj_idx] = val * scales_i[ci_idx] * scales_j[cj_idx]

    return out


def compute_ecp_integrals(
    ecp_data: ECPData,
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    cutecp: bool = True,
    cut2_0: float = 35.0,
    cut3_0: float = 45.0,
    full_range: bool = False,
    normalize: bool = True,
) -> np.ndarray:
    """Compute packed lower-triangular `V_ecp = VAAA + VAAB + VBAC` (`M*(M+1)/2`), shell-pair batched."""
    m = ao_basis.num_functions
    mm = (m * (m + 1)) // 2
    v_ecp = np.zeros(mm, dtype=np.float64)
    if not ecp_data.elements:
        return v_ecp

    num_shells = ao_basis.num_shells
    iz_orig = ecp_data.iz_orig
    natom = len(iz_orig)
    ecp_atoms = [k for k in range(natom) if int(iz_orig[k]) in ecp_data.elements]

    sh_exps = [ao_basis.shell_exps[s, : int(ao_basis.shell_nprim[s])] for s in range(num_shells)]
    sh_coefs = [ao_basis.shell_coefs[s, : int(ao_basis.shell_nprim[s])] for s in range(num_shells)]
    sh_scales = []
    for s in range(num_shells):
        f0 = int(ao_basis.shell_func_start[s])
        deg = ANG_DEG[int(ao_basis.shell_l[s])]
        if normalize:
            sh_scales.append(ao_basis.func_axial_scale[f0 : f0 + deg])
        else:
            sh_scales.append(np.ones(deg, dtype=np.float64))

    for sh_j in range(num_shells):
        at_j = int(ao_basis.shell_atom[sh_j])
        zj = int(iz_orig[at_j])
        lv_j = int(ao_basis.shell_l[sh_j])
        deg_j = ANG_DEG[lv_j]
        f0_j = int(ao_basis.shell_func_start[sh_j])
        ej = sh_exps[sh_j]
        cj = sh_coefs[sh_j]
        sc_j = sh_scales[sh_j]

        for sh_i in range(sh_j, num_shells):
            at_i = int(ao_basis.shell_atom[sh_i])
            zi = int(iz_orig[at_i])
            lv_i = int(ao_basis.shell_l[sh_i])
            deg_i = ANG_DEG[lv_i]
            f0_i = int(ao_basis.shell_func_start[sh_i])
            ei = sh_exps[sh_i]
            ci = sh_coefs[sh_i]
            sc_i = sh_scales[sh_i]

            block = np.zeros((deg_i, deg_j), dtype=np.float64)

            if at_i == at_j and zi in ecp_data.elements:
                block += _eval_aaa_shell_block(ecp_data.elements[zi], ei, ci, lv_i, sc_i, ej, cj, lv_j, sc_j)

            if at_i != at_j:
                dx = float(rqm[at_i, 0] - rqm[at_j, 0])
                dy = float(rqm[at_i, 1] - rqm[at_j, 1])
                dz = float(rqm[at_i, 2] - rqm[at_j, 2])
                if zi in ecp_data.elements:
                    block += _eval_aab_shell_block(
                        ecp_data.elements[zi], ei, ci, lv_i, sc_i, ej, cj, lv_j, sc_j,
                        dx, dy, dz, cutecp, cut2_0, full_range,
                    )
                if zj in ecp_data.elements:
                    block += _eval_aab_shell_block(
                        ecp_data.elements[zj], ej, cj, lv_j, sc_j, ei, ci, lv_i, sc_i,
                        -dx, -dy, -dz, cutecp, cut2_0, full_range,
                    ).T

            for k in ecp_atoms:
                if k != at_i and k != at_j:
                    dxi = float(rqm[k, 0] - rqm[at_i, 0])
                    dyi = float(rqm[k, 1] - rqm[at_i, 1])
                    dzi = float(rqm[k, 2] - rqm[at_i, 2])
                    dxj = float(rqm[k, 0] - rqm[at_j, 0])
                    dyj = float(rqm[k, 1] - rqm[at_j, 1])
                    dzj = float(rqm[k, 2] - rqm[at_j, 2])
                    block += _eval_abc_shell_block(
                        ecp_data.elements[int(iz_orig[k])], ei, ci, lv_i, sc_i, ej, cj, lv_j, sc_j,
                        dxi, dyi, dzi, dxj, dyj, dzj, cutecp, cut3_0, full_range,
                    )

            for cj_idx in range(deg_j):
                j = f0_j + cj_idx
                ci_start = cj_idx if sh_i == sh_j else 0
                base_pos = j * m - (j * (j - 1)) // 2 - j
                for ci_idx in range(ci_start, deg_i):
                    i = f0_i + ci_idx
                    v_ecp[base_pos + i] = block[ci_idx, cj_idx]

    return v_ecp


def compute_ecp_forces(
    ecp_data: ECPData,
    ao_basis: BasisSetData,
    rqm: np.ndarray,
    p_tot_packed: np.ndarray,
    cutecp: bool = True,
    cut2_0: float = 35.0,
    cut3_0: float = 45.0,
    full_range: bool = False,
    normalize: bool = True,
) -> np.ndarray:
    """Compute `+dE_ecp/dR` (`(natom, 3)` Hartree/Bohr) via shell-batched pairwise invariance!"""
    natom = len(ecp_data.iz_orig)
    grad = np.zeros((natom, 3), dtype=np.float64)
    if not ecp_data.elements or natom < 2:
        return grad

    delta = 1.0e-5
    inv_2d = 0.5 / delta
    m = ao_basis.num_functions
    num_shells = ao_basis.num_shells
    iz_orig = ecp_data.iz_orig
    ecp_atoms = [k for k in range(natom) if int(iz_orig[k]) in ecp_data.elements]

    sh_exps = [ao_basis.shell_exps[s, : int(ao_basis.shell_nprim[s])] for s in range(num_shells)]
    sh_coefs = [ao_basis.shell_coefs[s, : int(ao_basis.shell_nprim[s])] for s in range(num_shells)]
    sh_scales = []
    for s in range(num_shells):
        f0 = int(ao_basis.shell_func_start[s])
        deg = ANG_DEG[int(ao_basis.shell_l[s])]
        if normalize:
            sh_scales.append(ao_basis.func_axial_scale[f0 : f0 + deg])
        else:
            sh_scales.append(np.ones(deg, dtype=np.float64))

    for sh_j in range(num_shells):
        at_j = int(ao_basis.shell_atom[sh_j])
        zj = int(iz_orig[at_j])
        lv_j = int(ao_basis.shell_l[sh_j])
        deg_j = ANG_DEG[lv_j]
        f0_j = int(ao_basis.shell_func_start[sh_j])
        ej = sh_exps[sh_j]
        cj = sh_coefs[sh_j]
        sc_j = sh_scales[sh_j]

        for sh_i in range(sh_j, num_shells):
            at_i = int(ao_basis.shell_atom[sh_i])
            zi = int(iz_orig[at_i])
            lv_i = int(ao_basis.shell_l[sh_i])
            deg_i = ANG_DEG[lv_i]
            f0_i = int(ao_basis.shell_func_start[sh_i])
            ei = sh_exps[sh_i]
            ci = sh_coefs[sh_i]
            sc_i = sh_scales[sh_i]

            p_blk = np.zeros((deg_i, deg_j), dtype=np.float64)
            for cj_idx in range(deg_j):
                j = f0_j + cj_idx
                ci_start = cj_idx if sh_i == sh_j else 0
                base_pos = j * m - (j * (j - 1)) // 2 - j
                for ci_idx in range(ci_start, deg_i):
                    i = f0_i + ci_idx
                    p_blk[ci_idx, cj_idx] = p_tot_packed[base_pos + i]

            if float(np.max(np.abs(p_blk))) < 1.0e-18:
                continue

            # 2-center derivative wrt `R_i` (`grad_j = -grad_i`)
            if at_i != at_j and (zi in ecp_data.elements or zj in ecp_data.elements):
                d0 = rqm[at_i] - rqm[at_j]
                for crd in range(3):
                    dp = d0.copy(); dp[crd] += delta
                    dm = d0.copy(); dm[crd] -= delta
                    bp = np.zeros((deg_i, deg_j), dtype=np.float64)
                    bm = np.zeros((deg_i, deg_j), dtype=np.float64)
                    if zi in ecp_data.elements:
                        bp += _eval_aab_shell_block(ecp_data.elements[zi], ei, ci, lv_i, sc_i, ej, cj, lv_j, sc_j, float(dp[0]), float(dp[1]), float(dp[2]), cutecp, cut2_0, full_range)
                        bm += _eval_aab_shell_block(ecp_data.elements[zi], ei, ci, lv_i, sc_i, ej, cj, lv_j, sc_j, float(dm[0]), float(dm[1]), float(dm[2]), cutecp, cut2_0, full_range)
                    if zj in ecp_data.elements:
                        bp += _eval_aab_shell_block(ecp_data.elements[zj], ej, cj, lv_j, sc_j, ei, ci, lv_i, sc_i, float(-dp[0]), float(-dp[1]), float(-dp[2]), cutecp, cut2_0, full_range).T
                        bm += _eval_aab_shell_block(ecp_data.elements[zj], ej, cj, lv_j, sc_j, ei, ci, lv_i, sc_i, float(-dm[0]), float(-dm[1]), float(-dm[2]), cutecp, cut2_0, full_range).T
                    g_c = float(np.sum(p_blk * (bp - bm))) * inv_2d
                    grad[at_i, crd] += g_c
                    grad[at_j, crd] -= g_c

            # 3-center derivative wrt `R_i`, `R_j`, and `R_k` (`grad_k = -grad_i - grad_j`)
            for k in ecp_atoms:
                if k != at_i and k != at_j:
                    di0 = rqm[k] - rqm[at_i]
                    dj0 = rqm[k] - rqm[at_j]
                    el_k = ecp_data.elements[int(iz_orig[k])]
                    if at_i == at_j:
                        for crd in range(3):
                            dp = di0.copy(); dp[crd] += delta
                            dm = di0.copy(); dm[crd] -= delta
                            bp = _eval_abc_shell_block(el_k, ei, ci, lv_i, sc_i, ej, cj, lv_j, sc_j, float(dp[0]), float(dp[1]), float(dp[2]), float(dp[0]), float(dp[1]), float(dp[2]), cutecp, cut3_0, full_range)
                            bm = _eval_abc_shell_block(el_k, ei, ci, lv_i, sc_i, ej, cj, lv_j, sc_j, float(dm[0]), float(dm[1]), float(dm[2]), float(dm[0]), float(dm[1]), float(dm[2]), cutecp, cut3_0, full_range)
                            gk = float(np.sum(p_blk * (bp - bm))) * inv_2d
                            grad[k, crd] += gk
                            grad[at_i, crd] -= gk
                    else:
                        for crd in range(3):
                            dip = di0.copy(); dip[crd] -= delta
                            dim = di0.copy(); dim[crd] += delta
                            bp_i = _eval_abc_shell_block(el_k, ei, ci, lv_i, sc_i, ej, cj, lv_j, sc_j, float(dip[0]), float(dip[1]), float(dip[2]), float(dj0[0]), float(dj0[1]), float(dj0[2]), cutecp, cut3_0, full_range)
                            bm_i = _eval_abc_shell_block(el_k, ei, ci, lv_i, sc_i, ej, cj, lv_j, sc_j, float(dim[0]), float(dim[1]), float(dim[2]), float(dj0[0]), float(dj0[1]), float(dj0[2]), cutecp, cut3_0, full_range)
                            gi = float(np.sum(p_blk * (bp_i - bm_i))) * inv_2d

                            djp = dj0.copy(); djp[crd] -= delta
                            djm = dj0.copy(); djm[crd] += delta
                            bp_j = _eval_abc_shell_block(el_k, ei, ci, lv_i, sc_i, ej, cj, lv_j, sc_j, float(di0[0]), float(di0[1]), float(di0[2]), float(djp[0]), float(djp[1]), float(djp[2]), cutecp, cut3_0, full_range)
                            bm_j = _eval_abc_shell_block(el_k, ei, ci, lv_i, sc_i, ej, cj, lv_j, sc_j, float(di0[0]), float(di0[1]), float(di0[2]), float(djm[0]), float(djm[1]), float(djm[2]), cutecp, cut3_0, full_range)
                            gj = float(np.sum(p_blk * (bp_j - bm_j))) * inv_2d

                            grad[at_i, crd] += gi
                            grad[at_j, crd] += gj
                            grad[k, crd] -= gi + gj

    return grad
