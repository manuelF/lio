"""Pure LDA, GGA (PBE), and range-separated hybrid (ITYH / wPBE) XC functional kernels.

Implements exact White-Bird / Perdew Euler-Lagrange GGA potential evaluation
(``pbe_closed_pointwise``, ``pbe_open_pointwise``, ``gcorc``), Hessian-free
integration-by-parts (IBP) GGA kernels, and exact FP64 energy-density
differentiation for analytical grid forces.
"""

from __future__ import annotations

from functools import lru_cache, partial
import math

import jax
import jax.numpy as jnp

__all__ = [
    "gcorc",
    "get_pbe_ibp_fn",
    "get_pbe_pointwise_fn",
    "ityh_sr_factor",
    "pbe_closed_exc_and_jgp_grad",
    "pbe_closed_pointwise",
    "pbe_closed_scalars",
    "pbe_open_exc_and_jgp_grad",
    "pbe_open_pointwise",
    "pbe_open_scalars",
    "sr_wpbe_x_density_closed_fp64",
]


def ityh_sr_factor(a: jax.Array) -> jax.Array:
    """Exact Gill-Adamson-Pople / Iikura-Tsuneda-Yanai-Hirao short-range exchange factor `B(a)` (FP64).

    Smooth and accurate to `<1e-11` for all `a >= 0` using exact asymptotic series for `a < 1e-6`
    and `a > 3.5` (eliminating `4 a^3` cancellation in low-density tails).
    """
    a64 = jnp.asarray(a, dtype=jnp.float64)
    small = a64 < 1e-6
    large = a64 > 3.5
    a_mid = jnp.where(small | large, 1.0, a64)
    u_mid = 0.25 / (a_mid * a_mid)
    b_mid = 1.0 - (8.0 / 3.0) * a_mid * (
        math.sqrt(math.pi) * jax.scipy.special.erf(0.5 / a_mid)
        + (2.0 * a_mid - 4.0 * a_mid * a_mid * a_mid) * jnp.exp(-u_mid)
        - 3.0 * a_mid
        + 4.0 * a_mid * a_mid * a_mid
    )
    a_hi = jnp.where(large, a64, 4.0)
    u_hi = 0.25 / (a_hi * a_hi)
    # Exact Taylor series in u = 1/(4 a^2): c_k = (-1)^k * (-8/(3 k!(2k+1)) + 4/(3 (k+1)!) + 2/(3 (k+2)!))
    b_hi = u_hi * (
        (1.0 / 9.0)
        + u_hi * (
            (-1.0 / 60.0)
            + u_hi * (
                (1.0 / 420.0)
                + u_hi * (
                    (-1.0 / 3240.0)
                    + u_hi * ((1.0 / 27720.0) + u_hi * (-1.0 / 262080.0))
                )
            )
        )
    )
    b_lo = 1.0 - (8.0 * math.sqrt(math.pi) / 3.0) * a64 + 8.0 * a64 * a64
    return jnp.where(small, b_lo, jnp.where(large, b_hi, b_mid))


def sr_wpbe_x_density_closed_fp64(rho: jax.Array, gamma: jax.Array, omega: float) -> jax.Array:
    """Exact closed-shell short-range ITYH-wPBE exchange energy density `f_x^{sr}(rho, gamma; omega)` (FP64)."""
    pi32_pbe = 29.608813203268075856503472999628
    ax = -0.738558766382022405884230032680836
    uk = 0.804
    ul = 0.273028573090195

    rho13 = jnp.cbrt(rho)
    fk = math.cbrt(pi32_pbe) * rho13
    s2 = gamma / (4.0 * fk * fk * rho * rho)
    fx_pbe = 1.0 + uk - uk / (1.0 + ul * s2)
    a_gga = (0.5 * float(omega)) * jnp.sqrt(fx_pbe) / fk
    return (ax * rho * rho13) * fx_pbe * ityh_sr_factor(a_gga)


def _sr_wpbe_wb_closed_exchange(
    rho: jax.Array,
    gx: jax.Array,
    gy: jax.Array,
    gz: jax.Array,
    hxx: jax.Array,
    hyy: jax.Array,
    hzz: jax.Array,
    hxy: jax.Array,
    hxz: jax.Array,
    hyz: jax.Array,
    omega: float,
    ex_mask: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact White-Bird `(ex_per_part, v_x)` for closed-shell short-range ITYH-wPBE in FP64."""
    out_dt = rho.dtype
    rho64 = jnp.where(ex_mask, rho.astype(jnp.float64), jnp.ones_like(rho, dtype=jnp.float64))
    gx64, gy64, gz64 = gx.astype(jnp.float64), gy.astype(jnp.float64), gz.astype(jnp.float64)
    hxx64, hyy64, hzz64 = hxx.astype(jnp.float64), hyy.astype(jnp.float64), hzz.astype(jnp.float64)
    hxy64, hxz64, hyz64 = hxy.astype(jnp.float64), hxz.astype(jnp.float64), hyz.astype(jnp.float64)
    gam64 = jnp.where(ex_mask, gx64 * gx64 + gy64 * gy64 + gz64 * gz64, jnp.zeros_like(rho64))
    rlap64 = jnp.where(ex_mask, hxx64 + hyy64 + hzz64, jnp.zeros_like(rho64))
    ghg64 = jnp.where(
        ex_mask,
        gx64 * gx64 * hxx64 + gy64 * gy64 * hyy64 + gz64 * gz64 * hzz64
        + 2.0 * (gx64 * gy64 * hxy64 + gx64 * gz64 * hxz64 + gy64 * gz64 * hyz64),
        jnp.zeros_like(rho64),
    )

    def _fx(r_s, g_s):
        return sr_wpbe_x_density_closed_fp64(r_s, g_s, omega)

    f_r = jax.grad(_fx, argnums=0)
    f_g = jax.grad(_fx, argnums=1)
    f_gr = jax.grad(f_g, argnums=0)
    f_gg = jax.grad(f_g, argnums=1)

    def _pt(r_s, g_s, lap_s, gg_s):
        ex_pp = _fx(r_s, g_s) / r_s
        vx = f_r(r_s, g_s) - 2.0 * f_g(r_s, g_s) * lap_s - 2.0 * f_gr(r_s, g_s) * g_s - 4.0 * f_gg(r_s, g_s) * gg_s
        return ex_pp, vx

    ex_sr, vx_sr = jax.vmap(_pt)(rho64, gam64, rlap64, ghg64)
    ex_sr = jnp.where(ex_mask & jnp.isfinite(ex_sr), ex_sr, 0.0).astype(out_dt)
    vx_sr = jnp.where(ex_mask & jnp.isfinite(vx_sr), vx_sr, 0.0).astype(out_dt)
    return ex_sr, vx_sr


# ---------------------------------------------------------------------------
# White-Bird / Perdew PBE (`IExch = 9`) Functional (`g2g/pointxc/`)
# ---------------------------------------------------------------------------

def gcorc(rtrs: jax.Array, a0: float, a1: float, b1: float, b2: float, b3: float, b4: float) -> tuple[jax.Array, jax.Array]:
    dtype = rtrs.dtype
    c_a0 = jnp.asarray(a0, dtype=dtype)
    c_a1 = jnp.asarray(a1, dtype=dtype)
    c_b1 = jnp.asarray(b1, dtype=dtype)
    c_b2 = jnp.asarray(b2, dtype=dtype)
    c_b3 = jnp.asarray(b3, dtype=dtype)
    c_b4 = jnp.asarray(b4, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)

    q0 = -two * c_a0 * (one + c_a1 * rtrs * rtrs)
    q1 = two * c_a0 * rtrs * (c_b1 + rtrs * (c_b2 + rtrs * (c_b3 + c_b4 * rtrs)))
    q2 = jnp.log(one + one / q1)
    gg = q0 * q2
    q3 = c_a0 * (c_b1 / rtrs + two * c_b2 + rtrs * (three * c_b3 + four * c_b4 * rtrs))
    grrs = -two * c_a0 * c_a1 * q2 - q0 * q3 / (q1 * (one + q1))
    return gg, grrs


def pbe_closed_scalars(
    rho: jax.Array,
    gx: jax.Array,
    gy: jax.Array,
    gz: jax.Array,
    hxx: jax.Array,
    hyy: jax.Array,
    hzz: jax.Array,
    hxy: jax.Array,
    hxz: jax.Array,
    hyz: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Zero-stack `pbeCS.h` + `calc_ggaCS.h` returning `(exc_per_part, v_xc)`."""
    dtype = rho.dtype
    is_f32 = dtype == jnp.float32
    rho_min = jnp.asarray(1e-12 if is_f32 else 1e-18, dtype=dtype)
    min_prec = jnp.asarray(1.17549435e-38 if is_f32 else 2.2250738585072014e-308, dtype=dtype)

    active = rho >= rho_min
    rho_s = jnp.where(active, rho, jnp.ones_like(rho))

    grad2 = jnp.maximum(gx * gx + gy * gy + gz * gz, min_prec)
    agrad = jnp.sqrt(grad2)
    delgrad = (
        gx * gx * hxx + gy * gy * hyy + gz * gz * hzz
        + 2.0 * (gx * gy * hxy + gx * gz * hxz + gy * gz * hyz)
    ) / agrad
    rlap = hxx + hyy + hzz

    pi32_pbe = jnp.asarray(29.608813203268075856503472999628, dtype=dtype)
    ax = jnp.asarray(-0.738558766382022405884230032680836, dtype=dtype)
    um = jnp.asarray(0.2195149727645171, dtype=dtype)
    uk = jnp.asarray(0.804, dtype=dtype)
    ul = jnp.asarray(0.273028573090195, dtype=dtype)
    gammainv = jnp.asarray(32.1639684429148, dtype=dtype)
    beta = jnp.asarray(0.06672455060314922, dtype=dtype)
    delta = jnp.asarray(2.14612633996736, dtype=dtype)
    m_pi = jnp.asarray(math.pi, dtype=dtype)

    rho2 = rho_s * rho_s
    rho13 = jnp.cbrt(rho_s)
    fk = jnp.cbrt(pi32_pbe) * rho13
    twofk = 2.0 * fk
    twofk2 = twofk * twofk
    twofk3 = twofk * twofk2

    s = agrad / (twofk * rho_s)
    s2 = s * s
    s3 = s * s2
    exlda = ax * rho13
    p0 = 1.0 + ul * s2
    fxpbe = 1.0 + uk - uk / p0
    expbe_raw = exlda * fxpbe

    v = rlap / (twofk2 * rho_s)
    u = delgrad / (twofk3 * rho2)
    fs = 2.0 * um / (p0 * p0)
    fss = (-4.0 * ul * s * fs) / p0
    vxpbe_raw = exlda * ((4.0 / 3.0) * fxpbe - (u - (4.0 / 3.0) * s3) * fss - v * fs)

    ex_mask = active & ((rho * rho) > rho_min)
    expbe = jnp.where(ex_mask, expbe_raw, jnp.zeros_like(rho))
    vxpbe = jnp.where(ex_mask, vxpbe_raw, jnp.zeros_like(rho))
    if hf_alpha > 0.0 or hf_beta > 0.0:
        c_full = jnp.asarray(1.0 - hf_alpha - hf_beta, dtype=dtype)
        expbe = c_full * expbe
        vxpbe = c_full * vxpbe
        if hf_beta > 0.0 and omega_rs > 0.0:
            ex_sr, vx_sr = _sr_wpbe_wb_closed_exchange(
                rho, gx, gy, gz, hxx, hyy, hzz, hxy, hxz, hyz, omega_rs, ex_mask
            )
            cb = jnp.asarray(hf_beta, dtype=dtype)
            expbe = expbe + cb * ex_sr
            vxpbe = vxpbe + cb * vx_sr

    ec_mask = active & (rho >= (rho_min * jnp.asarray(1e6, dtype=dtype)))
    rho_c = jnp.where(ec_mask, rho, jnp.ones_like(rho))
    rho_c2 = rho_c * rho_c
    fk_c = jnp.cbrt(pi32_pbe) * jnp.cbrt(rho_c)
    rs = jnp.cbrt(3.0 / (4.0 * m_pi * rho_c))
    rtrs = jnp.sqrt(rs)
    sk = jnp.sqrt(4.0 * fk_c / m_pi)
    twoks = 2.0 * sk
    twoks2 = twoks * twoks
    twoks3 = twoks2 * twoks

    t = agrad / (twoks * rho_c)
    t2 = t * t
    t4 = t2 * t2
    t6 = t4 * t2
    uu = delgrad / (rho_c2 * twoks3)
    vv = rlap / (rho_c * twoks2)

    eclda, ecrs = gcorc(rtrs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    vclda = eclda - rs * (1.0 / 3.0) * ecrs

    pon = jnp.clip(-eclda * gammainv, jnp.asarray(1e-20, dtype=dtype), jnp.asarray(80.0, dtype=dtype))
    b = delta / (jnp.exp(pon) - 1.0)
    b2 = b * b
    q4 = 1.0 + b * t2
    q5 = 1.0 + b * t2 + b2 * t4
    h = (beta / delta) * jnp.log(1.0 + delta * q4 * t2 / q5)
    ecpbe_raw = eclda + h

    rsthrd = rs / 3.0
    fac = delta / b + 1.0
    bec = b2 * fac / beta
    q8 = (q5 + delta * q4 * t2) * q5
    q9 = 1.0 + 2.0 * b * t2
    hb = -beta * b * (t6 / q8) * (2.0 + b * t2)
    hrs = -rsthrd * hb * bec * ecrs
    fact0 = 2.0 * delta - 6.0 * b
    fact1 = q5 * q9 + q4 * q9 * q9
    hbt = 2.0 * beta * t4 * ((q4 * q5 * fact0 - delta * fact1) / q8) / q8
    hrst = rsthrd * t2 * hbt * bec * ecrs
    ht = 2.0 * beta * (q9 / q8)
    fact2 = q4 * q5 + b * t2 * (q4 * q9 + q5)
    fact3 = 2.0 * b * q5 * q9 + delta * fact2
    htt = 4.0 * beta * t * (2.0 * b / q8 - ((q9 / q8) * fact3) / q8)
    comm = h + hrs + hrst + t2 * ht / 6.0 + 7.0 * t2 * t * htt / 6.0 - uu * htt - vv * ht
    vcpbe_raw = vclda + comm

    ecpbe = jnp.where(ec_mask, ecpbe_raw, jnp.zeros_like(rho))
    vcpbe = jnp.where(ec_mask, vcpbe_raw, jnp.zeros_like(rho))
    return expbe + ecpbe, vxpbe + vcpbe


def pbe_closed_pointwise(
    rho: jax.Array,
    grad: jax.Array,
    hess1: jax.Array,
    hess2: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Exact `pbeCS.h` + `calc_ggaCS.h` (plus optional range-separated ITYH-wPBE) returning `(exc_per_part, v_xc)`."""
    return pbe_closed_scalars(
        rho,
        grad[..., 0], grad[..., 1], grad[..., 2],
        hess1[..., 0], hess1[..., 1], hess1[..., 2],
        hess2[..., 0], hess2[..., 1], hess2[..., 2],
        omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
    )


def _pbe_exch_spin_channel(twodens: jax.Array, dgrad_s: jax.Array, delgrad_s: jax.Array, rlap_s: jax.Array, rho_min: jax.Array) -> tuple[jax.Array, jax.Array]:
    dtype = twodens.dtype
    pi32_pbe = jnp.asarray(29.608813203268075856503472999628, dtype=dtype)
    ax = jnp.asarray(-0.738558766382022405884230032680836, dtype=dtype)
    um = jnp.asarray(0.2195149727645171, dtype=dtype)
    uk = jnp.asarray(0.804, dtype=dtype)
    ul = jnp.asarray(0.273028573090195, dtype=dtype)

    mask = twodens > rho_min
    td = jnp.where(mask, twodens, jnp.ones_like(twodens))
    td2 = td * td
    rho13 = jnp.cbrt(td)
    fk = jnp.cbrt(pi32_pbe) * rho13
    twofk = 2.0 * fk
    twofk2 = twofk * twofk
    twofk3 = twofk * twofk2

    s = (2.0 * dgrad_s) / (td * twofk)
    v = (2.0 * rlap_s) / (td * twofk2)
    u = (4.0 * delgrad_s) / (td2 * twofk3)

    s2 = s * s
    s3 = s * s2
    exunif = ax * rho13
    p0 = 1.0 + ul * s2
    fxpbe = 1.0 + uk - uk / p0
    ex = exunif * fxpbe

    fs = 2.0 * um / (p0 * p0)
    fss = (-4.0 * ul * s * fs) / p0
    vx = exunif * ((4.0 / 3.0) * fxpbe - (u - (4.0 / 3.0) * s3) * fss - v * fs)
    return jnp.where(mask, ex, jnp.zeros_like(twodens)), jnp.where(mask, vx, jnp.zeros_like(twodens))


def _invariants_from_scalar_grad_hess(
    gx: jax.Array,
    gy: jax.Array,
    gz: jax.Array,
    hxx: jax.Array,
    hyy: jax.Array,
    hzz: jax.Array,
    hxy: jax.Array,
    hxz: jax.Array,
    hyz: jax.Array,
    min_prec: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    grad2 = gx * gx + gy * gy + gz * gz
    pos_grad = grad2 > min_prec
    safe_grad2 = jnp.where(pos_grad, grad2, jnp.ones_like(grad2))
    safe_dgrad = jnp.sqrt(safe_grad2)
    dgrad = jnp.where(pos_grad, safe_dgrad, jnp.zeros_like(grad2))
    num = (
        gx * gx * hxx + gy * gy * hyy + gz * gz * hzz
        + 2.0 * (gx * gy * hxy + gx * gz * hxz + gy * gz * hyz)
    )
    delgrad = jnp.where(pos_grad, num / safe_dgrad, jnp.zeros_like(dgrad))
    rlap = hxx + hyy + hzz
    return dgrad, delgrad, rlap


def pbe_open_scalars(
    dens_a: jax.Array,
    gxa: jax.Array,
    gya: jax.Array,
    gza: jax.Array,
    hxxa: jax.Array,
    hyya: jax.Array,
    hzza: jax.Array,
    hxya: jax.Array,
    hxza: jax.Array,
    hyza: jax.Array,
    dens_b: jax.Array,
    gxb: jax.Array,
    gyb: jax.Array,
    gzb: jax.Array,
    hxxb: jax.Array,
    hyyb: jax.Array,
    hzzb: jax.Array,
    hxyb: jax.Array,
    hxzb: jax.Array,
    hyzb: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Zero-stack `calc_ggaOS.h` + `pbeOS_main.h` + `pbeOS_exch.h` + `pbeOS_corr.h`."""
    dtype = dens_a.dtype
    is_f32 = dtype == jnp.float32
    rho_min = jnp.asarray(1e-12 if is_f32 else 1e-18, dtype=dtype)
    min_prec = jnp.asarray(1.17549435e-38 if is_f32 else 2.2250738585072014e-308, dtype=dtype)

    da = jnp.maximum(dens_a, jnp.zeros_like(dens_a))
    db = jnp.maximum(dens_b, jnp.zeros_like(dens_b))
    active = (dens_a > rho_min) | (dens_b > rho_min)

    dgrad_a, delgrad_a, rlap_a = _invariants_from_scalar_grad_hess(
        gxa, gya, gza, hxxa, hyya, hzza, hxya, hxza, hyza, min_prec
    )
    dgrad_b, delgrad_b, rlap_b = _invariants_from_scalar_grad_hess(
        gxb, gyb, gzb, hxxb, hyyb, hzzb, hxyb, hxzb, hyzb, min_prec
    )
    dgrad_t, delgrad_t, _ = _invariants_from_scalar_grad_hess(
        gxa + gxb, gya + gyb, gza + gzb,
        hxxa + hxxb, hyya + hyyb, hzza + hzzb,
        hxya + hxyb, hxza + hxzb, hyza + hyzb,
        min_prec,
    )

    expbe_a, vxpbe_a = _pbe_exch_spin_channel(2.0 * da, dgrad_a, delgrad_a, rlap_a, rho_min)
    expbe_b, vxpbe_b = _pbe_exch_spin_channel(2.0 * db, dgrad_b, delgrad_b, rlap_b, rho_min)
    if hf_alpha > 0.0 or hf_beta > 0.0:
        c_full = jnp.asarray(1.0 - hf_alpha - hf_beta, dtype=dtype)
        expbe_a, vxpbe_a = c_full * expbe_a, c_full * vxpbe_a
        expbe_b, vxpbe_b = c_full * expbe_b, c_full * vxpbe_b
        if hf_beta > 0.0 and omega_rs > 0.0:
            cb = jnp.asarray(hf_beta, dtype=dtype)
            ex_sra, vx_sra = _sr_wpbe_wb_closed_exchange(
                2.0 * da, 2.0 * gxa, 2.0 * gya, 2.0 * gza,
                2.0 * hxxa, 2.0 * hyya, 2.0 * hzza, 2.0 * hxya, 2.0 * hxza, 2.0 * hyza,
                omega_rs, (2.0 * da) > rho_min,
            )
            ex_srb, vx_srb = _sr_wpbe_wb_closed_exchange(
                2.0 * db, 2.0 * gxb, 2.0 * gyb, 2.0 * gzb,
                2.0 * hxxb, 2.0 * hyyb, 2.0 * hzzb, 2.0 * hxyb, 2.0 * hxzb, 2.0 * hyzb,
                omega_rs, (2.0 * db) > rho_min,
            )
            expbe_a, vxpbe_a = expbe_a + cb * ex_sra, vxpbe_a + cb * vx_sra
            expbe_b, vxpbe_b = expbe_b + cb * ex_srb, vxpbe_b + cb * vx_srb

    rho = da + db
    rho_safe = jnp.where(active, jnp.maximum(rho, rho_min * 0.5), jnp.ones_like(rho))
    expbe = jnp.where(active, expbe_a * (da / rho_safe) + expbe_b * (db / rho_safe), jnp.zeros_like(rho))
    vxpbe_a = jnp.where(active, vxpbe_a, jnp.zeros_like(rho))
    vxpbe_b = jnp.where(active, vxpbe_b, jnp.zeros_like(rho))

    ec_mask = active & (rho >= (rho_min * jnp.asarray(1e5, dtype=dtype)))
    da_c = jnp.where(ec_mask, da, jnp.asarray(0.5, dtype=dtype))
    db_c = jnp.where(ec_mask, db, jnp.asarray(0.5, dtype=dtype))
    rho_c = da_c + db_c

    m_pi = jnp.asarray(math.pi, dtype=dtype)
    pi32_pbe = jnp.asarray(29.608813203268075856503472999628, dtype=dtype)
    gamma_c = jnp.asarray(0.03109069086965489503494086371273, dtype=dtype)
    beta_c = jnp.asarray(0.06672455060314922, dtype=dtype)
    delta_c = jnp.asarray(0.06672455060314922 / 0.03109069086965489503494086371273, dtype=dtype)
    eta_c = jnp.asarray(1e-12, dtype=dtype)
    gam = jnp.asarray(0.5198420997897464, dtype=dtype)
    fzz = jnp.asarray(8.0 / (9.0 * 0.5198420997897464), dtype=dtype)

    zet = jnp.clip((da_c - db_c) / rho_c, jnp.asarray(-1.0, dtype=dtype), jnp.asarray(1.0, dtype=dtype))
    opz = 1.0 + zet
    omz = 1.0 - zet
    opz2 = opz * opz
    omz2 = omz * omz
    opz4 = opz2 * opz2
    omz4 = omz2 * omz2
    g = 0.5 * (jnp.cbrt(opz2) + jnp.cbrt(omz2))

    fk = jnp.cbrt(pi32_pbe) * jnp.cbrt(rho_c)
    alpha13 = jnp.cbrt(jnp.asarray(9.0 * math.pi / 4.0, dtype=dtype))
    rs = alpha13 / fk
    sk = jnp.sqrt(4.0 * fk / m_pi)
    twoksg = 2.0 * sk * g
    t = dgrad_t / (twoksg * rho_c)
    uu = delgrad_t / (rho_c * rho_c * twoksg * twoksg * twoksg)
    vv = (rlap_a + rlap_b) / (rho_c * twoksg * twoksg)
    ww = (dgrad_a * dgrad_a - dgrad_b * dgrad_b - zet * dgrad_t * dgrad_t) / (
        (rho_c * rho_c) * (twoksg * twoksg)
    )

    rtrs = jnp.sqrt(rs)
    eu, eurs = gcorc(rtrs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    ep, eprs = gcorc(rtrs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
    alfm, alfrsm = gcorc(rtrs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)

    z2 = zet * zet
    z4 = z2 * z2
    f_spin = (jnp.cbrt(opz4) + jnp.cbrt(omz4) - 2.0) / gam
    ec = eu * (1.0 - f_spin * z4) + ep * f_spin * z4 - alfm * f_spin * (1.0 - z4) / fzz
    ecrs = eurs * (1.0 - f_spin * z4) + eprs * f_spin * z4 - alfrsm * f_spin * (1.0 - z4) / fzz
    fz = (4.0 / 3.0) * (jnp.cbrt(opz) - jnp.cbrt(omz)) / gam
    zet3 = zet * z2
    eczet = 4.0 * zet3 * f_spin * (ep - eu + alfm / fzz) + fz * (
        z4 * ep - z4 * eu - (1.0 - z4) * alfm / fzz
    )
    comm_lsd = ec - rs * ecrs / 3.0 - zet * eczet
    vc_a = comm_lsd + eczet
    vc_b = comm_lsd - eczet

    g3 = g * g * g
    g4 = g3 * g
    pon = jnp.clip(-ec / (g3 * gamma_c), jnp.asarray(1e-20, dtype=dtype), jnp.asarray(80.0, dtype=dtype))
    b = delta_c / (jnp.exp(pon) - 1.0)
    b2 = b * b
    t2 = t * t
    t4 = t2 * t2
    t6 = t4 * t2
    q4 = 1.0 + b * t2
    q5 = 1.0 + b * t2 + b2 * t4
    h = g3 * (beta_c / delta_c) * jnp.log(1.0 + delta_c * q4 * t2 / q5)

    rsthrd = rs / 3.0
    gz1 = 1.0 / jnp.sqrt(jnp.cbrt(opz2 + eta_c))
    gz2 = 1.0 / jnp.sqrt(jnp.cbrt(omz2 + eta_c))
    gz = (gz1 - gz2) / 3.0

    fac = delta_c / b + 1.0
    bg = -3.0 * b2 * ec * fac / (beta_c * g4)
    bec = b2 * fac / (beta_c * g3)
    q8 = q5 * q5 + delta_c * q4 * q5 * t2
    q9 = 1.0 + 2.0 * b * t2

    hb = -beta_c * g3 * b * (t6 / q8) * (2.0 + b * t2)
    hrs = -rsthrd * hb * bec * ecrs
    fact0 = 2.0 * delta_c - 6.0 * b
    fact1 = q5 * q9 + q4 * q9 * q9
    hbt = 2.0 * beta_c * g3 * t4 * ((q4 * q5 * fact0 - delta_c * fact1) / q8) / q8
    hrst = rsthrd * t2 * hbt * bec * ecrs
    hz = 3.0 * gz * h / g + hb * (bg * gz + bec * eczet)
    ht = 2.0 * beta_c * g3 * q9 / q8
    hzt = 3.0 * gz * ht / g + hbt * (bg * gz + bec * eczet)

    fact2 = q4 * q5 + b * t2 * (q4 * q9 + q5)
    fact3 = 2.0 * b * q5 * q9 + delta_c * fact2
    htt = 4.0 * beta_c * g3 * t * (2.0 * b / q8 - ((q9 / q8) * fact3) / q8)
    comm_gga = h + hrs + hrst + t2 * ht / 6.0 + 7.0 * t2 * t * htt / 6.0
    pref = hz - gz * t2 * ht / g
    fact5 = gz * (2.0 * ht + t * htt) / g
    comm_gga = comm_gga - pref * zet - uu * htt - vv * ht - ww * (hzt - fact5)

    dvc_a = comm_gga + pref
    dvc_b = comm_gga - pref

    ecpbe = jnp.where(ec_mask, ec + h, jnp.zeros_like(rho))
    vcpbe_a = jnp.where(ec_mask, vc_a + dvc_a, jnp.zeros_like(rho))
    vcpbe_b = jnp.where(ec_mask, vc_b + dvc_b, jnp.zeros_like(rho))

    return expbe + ecpbe, vxpbe_a + vcpbe_a, vxpbe_b + vcpbe_b


def pbe_open_pointwise(
    dens_a: jax.Array,
    grad_a: jax.Array,
    hess1_a: jax.Array,
    hess2_a: jax.Array,
    dens_b: jax.Array,
    grad_b: jax.Array,
    hess1_b: jax.Array,
    hess2_b: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact `calc_ggaOS.h` + `pbeOS_main.h` + `pbeOS_exch.h` + `pbeOS_corr.h` (plus optional range-separated ITYH-wPBE)."""
    return pbe_open_scalars(
        dens_a,
        grad_a[..., 0], grad_a[..., 1], grad_a[..., 2],
        hess1_a[..., 0], hess1_a[..., 1], hess1_a[..., 2],
        hess2_a[..., 0], hess2_a[..., 1], hess2_a[..., 2],
        dens_b,
        grad_b[..., 0], grad_b[..., 1], grad_b[..., 2],
        hess1_b[..., 0], hess1_b[..., 1], hess1_b[..., 2],
        hess2_b[..., 0], hess2_b[..., 1], hess2_b[..., 2],
        omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta,
    )


@lru_cache(maxsize=32)
def get_pbe_pointwise_fn(is_open: bool, omega_rs: float, hf_alpha: float, hf_beta: float):
    base_fn = pbe_open_pointwise if is_open else pbe_closed_pointwise
    if omega_rs == 0.0 and hf_alpha == 0.0 and hf_beta == 0.0:
        return base_fn
    return partial(base_fn, omega_rs=float(omega_rs), hf_alpha=float(hf_alpha), hf_beta=float(hf_beta))


def _pbe_ibp_closed_pointwise(
    rho: jax.Array,
    grad_rho: jax.Array,  # (3, P)
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact variational IBP-GGA closed-shell `(e_dens, v_rho, f_g_vec (3, P))` via FP64 autodiff."""
    rho64 = rho.astype(jnp.float64)
    g64 = grad_rho.astype(jnp.float64)
    gam64 = jnp.sum(g64 * g64, axis=0)

    def _sum_e(r: jax.Array, gm: jax.Array) -> tuple[jax.Array, jax.Array]:
        ed = _pbe_closed_e_dens_rg_fp64(
            r, gm, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )
        return jnp.sum(ed), ed

    (_, e_dens), (v_rho, v_gam) = jax.value_and_grad(_sum_e, argnums=(0, 1), has_aux=True)(rho64, gam64)
    v_rho = jnp.where(jnp.isfinite(v_rho), v_rho, 0.0)
    v_gam = jnp.where(jnp.isfinite(v_gam), v_gam, 0.0)
    fg_vec = (2.0 * v_gam)[None, :] * g64
    return e_dens, v_rho, fg_vec


def _pbe_ibp_open_pointwise(
    da: jax.Array,
    ga: jax.Array,  # (3, P)
    db: jax.Array,
    gb: jax.Array,  # (3, P)
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact variational IBP-GGA open-shell `(e_dens, va, vb, fga (3, P), fgb (3, P))` via FP64 autodiff."""
    da64 = da.astype(jnp.float64)
    db64 = db.astype(jnp.float64)
    ga64 = ga.astype(jnp.float64)
    gb64 = gb.astype(jnp.float64)
    gt64 = ga64 + gb64
    gaa64 = jnp.sum(ga64 * ga64, axis=0)
    gbb64 = jnp.sum(gb64 * gb64, axis=0)
    gtt64 = jnp.sum(gt64 * gt64, axis=0)

    def _sum_e(a: jax.Array, b: jax.Array, aa: jax.Array, bb: jax.Array, tt: jax.Array) -> tuple[jax.Array, jax.Array]:
        ed = _pbe_open_e_dens_rg_fp64(
            a, b, aa, bb, tt, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )
        return jnp.sum(ed), ed

    (_, e_dens), (va, vb, v_gaa, v_gbb, v_gtt) = jax.value_and_grad(
        _sum_e, argnums=(0, 1, 2, 3, 4), has_aux=True
    )(da64, db64, gaa64, gbb64, gtt64)
    va = jnp.where(jnp.isfinite(va), va, 0.0)
    vb = jnp.where(jnp.isfinite(vb), vb, 0.0)
    v_gaa = jnp.where(jnp.isfinite(v_gaa), v_gaa, 0.0)
    v_gbb = jnp.where(jnp.isfinite(v_gbb), v_gbb, 0.0)
    v_gtt = jnp.where(jnp.isfinite(v_gtt), v_gtt, 0.0)
    fga = (2.0 * v_gaa)[None, :] * ga64 + (2.0 * v_gtt)[None, :] * gt64
    fgb = (2.0 * v_gbb)[None, :] * gb64 + (2.0 * v_gtt)[None, :] * gt64
    return e_dens, va, vb, fga, fgb


def _pbe_closed_e_dens_rg_f32(
    rho: jax.Array,
    gamma: jax.Array,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    """Native FP32 closed-shell PBE / global-hybrid energy density `e_xc(rho, gamma)`."""
    f32 = jnp.float32
    rho_min = f32(1e-12)
    active = rho >= rho_min
    rho_s = jnp.where(active, rho, f32(1.0))
    gam_s = jnp.where(active, jnp.maximum(gamma, f32(0.0)), f32(0.0))

    c_fk = f32(math.cbrt(29.608813203268075856503472999628))
    ax = f32(-0.738558766382022405884230032680836)
    uk = f32(0.804)
    ul = f32(0.273028573090195)
    gammainv = f32(32.1639684429148)
    beta = f32(0.06672455060314922)
    delta = f32(2.14612633996736)

    rho13 = jnp.cbrt(rho_s)
    fk = c_fk * rho13
    s2 = gam_s / (f32(4.0) * fk * fk * rho_s * rho_s)
    fxpbe = f32(1.0) + uk - uk / (f32(1.0) + ul * s2)
    ex_raw = rho_s * (ax * rho13) * fxpbe
    ex_mask = active & ((rho * rho) > f32(1e-18))
    ex_dens = jnp.where(ex_mask, ex_raw, f32(0.0))
    if hf_alpha > 0.0 or hf_beta > 0.0:
        ex_dens = f32(1.0 - float(hf_alpha) - float(hf_beta)) * ex_dens

    ec_mask = active & (rho >= rho_min)
    rho_c = jnp.where(ec_mask, rho, f32(1.0))
    gam_c = jnp.where(ec_mask, jnp.maximum(gamma, f32(0.0)), f32(0.0))
    fk_c = c_fk * jnp.cbrt(rho_c)
    rs = jnp.cbrt(f32(3.0 / (4.0 * math.pi)) / rho_c)
    rtrs = jnp.sqrt(rs)
    sk = jnp.sqrt(f32(4.0 / math.pi) * fk_c)
    t2 = gam_c / (f32(4.0) * sk * sk * rho_c * rho_c)

    eclda, _ = gcorc(rtrs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    pon = jnp.clip(-eclda * gammainv, f32(1e-7), f32(80.0))
    b = delta / jnp.expm1(pon)
    bt2 = jnp.minimum(b * t2, f32(1e15))
    q4 = f32(1.0) + bt2
    q5 = q4 + bt2 * bt2
    h = (beta / delta) * jnp.log1p(delta * q4 * t2 / q5)
    ec_dens = jnp.where(ec_mask, rho_c * (eclda + h), f32(0.0))
    return ex_dens + ec_dens


def _pbe_ibp_closed_pointwise_f32(
    rho: jax.Array,
    grad_rho: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Native FP32 variational IBP-GGA closed-shell `(e_dens, v_rho, f_g_vec (3, P))`."""
    del omega_rs
    r32 = rho.astype(jnp.float32)
    g32 = grad_rho.astype(jnp.float32)
    gam32 = jnp.sum(g32 * g32, axis=0)

    def _sum_e(r: jax.Array, gm: jax.Array) -> tuple[jax.Array, jax.Array]:
        ed = _pbe_closed_e_dens_rg_f32(r, gm, hf_alpha=hf_alpha, hf_beta=hf_beta)
        return jnp.sum(ed), ed

    (_, e_dens), (v_rho, v_gam) = jax.value_and_grad(_sum_e, argnums=(0, 1), has_aux=True)(r32, gam32)
    z = jnp.float32(0.0)
    v_rho = jnp.where(jnp.isfinite(v_rho), v_rho, z)
    v_gam = jnp.where(jnp.isfinite(v_gam), v_gam, z)
    fg_vec = (jnp.float32(2.0) * v_gam)[None, :] * g32
    return e_dens, v_rho, fg_vec


def _pbe_open_e_dens_rg_f32(
    da_in: jax.Array,
    db_in: jax.Array,
    gaa_in: jax.Array,
    gbb_in: jax.Array,
    gtt_in: jax.Array,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    """Native FP32 open-shell PBE / global-hybrid energy density `e_xc(da, db, gaa, gbb, gtt)`."""
    f32 = jnp.float32
    rho_min = f32(1e-12)
    da = jnp.maximum(da_in, f32(0.0))
    db = jnp.maximum(db_in, f32(0.0))
    active = (da_in > rho_min) | (db_in > rho_min)

    c_fk = f32(math.cbrt(29.608813203268075856503472999628))
    ax = f32(-0.738558766382022405884230032680836)
    uk = f32(0.804)
    ul = f32(0.273028573090195)

    def _spin_ex_dens(two_d: jax.Array, four_g2: jax.Array) -> jax.Array:
        m = two_d > rho_min
        td = jnp.where(m, two_d, f32(1.0))
        fg2 = jnp.where(m, jnp.maximum(four_g2, f32(0.0)), f32(0.0))
        r13 = jnp.cbrt(td)
        fk = c_fk * r13
        s2 = fg2 / (f32(4.0) * fk * fk * td * td)
        fx = f32(1.0) + uk - uk / (f32(1.0) + ul * s2)
        ex_pbe = jnp.where(m, f32(0.5) * td * (ax * r13) * fx, f32(0.0))
        if hf_alpha > 0.0 or hf_beta > 0.0:
            ex_pbe = f32(1.0 - float(hf_alpha) - float(hf_beta)) * ex_pbe
        return ex_pbe

    ex_dens = jnp.where(
        active,
        _spin_ex_dens(f32(2.0) * da, f32(4.0) * gaa_in) + _spin_ex_dens(f32(2.0) * db, f32(4.0) * gbb_in),
        f32(0.0),
    )

    rho = da + db
    ec_mask = active & (rho >= rho_min)
    da_c = jnp.where(ec_mask, da, f32(0.5))
    db_c = jnp.where(ec_mask, db, f32(0.5))
    rho_c = da_c + db_c
    gtt_c = jnp.where(ec_mask, jnp.maximum(gtt_in, f32(0.0)), f32(0.0))

    gamma_c = f32(0.03109069086965489503494086371273)
    delta_c = f32(0.06672455060314922 / 0.03109069086965489503494086371273)
    gam = f32(0.5198420997897464)
    fzz = f32(8.0 / (9.0 * 0.5198420997897464))

    zet = jnp.clip((da_c - db_c) / rho_c, f32(-1.0 + 1e-6), f32(1.0 - 1e-6))
    opz = f32(1.0) + zet
    omz = f32(1.0) - zet
    opz2 = opz * opz
    omz2 = omz * omz
    opz4 = opz2 * opz2
    omz4 = omz2 * omz2
    g = f32(0.5) * (jnp.cbrt(opz2) + jnp.cbrt(omz2))

    fk = c_fk * jnp.cbrt(rho_c)
    rs = f32(math.cbrt(9.0 * math.pi / 4.0)) / fk
    sk = jnp.sqrt(f32(4.0 / math.pi) * fk)
    twoksg = f32(2.0) * sk * g
    t2 = gtt_c / (twoksg * twoksg * rho_c * rho_c)

    rtrs = jnp.sqrt(rs)
    eu, _ = gcorc(rtrs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    ep, _ = gcorc(rtrs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
    alfm, _ = gcorc(rtrs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)

    z2 = zet * zet
    z4 = z2 * z2
    f_spin = (jnp.cbrt(opz4) + jnp.cbrt(omz4) - f32(2.0)) / gam
    ec = eu * (f32(1.0) - f_spin * z4) + ep * f_spin * z4 - alfm * f_spin * (f32(1.0) - z4) / fzz

    g3 = g * g * g
    pon = jnp.clip(-ec / (g3 * gamma_c), f32(1e-7), f32(80.0))
    b = delta_c / jnp.expm1(pon)
    bt2 = jnp.minimum(b * t2, f32(1e15))
    q4 = f32(1.0) + bt2
    q5 = q4 + bt2 * bt2
    h = gamma_c * g3 * jnp.log1p(delta_c * q4 * t2 / q5)
    ec_dens = jnp.where(ec_mask, rho_c * (ec + h), f32(0.0))
    return ex_dens + ec_dens


def _pbe_ibp_open_pointwise_f32(
    da: jax.Array,
    ga: jax.Array,
    db: jax.Array,
    gb: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Native FP32 variational IBP-GGA open-shell `(e_dens, va, vb, fga (3, P), fgb (3, P))`."""
    del omega_rs
    da32 = da.astype(jnp.float32)
    db32 = db.astype(jnp.float32)
    ga32 = ga.astype(jnp.float32)
    gb32 = gb.astype(jnp.float32)
    gt32 = ga32 + gb32
    gaa32 = jnp.sum(ga32 * ga32, axis=0)
    gbb32 = jnp.sum(gb32 * gb32, axis=0)
    gtt32 = jnp.sum(gt32 * gt32, axis=0)

    def _sum_e(a: jax.Array, b: jax.Array, aa: jax.Array, bb: jax.Array, tt: jax.Array) -> tuple[jax.Array, jax.Array]:
        ed = _pbe_open_e_dens_rg_f32(a, b, aa, bb, tt, hf_alpha=hf_alpha, hf_beta=hf_beta)
        return jnp.sum(ed), ed

    (_, e_dens), (va, vb, v_gaa, v_gbb, v_gtt) = jax.value_and_grad(
        _sum_e, argnums=(0, 1, 2, 3, 4), has_aux=True
    )(da32, db32, gaa32, gbb32, gtt32)
    z = jnp.float32(0.0)
    va = jnp.where(jnp.isfinite(va), va, z)
    vb = jnp.where(jnp.isfinite(vb), vb, z)
    v_gaa = jnp.where(jnp.isfinite(v_gaa), v_gaa, z)
    v_gbb = jnp.where(jnp.isfinite(v_gbb), v_gbb, z)
    v_gtt = jnp.where(jnp.isfinite(v_gtt), v_gtt, z)
    fga = (jnp.float32(2.0) * v_gaa)[None, :] * ga32 + (jnp.float32(2.0) * v_gtt)[None, :] * gt32
    fgb = (jnp.float32(2.0) * v_gbb)[None, :] * gb32 + (jnp.float32(2.0) * v_gtt)[None, :] * gt32
    return e_dens, va, vb, fga, fgb


@lru_cache(maxsize=64)
def get_pbe_ibp_fn(
    is_open: bool,
    omega_rs: float,
    hf_alpha: float,
    hf_beta: float,
    *,
    use_float32: bool = False,
):
    """Return cached closed- or open-shell PBE IBP functional evaluator.

    When ``use_float32=True`` and ``omega_rs == 0.0`` (pure PBE or global hybrid),
    evaluates pointwise derivatives natively in FP32 to avoid consumer-GPU 1:64
    FP64 bottlenecks while keeping energy parity to ``~1e-6 Ha`` and potential
    parity to ``~5e-7 Ha``. Range-separated hybrids (``omega_rs > 0``) stay FP64.
    """
    can_f32 = use_float32 and (float(omega_rs) == 0.0)
    if can_f32:
        base_fn = _pbe_ibp_open_pointwise_f32 if is_open else _pbe_ibp_closed_pointwise_f32
    else:
        base_fn = _pbe_ibp_open_pointwise if is_open else _pbe_ibp_closed_pointwise
    if omega_rs == 0.0 and hf_alpha == 0.0 and hf_beta == 0.0:
        return base_fn
    return partial(base_fn, omega_rs=float(omega_rs), hf_alpha=float(hf_alpha), hf_beta=float(hf_beta))


def _pbe_closed_e_dens_rg_fp64(
    rho: jax.Array,
    gamma: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    """Exact FP64 closed-shell PBE / hybrid / ITYH-wPBE energy density `e_xc(rho, gamma) = rho * eps_xc`."""
    rho_min = 1e-18
    active = rho >= rho_min
    rho_s = jnp.where(active, rho, 1.0)
    gam_s = jnp.where(active, jnp.maximum(gamma, 0.0), 0.0)

    pi32_pbe = 29.608813203268075856503472999628
    ax = -0.738558766382022405884230032680836
    uk = 0.804
    ul = 0.273028573090195
    gammainv = 32.1639684429148
    beta = 0.06672455060314922
    delta = 2.14612633996736
    m_pi = math.pi

    rho13 = jnp.cbrt(rho_s)
    fk = math.cbrt(pi32_pbe) * rho13
    s2 = gam_s / (4.0 * fk * fk * rho_s * rho_s)
    fxpbe = 1.0 + uk - uk / (1.0 + ul * s2)
    ex_raw = rho_s * (ax * rho13) * fxpbe

    ex_mask = active & ((rho * rho) > rho_min)
    ex_dens = jnp.where(ex_mask, ex_raw, 0.0)
    if hf_alpha > 0.0 or hf_beta > 0.0:
        ex_dens = (1.0 - float(hf_alpha) - float(hf_beta)) * ex_dens
        if hf_beta > 0.0 and omega_rs > 0.0:
            ex_sr = sr_wpbe_x_density_closed_fp64(rho_s, gam_s, omega_rs)
            ex_dens = ex_dens + float(hf_beta) * jnp.where(ex_mask, ex_sr, 0.0)

    ec_mask = active & (rho >= (rho_min * 1e6))
    rho_c = jnp.where(ec_mask, rho, 1.0)
    gam_c = jnp.where(ec_mask, jnp.maximum(gamma, 0.0), 0.0)
    fk_c = math.cbrt(pi32_pbe) * jnp.cbrt(rho_c)
    rs = jnp.cbrt(3.0 / (4.0 * m_pi * rho_c))
    rtrs = jnp.sqrt(rs)
    sk = jnp.sqrt(4.0 * fk_c / m_pi)
    t2 = gam_c / (4.0 * sk * sk * rho_c * rho_c)
    t4 = t2 * t2

    eclda, _ = gcorc(rtrs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    pon = jnp.clip(-eclda * gammainv, 1e-20, 80.0)
    b = delta / (jnp.exp(pon) - 1.0)
    b2 = b * b
    q4 = 1.0 + b * t2
    q5 = 1.0 + b * t2 + b2 * t4
    h = (beta / delta) * jnp.log(1.0 + delta * q4 * t2 / q5)
    ec_dens = jnp.where(ec_mask, rho_c * (eclda + h), 0.0)
    return ex_dens + ec_dens


def _pbe_open_e_dens_rg_fp64(
    da_in: jax.Array,
    db_in: jax.Array,
    gaa_in: jax.Array,
    gbb_in: jax.Array,
    gtt_in: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> jax.Array:
    """Exact FP64 open-shell PBE / hybrid / ITYH-wPBE energy density `e_xc(da, db, gaa, gbb, gtt)`."""
    rho_min = 1e-18
    da = jnp.maximum(da_in, 0.0)
    db = jnp.maximum(db_in, 0.0)
    active = (da_in > rho_min) | (db_in > rho_min)

    pi32_pbe = 29.608813203268075856503472999628
    ax = -0.738558766382022405884230032680836
    uk = 0.804
    ul = 0.273028573090195

    def _spin_ex_dens(two_d: jax.Array, four_g2: jax.Array) -> jax.Array:
        m = two_d > rho_min
        td = jnp.where(m, two_d, 1.0)
        fg2 = jnp.where(m, jnp.maximum(four_g2, 0.0), 0.0)
        r13 = jnp.cbrt(td)
        fk = math.cbrt(pi32_pbe) * r13
        s2 = fg2 / (4.0 * fk * fk * td * td)
        fx = 1.0 + uk - uk / (1.0 + ul * s2)
        ex_pbe = jnp.where(m, 0.5 * td * (ax * r13) * fx, 0.0)
        if hf_alpha > 0.0 or hf_beta > 0.0:
            ex_pbe = (1.0 - float(hf_alpha) - float(hf_beta)) * ex_pbe
            if hf_beta > 0.0 and omega_rs > 0.0:
                ex_sr = 0.5 * sr_wpbe_x_density_closed_fp64(td, fg2, omega_rs)
                ex_pbe = ex_pbe + float(hf_beta) * jnp.where(m, ex_sr, 0.0)
        return ex_pbe

    ex_dens = jnp.where(
        active,
        _spin_ex_dens(2.0 * da, 4.0 * gaa_in) + _spin_ex_dens(2.0 * db, 4.0 * gbb_in),
        0.0,
    )

    rho = da + db
    ec_mask = active & (rho >= (rho_min * 1e5))
    da_c = jnp.where(ec_mask, da, 0.5)
    db_c = jnp.where(ec_mask, db, 0.5)
    rho_c = da_c + db_c
    gtt_c = jnp.where(ec_mask, jnp.maximum(gtt_in, 0.0), 0.0)

    m_pi = math.pi
    gamma_c = 0.03109069086965489503494086371273
    beta_c = 0.06672455060314922
    delta_c = beta_c / gamma_c
    gam = 0.5198420997897464
    fzz = 8.0 / (9.0 * gam)

    # Smooth regularization at |zet| -> 1 avoids 0^(-1/3) NaN in autodiff on fully polarized tails
    zet = jnp.clip((da_c - db_c) / rho_c, -1.0 + 1e-12, 1.0 - 1e-12)
    opz = 1.0 + zet
    omz = 1.0 - zet
    opz2 = opz * opz
    omz2 = omz * omz
    opz4 = opz2 * opz2
    omz4 = omz2 * omz2
    g = 0.5 * (jnp.cbrt(opz2) + jnp.cbrt(omz2))

    fk = math.cbrt(pi32_pbe) * jnp.cbrt(rho_c)
    alpha13 = math.cbrt(9.0 * m_pi / 4.0)
    rs = alpha13 / fk
    sk = jnp.sqrt(4.0 * fk / m_pi)
    twoksg = 2.0 * sk * g
    t2 = gtt_c / (twoksg * twoksg * rho_c * rho_c)
    t4 = t2 * t2

    rtrs = jnp.sqrt(rs)
    eu, _ = gcorc(rtrs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    ep, _ = gcorc(rtrs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
    alfm, _ = gcorc(rtrs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)

    z2 = zet * zet
    z4 = z2 * z2
    f_spin = (jnp.cbrt(opz4) + jnp.cbrt(omz4) - 2.0) / gam
    ec = eu * (1.0 - f_spin * z4) + ep * f_spin * z4 - alfm * f_spin * (1.0 - z4) / fzz

    g3 = g * g * g
    pon = jnp.clip(-ec / (g3 * gamma_c), 1e-20, 80.0)
    b = delta_c / (jnp.exp(pon) - 1.0)
    b2 = b * b
    q4 = 1.0 + b * t2
    q5 = 1.0 + b * t2 + b2 * t4
    h = g3 * (beta_c / delta_c) * jnp.log(1.0 + delta_c * q4 * t2 / q5)
    ec_dens = jnp.where(ec_mask, rho_c * (ec + h), 0.0)
    return ex_dens + ec_dens


def pbe_closed_exc_and_jgp_grad(
    rho: jax.Array,
    gx: jax.Array,
    gy: jax.Array,
    gz: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return `(e_xc_dens, v_rho, v_gx, v_gy, v_gz)` in FP64 via exact `jax.value_and_grad`."""
    gam = gx * gx + gy * gy + gz * gz

    def _pt(r_s, g_s):
        return _pbe_closed_e_dens_rg_fp64(r_s, g_s, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta)

    e_xc, (v_rho, v_gam) = jax.vmap(jax.value_and_grad(_pt, argnums=(0, 1)))(rho, gam)
    e_xc = jnp.where(jnp.isfinite(e_xc), e_xc, 0.0)
    v_rho = jnp.where(jnp.isfinite(v_rho), v_rho, 0.0)
    v_gam = jnp.where(jnp.isfinite(v_gam), v_gam, 0.0)
    two_vg = 2.0 * v_gam
    return e_xc, v_rho, two_vg * gx, two_vg * gy, two_vg * gz


def pbe_open_exc_and_jgp_grad(
    da: jax.Array,
    gxa: jax.Array,
    gya: jax.Array,
    gza: jax.Array,
    db: jax.Array,
    gxb: jax.Array,
    gyb: jax.Array,
    gzb: jax.Array,
    omega_rs: float = 0.0,
    hf_alpha: float = 0.0,
    hf_beta: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return `(e_xc, v_ra, v_gxa, v_gya, v_gza, v_rb, v_gxb, v_gyb, v_gzb)` in FP64."""
    gaa = gxa * gxa + gya * gya + gza * gza
    gbb = gxb * gxb + gyb * gyb + gzb * gzb
    gxt, gyt, gzt = gxa + gxb, gya + gyb, gza + gzb
    gtt = gxt * gxt + gyt * gyt + gzt * gzt

    def _pt(ra_s, rb_s, gaa_s, gbb_s, gtt_s):
        return _pbe_open_e_dens_rg_fp64(
            ra_s, rb_s, gaa_s, gbb_s, gtt_s, omega_rs=omega_rs, hf_alpha=hf_alpha, hf_beta=hf_beta
        )

    e_xc, (v_ra, v_rb, d_gaa, d_gbb, d_gtt) = jax.vmap(
        jax.value_and_grad(_pt, argnums=(0, 1, 2, 3, 4))
    )(da, db, gaa, gbb, gtt)
    e_xc = jnp.where(jnp.isfinite(e_xc), e_xc, 0.0)
    v_ra = jnp.where(jnp.isfinite(v_ra), v_ra, 0.0)
    v_rb = jnp.where(jnp.isfinite(v_rb), v_rb, 0.0)
    d_gaa = jnp.where(jnp.isfinite(d_gaa), d_gaa, 0.0)
    d_gbb = jnp.where(jnp.isfinite(d_gbb), d_gbb, 0.0)
    d_gtt = jnp.where(jnp.isfinite(d_gtt), d_gtt, 0.0)

    v_gxa = 2.0 * d_gaa * gxa + 2.0 * d_gtt * gxt
    v_gya = 2.0 * d_gaa * gya + 2.0 * d_gtt * gyt
    v_gza = 2.0 * d_gaa * gza + 2.0 * d_gtt * gzt
    v_gxb = 2.0 * d_gbb * gxb + 2.0 * d_gtt * gxt
    v_gyb = 2.0 * d_gbb * gyb + 2.0 * d_gtt * gyt
    v_gzb = 2.0 * d_gbb * gzb + 2.0 * d_gtt * gzt
    return e_xc, v_ra, v_gxa, v_gya, v_gza, v_rb, v_gxb, v_gyb, v_gzb
