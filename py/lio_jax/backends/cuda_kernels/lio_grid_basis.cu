#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kMaxAtomsFlat = 64;
constexpr int kMaxShellsSmem = 128;
constexpr int kWarpsPerBlock = 4;  // 128 threads/block = 4 points/block

template <typename T>
__device__ __forceinline__ T poly3_becke(T x) {
  const T c15 = T(1.5);
  const T c05 = T(0.5);
  x = c15 * x - c05 * x * x * x;
  x = c15 * x - c05 * x * x * x;
  x = c15 * x - c05 * x * x * x;
  return c05 * (T(1.0) - x);
}

template <typename T>
__device__ __forceinline__ T fast_exp_t(T x);

template <>
__device__ __forceinline__ float fast_exp_t<float>(float x) {
  return __expf(x);
}

template <>
__device__ __forceinline__ double fast_exp_t<double>(double x) {
  return exp(x);
}

template <typename T>
__device__ __forceinline__ T fast_norm3(T dx, T dy, T dz);

template <>
__device__ __forceinline__ float fast_norm3<float>(float dx, float dy, float dz) {
  return norm3df(dx, dy, dz);
}

template <>
__device__ __forceinline__ double fast_norm3<double>(double dx, double dy, double dz) {
  return norm3d(dx, dy, dz);
}

// Single-launch warp-parallel Becke + coalesced flat Tier-1 Eager Basis Builder.
// Uses dynamic shared memory ONLY for inv_daa (natom*natom*sizeof(T)) so small molecules
// use ~7 KB smem/block and achieve full SM occupancy.
template <typename T>
__global__ void __launch_bounds__(128)
k_flat_grid_and_basis(
    int n_pts,
    int natom,
    int n_shells,
    int max_prim,
    int m_funcs,
    int normalize,
    const T* __restrict__ rqm,            // (natom, 3)
    const T* __restrict__ rel_pts,        // (n_pts, 3)
    const T* __restrict__ w0_quad,        // (n_pts,)
    const int32_t* __restrict__ home_atom,// (n_pts,)
    const T* __restrict__ a_ij,           // (natom, natom)
    const T* __restrict__ atom_max_rad,   // (natom,)
    const int32_t* __restrict__ sh_atom,  // (n_shells,)
    const int32_t* __restrict__ sh_nprim, // (n_shells,)
    const T* __restrict__ sh_exps,        // (n_shells, max_prim)
    const T* __restrict__ sh_coefs,       // (n_shells, max_prim)
    const int32_t* __restrict__ fn_shell, // (m_funcs,)
    const int32_t* __restrict__ fn_l,     // (m_funcs,)
    const int32_t* __restrict__ fn_comp,  // (m_funcs,)
    T* __restrict__ pts_out,              // (n_pts, 3)
    T* __restrict__ w_out,                // (n_pts,)
    T* __restrict__ phi4_out,             // (4, n_pts, m_funcs)
    T* __restrict__ hess1_out,            // (3, n_pts, m_funcs)
    T* __restrict__ hess2_out             // (3, n_pts, m_funcs)
) {
  extern __shared__ unsigned char smem_raw[];
  T* s_inv_daa = reinterpret_cast<T*>(smem_raw);  // natom * natom

  __shared__ T s_rqm[kMaxAtomsFlat][3];
  __shared__ T s_x0[3];
  __shared__ T s_x1[3];
  __shared__ T s_dpa[kWarpsPerBlock][kMaxAtomsFlat];
  __shared__ T s_rad_t[kWarpsPerBlock][kMaxShellsSmem];
  __shared__ T s_rad_tg[kWarpsPerBlock][kMaxShellsSmem];
  __shared__ T s_rad_th[kWarpsPerBlock][kMaxShellsSmem];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  for (int i = tid; i < natom; i += blockDim.x) {
    s_rqm[i][0] = rqm[3 * i + 0];
    s_rqm[i][1] = rqm[3 * i + 1];
    s_rqm[i][2] = rqm[3 * i + 2];
  }
  __syncthreads();

  if (tid < 3) {
    T lo = s_rqm[0][tid] - atom_max_rad[0];
    T hi = s_rqm[0][tid] + atom_max_rad[0];
    for (int i = 1; i < natom; ++i) {
      T r = atom_max_rad[i];
      T c = s_rqm[i][tid];
      if (c - r < lo) lo = c - r;
      if (c + r > hi) hi = c + r;
    }
    s_x0[tid] = lo;
    s_x1[tid] = hi;
  }

  const int nn = natom * natom;
  for (int idx = tid; idx < nn; idx += blockDim.x) {
    int i = idx / natom;
    int j = idx - i * natom;
    if (i == j) {
      s_inv_daa[idx] = T(1.0);
    } else {
      T d = fast_norm3(s_rqm[i][0] - s_rqm[j][0], s_rqm[i][1] - s_rqm[j][1], s_rqm[i][2] - s_rqm[j][2]);
      s_inv_daa[idx] = (d > T(0.0)) ? (T(1.0) / d) : T(1.0);
    }
  }
  __syncthreads();

  const int p = blockIdx.x * kWarpsPerBlock + warp_id;
  if (p >= n_pts) return;

  const int home = home_atom[p];
  const T w0 = w0_quad[p];
  const T px = s_rqm[home][0] + rel_pts[3 * p + 0];
  const T py = s_rqm[home][1] + rel_pts[3 * p + 1];
  const T pz = s_rqm[home][2] + rel_pts[3 * p + 2];

  if (lane == 0) {
    pts_out[3 * p + 0] = px;
    pts_out[3 * p + 1] = py;
    pts_out[3 * p + 2] = pz;
  }

  const bool in_prism =
      (w0 != T(0.0)) &&
      (px >= s_x0[0]) && (px <= s_x1[0]) &&
      (py >= s_x0[1]) && (py <= s_x1[1]) &&
      (pz >= s_x0[2]) && (pz <= s_x1[2]);

  T w_final = T(0.0);
  if (in_prism) {
    if (natom <= 32) {
      T d_i = (lane < natom) ? fast_norm3(px - s_rqm[lane][0], py - s_rqm[lane][1], pz - s_rqm[lane][2]) : T(0.0);
      T p_i = (lane < natom) ? T(1.0) : T(0.0);
      const int row_off = lane * natom;
      for (int j = 0; j < natom; ++j) {
        T d_j = __shfl_sync(0xffffffff, d_i, j);
        if (lane < natom && lane != j) {
          int ij = row_off + j;
          T mu = (d_i - d_j) * s_inv_daa[ij];
          T nu = mu + a_ij[ij] * (T(1.0) - mu * mu);
          p_i *= poly3_becke(nu);
        }
      }
      T p_own = __shfl_sync(0xffffffff, p_i, home);
      T p_tot = p_i;
      for (int off = 16; off > 0; off >>= 1) {
        p_tot += __shfl_down_sync(0xffffffff, p_tot, off);
      }
      p_tot = __shfl_sync(0xffffffff, p_tot, 0);
      w_final = (p_tot != T(0.0)) ? (w0 * (p_own / p_tot)) : T(0.0);
    } else {
      for (int i = lane; i < natom; i += 32) {
        s_dpa[warp_id][i] = fast_norm3(px - s_rqm[i][0], py - s_rqm[i][1], pz - s_rqm[i][2]);
      }
      __syncwarp();
      T p_tot_part = T(0.0);
      T p_own_part = T(0.0);
      for (int i = lane; i < natom; i += 32) {
        T d_i = s_dpa[warp_id][i];
        T p_i = T(1.0);
        int row_off = i * natom;
        for (int j = 0; j < natom; ++j) {
          if (i != j) {
            int ij = row_off + j;
            T mu = (d_i - s_dpa[warp_id][j]) * s_inv_daa[ij];
            T nu = mu + a_ij[ij] * (T(1.0) - mu * mu);
            p_i *= poly3_becke(nu);
          }
        }
        p_tot_part += p_i;
        if (i == home) p_own_part = p_i;
      }
      for (int off = 16; off > 0; off >>= 1) {
        p_tot_part += __shfl_down_sync(0xffffffff, p_tot_part, off);
        p_own_part += __shfl_down_sync(0xffffffff, p_own_part, off);
      }
      T p_tot = __shfl_sync(0xffffffff, p_tot_part, 0);
      T p_own = __shfl_sync(0xffffffff, p_own_part, 0);
      w_final = (p_tot != T(0.0)) ? (w0 * (p_own / p_tot)) : T(0.0);
    }
  }

  if (lane == 0) {
    w_out[p] = w_final;
  }

  const size_t pm_stride = (size_t)n_pts * (size_t)m_funcs;
  const size_t p_base = (size_t)p * (size_t)m_funcs;

  if (w_final == T(0.0)) {
    for (int f = lane; f < m_funcs; f += 32) {
      size_t idx = p_base + (size_t)f;
      phi4_out[0 * pm_stride + idx] = T(0.0);
      phi4_out[1 * pm_stride + idx] = T(0.0);
      phi4_out[2 * pm_stride + idx] = T(0.0);
      phi4_out[3 * pm_stride + idx] = T(0.0);
      hess1_out[0 * pm_stride + idx] = T(0.0);
      hess1_out[1 * pm_stride + idx] = T(0.0);
      hess1_out[2 * pm_stride + idx] = T(0.0);
      hess2_out[0 * pm_stride + idx] = T(0.0);
      hess2_out[1 * pm_stride + idx] = T(0.0);
      hess2_out[2 * pm_stride + idx] = T(0.0);
    }
    return;
  }

  const bool use_smem_rad = (n_shells <= kMaxShellsSmem);
  if (use_smem_rad) {
    for (int s = lane; s < n_shells; s += 32) {
      int a = sh_atom[s];
      T vx = px - s_rqm[a][0];
      T vy = py - s_rqm[a][1];
      T vz = pz - s_rqm[a][2];
      T d2 = vx * vx + vy * vy + vz * vz;
      int np = sh_nprim[s];
      const T* ex_s = sh_exps + s * max_prim;
      const T* cf_s = sh_coefs + s * max_prim;
      T t = T(0.0), tg = T(0.0), th = T(0.0);
      for (int k = 0; k < np; ++k) {
        T e = ex_s[k];
        T expon = d2 * e;
        if (expon <= T(70.0)) {
          T t0 = cf_s[k] * fast_exp_t(-expon);
          t += t0;
          tg += e * t0;
          th += e * e * t0;
        }
      }
      s_rad_t[warp_id][s] = t;
      s_rad_tg[warp_id][s] = tg;
      s_rad_th[warp_id][s] = th;
    }
    __syncwarp();
  }

  const T two = T(2.0);
  const T four = T(4.0);
  const T six = T(6.0);
  const T ten = T(10.0);
  const T eta_d = normalize ? T(0.57735026918962576451) : T(1.0);

  for (int f = lane; f < m_funcs; f += 32) {
    int s = fn_shell[f];
    int a = sh_atom[s];
    T vx = px - s_rqm[a][0];
    T vy = py - s_rqm[a][1];
    T vz = pz - s_rqm[a][2];
    T t, tg, th;
    if (use_smem_rad) {
      t = s_rad_t[warp_id][s];
      tg = s_rad_tg[warp_id][s];
      th = s_rad_th[warp_id][s];
    } else {
      T d2 = vx * vx + vy * vy + vz * vz;
      int np = sh_nprim[s];
      const T* ex_s = sh_exps + s * max_prim;
      const T* cf_s = sh_coefs + s * max_prim;
      t = T(0.0); tg = T(0.0); th = T(0.0);
      for (int k = 0; k < np; ++k) {
        T e = ex_s[k];
        T expon = d2 * e;
        if (expon <= T(70.0)) {
          T t0 = cf_s[k] * fast_exp_t(-expon);
          t += t0;
          tg += e * t0;
          th += e * e * t0;
        }
      }
    }

    int lv = fn_l[f];
    int comp = fn_comp[f];
    T vx2 = vx * vx, vy2 = vy * vy, vz2 = vz * vz;
    T phi = T(0.0), gx = T(0.0), gy = T(0.0), gz = T(0.0);
    T hxx = T(0.0), hyy = T(0.0), hzz = T(0.0);
    T hxy = T(0.0), hxz = T(0.0), hyz = T(0.0);

    if (lv == 0) {
      phi = t;
      gx = -two * tg * vx;
      gy = -two * tg * vy;
      gz = -two * tg * vz;
      hxx = four * th * vx2 - two * tg;
      hyy = four * th * vy2 - two * tg;
      hzz = four * th * vz2 - two * tg;
      hxy = four * th * vx * vy;
      hxz = four * th * vx * vz;
      hyz = four * th * vy * vz;
    } else if (lv == 1) {
      if (comp == 0) {
        phi = vx * t;
        gx = t - two * tg * vx2;
        gy = -two * tg * vx * vy;
        gz = -two * tg * vx * vz;
        hxx = four * th * vx2 * vx - six * tg * vx;
        hyy = four * th * vy2 * vx - two * tg * vx;
        hzz = four * th * vz2 * vx - two * tg * vx;
        hxy = four * th * vx2 * vy - two * tg * vy;
        hxz = four * th * vx2 * vz - two * tg * vz;
        hyz = four * th * vx * vy * vz;
      } else if (comp == 1) {
        phi = vy * t;
        gx = -two * tg * vy * vx;
        gy = t - two * tg * vy2;
        gz = -two * tg * vy * vz;
        hxx = four * th * vx2 * vy - two * tg * vy;
        hyy = four * th * vy2 * vy - six * tg * vy;
        hzz = four * th * vz2 * vy - two * tg * vy;
        hxy = four * th * vx * vy2 - two * tg * vx;
        hxz = four * th * vx * vy * vz;
        hyz = four * th * vy2 * vz - two * tg * vz;
      } else {
        phi = vz * t;
        gx = -two * tg * vz * vx;
        gy = -two * tg * vz * vy;
        gz = t - two * tg * vz2;
        hxx = four * th * vx2 * vz - two * tg * vz;
        hyy = four * th * vy2 * vz - two * tg * vz;
        hzz = four * th * vz2 * vz - six * tg * vz;
        hxy = four * th * vx * vy * vz;
        hxz = four * th * vx * vz2 - two * tg * vx;
        hyz = four * th * vy * vz2 - two * tg * vy;
      }
    } else {
      T vxy = vx * vy, vxz = vx * vz, vyz = vy * vz;
      if (comp == 0) {
        phi = eta_d * t * vx2;
        gx = eta_d * (two * vx * t - two * tg * vx2 * vx);
        gy = eta_d * (-two * tg * vy * vx2);
        gz = eta_d * (-two * tg * vz * vx2);
        hxx = eta_d * (four * th * vx2 * vx2 - ten * tg * vx2 + two * t);
        hyy = eta_d * (four * th * vy2 * vx2 - two * tg * vx2);
        hzz = eta_d * (four * th * vz2 * vx2 - two * tg * vx2);
        hxy = eta_d * (four * th * vx2 * vxy - four * tg * vxy);
        hxz = eta_d * (four * th * vx2 * vxz - four * tg * vxz);
        hyz = eta_d * (four * th * vyz * vx2);
      } else if (comp == 1) {
        phi = t * vxy;
        gx = vy * t - two * tg * vx2 * vy;
        gy = vx * t - two * tg * vy2 * vx;
        gz = -two * tg * vz * vxy;
        hxx = four * th * vx2 * vxy - six * tg * vxy;
        hyy = four * th * vy2 * vxy - six * tg * vxy;
        hzz = four * th * vz2 * vxy - two * tg * vxy;
        hxy = four * th * vx2 * vy2 - two * (vx2 + vy2) * tg + t;
        hxz = four * th * vx2 * vyz - two * vyz * tg;
        hyz = four * th * vy2 * vxz - two * vxz * tg;
      } else if (comp == 2) {
        phi = eta_d * t * vy2;
        gx = eta_d * (-two * tg * vx * vy2);
        gy = eta_d * (two * vy * t - two * tg * vy2 * vy);
        gz = eta_d * (-two * tg * vz * vy2);
        hxx = eta_d * (four * th * vx2 * vy2 - two * tg * vy2);
        hyy = eta_d * (four * th * vy2 * vy2 - ten * tg * vy2 + two * t);
        hzz = eta_d * (four * th * vz2 * vy2 - two * tg * vy2);
        hxy = eta_d * (four * th * vy2 * vxy - four * tg * vxy);
        hxz = eta_d * (four * th * vxz * vy2);
        hyz = eta_d * (four * th * vy2 * vyz - four * tg * vyz);
      } else if (comp == 3) {
        phi = t * vxz;
        gx = vz * t - two * tg * vx2 * vz;
        gy = -two * tg * vy * vxz;
        gz = vx * t - two * tg * vz2 * vx;
        hxx = four * th * vx2 * vxz - six * tg * vxz;
        hyy = four * th * vy2 * vxz - two * tg * vxz;
        hzz = four * th * vz2 * vxz - six * tg * vxz;
        hxy = four * th * vx2 * vyz - two * vyz * tg;
        hxz = four * th * vx2 * vz2 - two * (vx2 + vz2) * tg + t;
        hyz = four * th * vz2 * vxy - two * vxy * tg;
      } else if (comp == 4) {
        phi = t * vyz;
        gx = -two * tg * vx * vyz;
        gy = vz * t - two * tg * vy2 * vz;
        gz = vy * t - two * tg * vz2 * vy;
        hxx = four * th * vx2 * vyz - two * tg * vyz;
        hyy = four * th * vy2 * vyz - six * tg * vyz;
        hzz = four * th * vz2 * vyz - six * tg * vyz;
        hxy = four * th * vy2 * vxz - two * vxz * tg;
        hxz = four * th * vz2 * vxy - two * vxy * tg;
        hyz = four * th * vy2 * vz2 - two * (vy2 + vz2) * tg + t;
      } else {
        phi = eta_d * t * vz2;
        gx = eta_d * (-two * tg * vx * vz2);
        gy = eta_d * (-two * tg * vy * vz2);
        gz = eta_d * (two * vz * t - two * tg * vz2 * vz);
        hxx = eta_d * (four * th * vx2 * vz2 - two * tg * vz2);
        hyy = eta_d * (four * th * vy2 * vz2 - two * tg * vz2);
        hzz = eta_d * (four * th * vz2 * vz2 - ten * tg * vz2 + two * t);
        hxy = eta_d * (four * th * vxy * vz2);
        hxz = eta_d * (four * th * vz2 * vxz - four * tg * vxz);
        hyz = eta_d * (four * th * vz2 * vyz - four * tg * vyz);
      }
    }

    size_t idx = p_base + (size_t)f;
    phi4_out[0 * pm_stride + idx] = phi;
    phi4_out[1 * pm_stride + idx] = gx;
    phi4_out[2 * pm_stride + idx] = gy;
    phi4_out[3 * pm_stride + idx] = gz;
    hess1_out[0 * pm_stride + idx] = hxx;
    hess1_out[1 * pm_stride + idx] = hyy;
    hess1_out[2 * pm_stride + idx] = hzz;
    hess2_out[0 * pm_stride + idx] = hxy;
    hess2_out[1 * pm_stride + idx] = hxz;
    hess2_out[2 * pm_stride + idx] = hyz;
  }
}

template <ffi::DataType DT, typename T>
ffi::Error FlatGridBasisImpl(
    cudaStream_t stream,
    ffi::Buffer<DT> rqm,
    ffi::Buffer<DT> rel_pts,
    ffi::Buffer<DT> w0_quad,
    ffi::Buffer<ffi::S32> home_atom,
    ffi::Buffer<DT> a_ij,
    ffi::Buffer<DT> atom_max_rad,
    ffi::Buffer<ffi::S32> sh_atom,
    ffi::Buffer<ffi::S32> sh_nprim,
    ffi::Buffer<DT> sh_exps,
    ffi::Buffer<DT> sh_coefs,
    ffi::Buffer<ffi::S32> fn_shell,
    ffi::Buffer<ffi::S32> fn_l,
    ffi::Buffer<ffi::S32> fn_comp,
    ffi::ResultBuffer<DT> pts_out,
    ffi::ResultBuffer<DT> w_out,
    ffi::ResultBuffer<DT> phi4_out,
    ffi::ResultBuffer<DT> hess1_out,
    ffi::ResultBuffer<DT> hess2_out,
    int64_t normalize) {
  const int natom = (int)rqm.dimensions()[0];
  const int n_pts = (int)rel_pts.dimensions()[0];
  const int n_shells = (int)sh_atom.dimensions()[0];
  const int max_prim = (int)sh_exps.dimensions()[1];
  const int m_funcs = (int)fn_shell.dimensions()[0];

  if (natom > kMaxAtomsFlat) {
    return ffi::Error::InvalidArgument("LioFlatGridBasis: natom exceeds 64");
  }
  if (n_pts == 0) return ffi::Error::Success();

  const int blocks = (n_pts + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const size_t dyn_smem = (size_t)natom * (size_t)natom * sizeof(T);
  k_flat_grid_and_basis<T><<<blocks, kWarpsPerBlock * 32, dyn_smem, stream>>>(
      n_pts, natom, n_shells, max_prim, m_funcs, (int)normalize,
      rqm.typed_data(), rel_pts.typed_data(), w0_quad.typed_data(),
      home_atom.typed_data(), a_ij.typed_data(), atom_max_rad.typed_data(),
      sh_atom.typed_data(), sh_nprim.typed_data(), sh_exps.typed_data(), sh_coefs.typed_data(),
      fn_shell.typed_data(), fn_l.typed_data(), fn_comp.typed_data(),
      pts_out->typed_data(), w_out->typed_data(),
      phi4_out->typed_data(), hess1_out->typed_data(), hess2_out->typed_data());

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LioFlatGridBasisF32,
    (FlatGridBasisImpl<ffi::F32, float>),
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Attr<int64_t>("normalize"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    LioFlatGridBasisF64,
    (FlatGridBasisImpl<ffi::F64, double>),
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>()
        .Attr<int64_t>("normalize"));
