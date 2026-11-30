#include <iostream>
#include <limits>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <sstream>
#include <climits>
#include "common.h"
#include "init.h"
#include "matrix.h"
#include "partition.h"
#include "timer.h"
using namespace std;

namespace G2G {

int MINCOST, THRESHOLD, SPLITPOINTS;
Partition partition;

#if GPU_KERNELS
// Defined in cuda/iteration.cu
void gpu_zero_global_energy();
double gpu_download_global_energy();
void gpu_scatter_zero_global_fock(unsigned int rmm_global_size, bool open);
void gpu_scatter_download_global_fock(double* host_dst,
                                      unsigned int rmm_global_size);
void gpu_scatter_download_global_fock_open(double* host_dst_a,
                                           double* host_dst_b,
                                           unsigned int rmm_global_size);
void gpu_scatter_download_and_add_global_fock_open(
    double* dst_fock_a, double* dst_fock_b, unsigned int rmm_global_size);
bool gpu_prepare_fused_open_step(const double* h_rdm_a, const double* h_rdm_b,
                                 unsigned int rmm_global_size);
void gpu_clear_fused_open_step();
void gpu_invalidate_td_graph();
bool gpu_try_solve_opened_single_graph(
    PointGroupGPU<base_scalar_type>* grp,
    const double* h_rdm_a, const double* h_rdm_b,
    double* dst_fock_a, double* dst_fock_b,
    unsigned int rmm_global_size, bool lda);
void gpu_upload_global_rdm(const double* h_rdm,
                           const double* h_rdm_a,
                           const double* h_rdm_b,
                           unsigned int rmm_global_size,
                           bool open);

// Free the per-group cuArray + cudaTextureObject cache. Defined in
// cuda/iteration.cu to keep CUDA runtime headers out of partition.cpp.
void gpu_release_group_rmm_texture(unsigned long long& tex, void*& tex_src);
void gpu_clear_device_scratch();
#endif

ostream& operator<<(ostream& io, const Timers& t) {
  ostringstream ss;
  ss << "density = " << t.density << " rmm = " << t.rmm
     << " forces = " << t.forces << " functions = " << t.functions
     << " density_derivs = " << t.density_derivs;
  io << ss.str() << endl;
  return io;
}

/********************
 * PointGroup
 ********************/

template <class scalar_type>
void PointGroupCPU<scalar_type>::output_cost() const {
  // printf("%d %d %d %lld %lld\n", number_of_points, total_functions(),
  // rmm_bigs.size(), cost(), size_in_gpu());
}

template <class scalar_type>
bool PointGroupCPU<scalar_type>::is_big_group() const {
  return false;
}

template <class scalar_type>
bool PointGroupGPU<scalar_type>::is_big_group() const {
  return true;
}

template <class scalar_type>
void PointGroup<scalar_type>::get_rmm_input(
    HostMatrix<scalar_type>& rmm_input, FortranMatrix<double>& source) const {
  rmm_input.zero();
  const int indexes = this->rmm_bigs.size();
  for (int i = 0; i < indexes; i++) {
    int ii = this->rmm_rows[i], jj = this->rmm_cols[i], bi = this->rmm_bigs[i];
    rmm_input(ii, jj) = rmm_input(jj, ii) = (scalar_type)source.data[bi];
  }
}

template <class scalar_type>
void PointGroup<scalar_type>::get_rmm_input(
    HostMatrix<scalar_type>& rmm_input) const {
  get_rmm_input(rmm_input, fortran_vars.rmm_input_ndens1);
}

template <class scalar_type>
void PointGroup<scalar_type>::get_rmm_input(
    HostMatrix<scalar_type>& rmm_input_a,
    HostMatrix<scalar_type>& rmm_input_b) const {
  get_rmm_input(rmm_input_a, fortran_vars.rmm_dens_a);
  get_rmm_input(rmm_input_b, fortran_vars.rmm_dens_b);
}

template <class scalar_type>
void PointGroup<scalar_type>::compute_indexes() {
  rmm_bigs.clear();
  rmm_cols.clear();
  rmm_rows.clear();
  for (uint i = 0, ii = 0; i < this->total_functions_simple(); i++) {
    uint inc_i = this->small_function_type(i);

    for (uint k = 0; k < inc_i; k++, ii++) {
      uint big_i = this->local2global_func[i] + k;
      for (uint j = 0, jj = 0; j < this->total_functions_simple(); j++) {
        uint inc_j = this->small_function_type(j);

        for (uint l = 0; l < inc_j; l++, jj++) {
          uint big_j = this->local2global_func[j] + l;
          if (big_i > big_j) continue;
          uint big_index =
              (big_i * fortran_vars.m - (big_i * (big_i - 1)) / 2) +
              (big_j - big_i);
          // Order into locals; ii/jj are live loop counters, don't swap them.
          uint row = ii, col = jj;
          if (row > col) swap(row, col);
          rmm_rows.push_back(row);
          rmm_cols.push_back(col);
          rmm_bigs.push_back(big_index);
        }
      }
    }
  }
}

template <class scalar_type>
void PointGroup<scalar_type>::add_rmm_output(
    const HostMatrix<scalar_type>& rmm_output,
    FortranMatrix<double>& target) const {
  for (uint i = 0, ii = 0; i < total_functions_simple(); i++) {
    uint inc_i = small_function_type(i);

    for (uint k = 0; k < inc_i; k++, ii++) {
      uint big_i = local2global_func[i] + k;
      for (uint j = 0, jj = 0; j < total_functions_simple(); j++) {
        uint inc_j = small_function_type(j);

        for (uint l = 0; l < inc_j; l++, jj++) {
          uint big_j = local2global_func[j] + l;
          if (big_i > big_j) continue;
          uint big_index =
              (big_i * fortran_vars.m - (big_i * (big_i - 1)) / 2) +
              (big_j - big_i);
          target(big_index) += (double)rmm_output(ii, jj);
        }
      }
    }
  }
}

template <class scalar_type>
void PointGroup<scalar_type>::add_rmm_output(
    const HostMatrix<scalar_type>& rmm_output,
    HostMatrix<double>& target) const {
  for (uint i = 0, ii = 0; i < total_functions_simple(); i++) {
    uint inc_i = small_function_type(i);

    for (uint k = 0; k < inc_i; k++, ii++) {
      uint big_i = local2global_func[i] + k;
      for (uint j = 0, jj = 0; j < total_functions_simple(); j++) {
        uint inc_j = small_function_type(j);

        for (uint l = 0; l < inc_j; l++, jj++) {
          uint big_j = local2global_func[j] + l;
          if (big_i > big_j) continue;
          uint big_index =
              (big_i * fortran_vars.m - (big_i * (big_i - 1)) / 2) +
              (big_j - big_i);
          target(big_index) += (double)rmm_output(ii, jj);
        }
      }
    }
  }
}

template <class scalar_type>
void PointGroup<scalar_type>::add_rmm_output(
    const HostMatrix<scalar_type>& rmm_output) const {
  add_rmm_output(rmm_output, fortran_vars.rmm_output);
}

template <class scalar_type>
void PointGroup<scalar_type>::add_rmm_output_a(
    const HostMatrix<scalar_type>& rmm_output) const {
  add_rmm_output(rmm_output, fortran_vars.rmm_output_a);
}

template <class scalar_type>
void PointGroup<scalar_type>::add_rmm_output_b(
    const HostMatrix<scalar_type>& rmm_output) const {
  add_rmm_output(rmm_output, fortran_vars.rmm_output_b);
}

template <class scalar_type>
void PointGroup<scalar_type>::add_rmm_open_output(
    const HostMatrix<scalar_type>& rmm_output_a,
    const HostMatrix<scalar_type>& rmm_output_b) const {
  add_rmm_output(rmm_output_a, fortran_vars.rmm_output_a);
  add_rmm_output(rmm_output_b, fortran_vars.rmm_output_b);
}

template <class scalar_type>
void PointGroup<scalar_type>::add_point(const Point& p) {
  points.push_back(p);
  number_of_points++;
}

#define EXP_PREFACTOR 1.01057089636005  // (2 * pow(4, 1/3.0)) / M_PI

template <class scalar_type>
bool PointGroup<scalar_type>::is_significative(FunctionType type,
                                               double exponent, double coeff,
                                               double d2) {
  switch (type) {
    case FUNCTION_S:
      return (exponent * d2 <
              max_function_exponent - log(pow((2. * exponent / M_PI), 3)) / 4);
      break;
    default: {
      double x = 1;
      double delta;
      double e = 0.1;
      double factor = pow((2.0 * exponent / M_PI), 3);
      factor = sqrt(factor * 4.0 * exponent);
      double norm = (type == FUNCTION_P ? sqrt(factor) : abs(factor));
      int iters = 0;
      do {
        double div = (type == FUNCTION_P ? log(x) : 2 * log(x));
        double x1 = sqrt((max_function_exponent - log(norm) + div) / exponent);
        delta = abs(x - x1);
        x = x1;
        // Cap iterations: the fixed-point normally converges in a few steps;
        // the bound only guards a pathological non-converging input.
      } while (delta > e && ++iters < 1000);
      return (sqrt(d2) < x);
    } break;
  }
}

template <class scalar_type>
long long PointGroup<scalar_type>::cost() const {
  long long np = number_of_points, gm = total_functions();
  return 10 * ((np * gm * (1 + gm)) / 2) + MINCOST;
}

template <class scalar_type>
bool PointGroup<scalar_type>::operator<(
    const PointGroup<scalar_type>& T) const {
  return cost() < T.cost();
}

template <class scalar_type>
int PointGroup<scalar_type>::elements() const {
  int t = total_functions(), n = number_of_points;
  return t * n;
}

template <class scalar_type>
size_t PointGroup<scalar_type>::size_in_gpu() const {
  const size_t lda_p = static_cast<size_t>(COALESCED_DIMENSION(number_of_points));
  const size_t group_m = static_cast<size_t>(total_functions());
  const size_t single_matrix_elems = lda_p * group_m;
  const bool want_open_gemm =
      (fortran_vars.OPEN && fortran_vars.gga && group_m > 32u);

  size_t total_bytes = 0;
  // Persistent basis arrays (function_values, gradient_values, hessian_values_transposed).
  total_bytes += single_matrix_elems * sizeof(scalar_type);
  if (fortran_vars.do_forces || fortran_vars.gga)
    total_bytes += single_matrix_elems * 4 * sizeof(scalar_type);
  if (fortran_vars.gga)
    total_bytes += single_matrix_elems * 8 * sizeof(scalar_type);

  // Cached transposed views (skipped when open_gemm_layout is active).
  if (!want_open_gemm) {
    total_bytes += single_matrix_elems * sizeof(scalar_type);
    if (fortran_vars.do_forces || fortran_vars.gga)
      total_bytes += single_matrix_elems * 4 * sizeof(scalar_type);
  }

  // Quadrature point weights (uploaded once per group).
  total_bytes += static_cast<size_t>(number_of_points) * sizeof(scalar_type);

  // Gather/scatter index tables (rmm_bigs_gpu, rmm_rows_gpu, rmm_cols_gpu).
  // Use rmm_bigs.size() once compute_indexes() has run, else exact upper bound.
  const size_t n_indexes =
      rmm_bigs.empty() ? (group_m * (group_m + 1) / 2) : rmm_bigs.size();
  total_bytes += 3 * n_indexes * sizeof(unsigned int);
  if (fortran_vars.OPEN && group_m <= 32u && n_indexes > 0) {
    total_bytes += 32u * 32u * sizeof(unsigned int);  // rmm_local_to_big_gpu
  }

  // Per-group local RDM texture backing buffer(s).
  const size_t rmm_width = static_cast<size_t>(COALESCED_DIMENSION(group_m));
  const size_t rmm_height = group_m + DENSITY_BLOCK_SIZE;
  if (!fortran_vars.OPEN) {
    total_bytes += rmm_width * rmm_height * sizeof(scalar_type);
  } else if (want_open_gemm) {
    total_bytes += rmm_width * (2 * group_m) * sizeof(scalar_type);
  } else if (group_m <= 32u && !fortran_vars.do_forces) {
    total_bytes += 32u * group_m * 2 * sizeof(scalar_type);
  } else {
    total_bytes += 2 * rmm_width * rmm_height * sizeof(scalar_type);
  }

  return total_bytes;
}

template <class scalar_type>
size_t PointGroup<scalar_type>::transient_work_in_gpu() const {
  const size_t pts = static_cast<size_t>(number_of_points);
  const size_t lda_p = static_cast<size_t>(COALESCED_DIMENSION(number_of_points));
  const size_t group_m = static_cast<size_t>(total_functions());
  const size_t single_matrix_bytes = lda_p * group_m * sizeof(scalar_type);
  const bool want_open_gemm =
      (fortran_vars.OPEN && fortran_vars.gga && group_m > 32u);

  // Peak VRAM inside compute_functions() for a non-cached group:
  // function_values (1x) + gradient_values (4x) + temporary hessian_values (8x,
  // freed immediately after transpose) + hessian_values_transposed (8x) + inputs.
  size_t cf_peak = single_matrix_bytes;
  if (fortran_vars.do_forces || fortran_vars.gga)
    cf_peak += 4 * single_matrix_bytes;
  if (fortran_vars.gga) {
    cf_peak += 8 * single_matrix_bytes;  // hessian_values_transposed
    if (!want_open_gemm)
      cf_peak += 8 * single_matrix_bytes;  // untransposed hessian_values
  }
  cf_peak += pts * 4 * sizeof(scalar_type) +
             static_cast<size_t>(COALESCED_DIMENSION(group_m)) *
                 MAX_CONTRACTIONS * 2 * sizeof(scalar_type) +
             2 * group_m * sizeof(unsigned int);

  // Shared per-device GpuDeviceScratch peak for this group.
  const size_t spins = fortran_vars.OPEN ? 2u : 1u;
  const size_t block_height =
      (group_m + 2 * DENSITY_BLOCK_SIZE - 1) / (2 * DENSITY_BLOCK_SIZE);
  const size_t eff_bh =
      (want_open_gemm && block_height < 8u) ? 8u : block_height;
  size_t scratch_bytes = 0;
  // partial_densities (1) + dxyz (4) + dd1 (4) + dd2 (4) = 13 scalars per spin
  scratch_bytes += spins * 13 * lda_p * eff_bh * sizeof(scalar_type);
  // factors + optional energy
  scratch_bytes += (spins + 1) * pts * sizeof(scalar_type);
  // rmm_output[_ab]
  const size_t rmm_width = static_cast<size_t>(COALESCED_DIMENSION(group_m));
  scratch_bytes += spins * rmm_width * group_m * sizeof(scalar_type);
  // rmm_scaled_scratch for multi-block cuBLAS update_rmm
  if ((group_m + RMM_BLOCK_SIZE_XY - 1) / RMM_BLOCK_SIZE_XY > 1) {
    scratch_bytes += spins * single_matrix_bytes;
  }

  // Optional forces temporaries (wmat + rdmpp or dd_gpu).
  size_t forces_bytes = 0;
  if (fortran_vars.do_forces) {
    if (!fortran_vars.OPEN && pts >= 1024u && group_m >= 32u) {
      forces_bytes += group_m * group_m * sizeof(scalar_type) +
                      single_matrix_bytes;  // rdmpp + wmat
    } else {
      forces_bytes += spins * lda_p * static_cast<size_t>(total_nucleii()) *
                      4 * sizeof(scalar_type);  // dd_gpu[_a/_b]
    }
    forces_bytes +=
        spins * static_cast<size_t>(total_nucleii()) * 4 * sizeof(scalar_type);
  }

  // Optional Becke / CDFT temporaries.
  size_t becke_bytes = 0;
  if (fortran_vars.becke) {
    becke_bytes +=
        (spins + 1) * static_cast<size_t>(fortran_vars.atoms) * pts *
        sizeof(scalar_type);
  }

  // Peak during solve_closed / solve_opened (including non-cached group arrays).
  const size_t group_resident = size_in_gpu();
  const size_t solve_peak =
      group_resident + scratch_bytes + forces_bytes + becke_bytes;
  // Also account for compute_functions peak + already-allocated shared scratch
  // (from a prior group in the same iteration).
  return std::max(cf_peak + scratch_bytes, solve_peak);
}

template<class scalar_type>
PointGroup<scalar_type>::~PointGroup<scalar_type>() {
}

template <class scalar_type>
PointGroupCPU<scalar_type>::~PointGroupCPU<scalar_type>() {
  deallocate();
}

template <class scalar_type>
void PointGroupCPU<scalar_type>::deallocate() {
  function_values.deallocate();
  rho_values.deallocate();
  gX.deallocate();
  gY.deallocate();
  gZ.deallocate();
  hPX.deallocate();
  hPY.deallocate();
  hPZ.deallocate();
  hIX.deallocate();
  hIY.deallocate();
  hIZ.deallocate();
  function_values_transposed.deallocate();
}

template <class scalar_type>
void PointGroupGPU<scalar_type>::deallocate() {
#if GPU_KERNELS
  gpu_invalidate_td_graph();
#endif
  if (this->inGlobal) {
    if (this->cached_gpu_bytes > 0) {
      GlobalMemoryPool::dealloc(this->cached_gpu_bytes, current_device);
      this->cached_gpu_bytes = 0;
    }
    this->inGlobal = false;
  }
  function_values.deallocate();
  gradient_values.deallocate();
  hessian_values_transposed.deallocate();
  function_values_transposed_cached.deallocate();
  gradient_values_transposed_cached.deallocate();
  this->open_gemm_layout = false;
  rmm_accum_gpu.deallocate();
  dxyz_accum_gpu.deallocate();
  point_weights_gpu_cached.deallocate();
  rmm_bigs_gpu.deallocate();
  rmm_rows_gpu.deallocate();
  rmm_cols_gpu.deallocate();
  rmm_local_to_big_gpu.deallocate();
  rdm_local_dev_a_cached.deallocate();
  rdm_local_dev_b_cached.deallocate();
  rdm_local_dev_ab_cached.deallocate();
#if GPU_KERNELS
  gpu_release_group_rmm_texture(this->cached_tex,   this->cached_tex_src);
  gpu_release_group_rmm_texture(this->cached_tex_b, this->cached_tex_src_b);
  this->cached_rmm_w = 0;
  this->cached_rmm_h = 0;
#endif
}

template <class scalar_type>
PointGroupGPU<scalar_type>::~PointGroupGPU<scalar_type>() {
  deallocate();
}

void Partition::compute_functions(bool forces, bool gga) {
  Timer t1;
  t1.start_and_sync();

#pragma omp parallel for schedule(guided, 8)
  for (uint i = 0; i < cubes.size(); i++) {
    if (!cubes[i]->is_big_group()) cubes[i]->compute_functions(forces, gga);
  }

#pragma omp parallel for schedule(guided, 8)
  for (uint i = 0; i < spheres.size(); i++) {
    if (!spheres[i]->is_big_group()) spheres[i]->compute_functions(forces, gga);
  }

  t1.stop_and_sync();
  if (timer_single) cout << "Functions: " << t1 << endl;
}

void Partition::clear() {
  for (uint i = 0; i < cubes.size(); i++) delete cubes[i];
  for (uint i = 0; i < spheres.size(); i++) delete spheres[i];
  cubes.clear();
  spheres.clear();
  work.clear();
#if GPU_KERNELS
  gpu_clear_device_scratch();
#endif
}

void Partition::rebalance(vector<double>& times, vector<double>& finishes) {
  // device 0 = CPU bins, device 1 = GPU bins.
  const int kDeviceClasses = 2;
  const int kRebalanceRounds = 5;
  const double kImbalanceTolerance = 0.02;  // stop when skew < 2% of finish time
  for (int device = 0; device < kDeviceClasses; device++) {
    if (device == 0 && cpu_threads < 2) continue;
    if (device == 1 && gpu_threads < 2) continue;
    for (int rondas = 0; rondas < kRebalanceRounds; rondas++) {
      int largest = 0;
      int smallest = 0;

      if (device == 0) {
        largest =
            std::max_element(finishes.begin(), finishes.end() - gpu_threads) -
            finishes.begin();
        smallest =
            std::min_element(finishes.begin(), finishes.end() - gpu_threads) -
            finishes.begin();
      } else {
        largest =
            std::max_element(finishes.begin() + cpu_threads, finishes.end()) -
            finishes.begin();
        smallest =
            std::min_element(finishes.begin() + cpu_threads, finishes.end()) -
            finishes.begin();
      }

      double diff = finishes[largest] - finishes[smallest];

      if (largest != smallest && work[largest].size() > 1) {
        double lt = finishes[largest];
        double moved = 0;
        while (diff / lt >= kImbalanceTolerance) {
          int mini = -1;
          double currentmini = diff;
          for (uint i = 0; i < work[largest].size(); i++) {
            int ind = work[largest][i];
            if (times[ind] > diff / 2) continue;
            double cost = times[ind];
            if (currentmini > diff - 2 * cost) {
              currentmini = diff - 2 * cost;
              mini = i;
            }
          }

          if (mini == -1) {
            // printf("Nothing more to swap!\n");
            break;
          }

          int topass = mini;
          int workindex = work[largest][topass];

          // printf("Swapping %d from %d to %d\n", work[largest][topass],
          // largest, smallest);

          if (device == 1) {
            if (workindex < (int)cubes.size())
              cubes[workindex]->deallocate();
            else
              spheres[workindex - cubes.size()]->deallocate();
          }

          work[smallest].push_back(work[largest][topass]);
          work[largest].erase(work[largest].begin() + topass);

          diff -= 2 * times[workindex];
          moved += times[workindex];
        }
        finishes[largest] -= moved;
        finishes[smallest] += moved;
      }
    }
  }
}

void Partition::solve(Timers& timers, bool compute_rmm, bool lda,
                      bool compute_forces, bool compute_energy,
                      double* fort_energy_ptr, double* fort_forces_ptr,
                      bool OPEN) {
  double energy = 0.0;

#if GPU_KERNELS
  // Fast direct path for single-GPU-bin open-shell RMM solves (dominant hot
  // path in RT-TDDFT and open-shell SCF): avoids per-step heap allocations,
  // Timer syscalls, OpenMP dispatch, and double-copying the downloaded Fock
  // buffer. Becke atomic densities are never computed on RMM passes.
  if (OPEN && compute_rmm && !compute_forces &&
      !(cdft_vars.do_chrg || cdft_vars.do_spin) &&
      gpu_threads == 1) {
    const uint gpu_slot = static_cast<uint>(cpu_threads);
    bool only_gpu_bin = (gpu_slot < work.size() && !work[gpu_slot].empty());
    for (uint i = 0; only_gpu_bin && i < work.size(); i++) {
      if (i != gpu_slot && !work[i].empty()) only_gpu_bin = false;
    }
    if (only_gpu_bin) {
      const unsigned int rmm_global_size =
          fortran_vars.m * (fortran_vars.m + 1) / 2;
      const uint ncubes = static_cast<uint>(cubes.size());
      // When there is a single small-m GPU group (e.g. RT-TDDFT merged cube),
      // fuse global Fock zeroing and zero-copy mapped RDM reads straight into
      // gpu_gather_rdm_open_vec2 — eliminating both cudaMemsetAsync and
      // cudaMemcpyAsync H2D from the critical path.
      bool fused_entry = false;
      if (!compute_energy && work[gpu_slot].size() == 1 &&
          rmm_global_size <= 1024) {
        const int ind0 = work[gpu_slot][0];
        PointGroup<base_scalar_type>* g0 =
            (ind0 >= (int)ncubes) ? spheres[ind0 - ncubes] : cubes[ind0];
        PointGroupGPU<base_scalar_type>* g0_gpu =
            static_cast<PointGroupGPU<base_scalar_type>*>(g0);
        if (gpu_try_solve_opened_single_graph(
                g0_gpu,
                fortran_vars.rmm_dens_a.data, fortran_vars.rmm_dens_b.data,
                fortran_vars.rmm_output_a.data, fortran_vars.rmm_output_b.data,
                rmm_global_size, lda)) {
          *fort_energy_ptr = 0.0;
          return;
        }
        if (g0->total_functions() <= 32 && !g0->rmm_bigs.empty()) {
          fused_entry = gpu_prepare_fused_open_step(
              fortran_vars.rmm_dens_a.data, fortran_vars.rmm_dens_b.data,
              rmm_global_size);
        }
      }
      if (!fused_entry) {
        gpu_scatter_zero_global_fock(rmm_global_size, true);
        gpu_upload_global_rdm(nullptr,
                              fortran_vars.rmm_dens_a.data,
                              fortran_vars.rmm_dens_b.data,
                              rmm_global_size, true);
      }
      if (compute_energy) {
        gpu_zero_global_energy();
      }
      Timers ts;
      CDFTVars cdft_off;
      cdft_off.do_chrg = false;
      cdft_off.do_spin = false;
      double dummy_energy = 0.0;
      for (uint j = 0; j < work[gpu_slot].size(); j++) {
        const int ind = work[gpu_slot][j];
        if (ind >= (int)ncubes) {
          spheres[ind - ncubes]->solve_opened(
              ts, true, lda, false, compute_energy, dummy_energy,
              fort_forces_ms[gpu_slot], rmm_outputs_a[gpu_slot],
              rmm_outputs_b[gpu_slot], becke_dens[gpu_slot],
              becke_spin[gpu_slot], cdft_off);
        } else {
          cubes[ind]->solve_opened(
              ts, true, lda, false, compute_energy, dummy_energy,
              fort_forces_ms[gpu_slot], rmm_outputs_a[gpu_slot],
              rmm_outputs_b[gpu_slot], becke_dens[gpu_slot],
              becke_spin[gpu_slot], cdft_off);
        }
      }
      if (fused_entry) gpu_clear_fused_open_step();
      gpu_scatter_download_and_add_global_fock_open(
          fortran_vars.rmm_output_a.data,
          fortran_vars.rmm_output_b.data,
          rmm_global_size);
      *fort_energy_ptr = compute_energy ? gpu_download_global_energy() : 0.0;
      if (std::isnan(*fort_energy_ptr)) {
        std::cerr << "ERROR: g2g energy diverged to NaN; aborting." << std::endl;
        cudaDeviceReset();
        exit(1);
      }
      return;
    }
  }
#endif

  Timer smallgroups, biggroups;

#if GPU_KERNELS
  bool has_gpu_work = false;
  if (gpu_threads > 0) {
    for (uint i = cpu_threads; i < work.size(); i++) {
      if (!work[i].empty()) {
        has_gpu_work = true;
        break;
      }
    }
  }
  // Zero the GPU-side packed Fock buffer(s) once before the parallel region.
  // Each PointGroupGPU::solve_* will atomicAdd its local Fock contribution
  // into this shared buffer via gpu_scatter_rmm; we download it after the
  // parallel region.
  if (compute_rmm && has_gpu_work) {
    const unsigned int rmm_global_size =
        fortran_vars.m * (fortran_vars.m + 1) / 2;
    gpu_scatter_zero_global_fock(rmm_global_size, OPEN);
  }
  bool use_gpu_scalar_energy = false;
  if (compute_energy && has_gpu_work) {
#if USE_LIBXC
    use_gpu_scalar_energy = !fortran_vars.use_libxc;
#else
    use_gpu_scalar_energy = true;
#endif
    if (use_gpu_scalar_energy) {
      gpu_zero_global_energy();
    }
  }
  // Upload the global packed-triangular P matrix once per solve(). Each
  // PointGroupGPU::solve_* then runs an on-GPU gather to build its per-group
  // local_rdm scratch, eliminating the per-group CPU pack + Host→Array
  // round-trip.
  if (has_gpu_work) {
    const unsigned int rmm_global_size =
        fortran_vars.m * (fortran_vars.m + 1) / 2;
    if (OPEN) {
      gpu_upload_global_rdm(nullptr,
                            fortran_vars.rmm_dens_a.data,
                            fortran_vars.rmm_dens_b.data,
                            rmm_global_size, true);
    } else {
      gpu_upload_global_rdm(fortran_vars.rmm_input_ndens1.data,
                            nullptr, nullptr,
                            rmm_global_size, false);
    }
  }
#endif

  // Collect non-empty work bins. When only a single bin has work (e.g.
  // TD-merged single-cube GPU partition, or any GPU-only partition), bypass
  // OpenMP entirely: running directly on the calling thread avoids spawning/
  // waking idle worker threads and prevents libgomp from calling
  // pthread_create/exit every step when omp_set_num_threads() < work.size()
  // (which previously forced per-step CUDA TLS init on a fresh GPU thread).
  vector<uint> active_bins;
  active_bins.reserve(work.size());
  for (uint i = 0; i < work.size(); i++) {
    if (!work[i].empty()) {
      active_bins.push_back(i);
    } else {
      next[i] = 0.0;
    }
  }

  auto run_bin = [&](uint i) -> double {
#if GPU_KERNELS
    const bool gpu_thread = (i >= (uint)cpu_threads);
    if (gpu_thread && gpu_threads > 1) {
      CUDA_CHECK(cudaSetDevice(i - cpu_threads));
    }
#else
    const bool gpu_thread = false;
#endif
    double local_energy = 0;

    Timers ts;
    Timer t;
    t.start_and_sync();

    if (compute_forces) fort_forces_ms[i].zero();
    // GPU groups scatter directly into s_global_fock[_a/_b]_dev and never
    // touch host rmm_outputs[i]; only CPU bins need host accumulators zeroed.
    if (compute_rmm && !gpu_thread) {
      if (OPEN) {
        rmm_outputs_a[i].zero();
        rmm_outputs_b[i].zero();
      } else {
        rmm_outputs[i].zero();
      }
    }

    if (compute_energy && !compute_rmm && fortran_vars.becke) {
      becke_dens[i].zero();
      if (fortran_vars.OPEN) becke_spin[i].zero();
    }

    // Skip the critical-section deep-copy when CDFT is off; consumers only
    // read past these two flags when one is set.
    CDFTVars cdft_vars_local;
    if (cdft_vars.do_chrg || cdft_vars.do_spin) {
      #pragma omp critical
      this->cdft_copy_to_local(cdft_vars_local);
    } else {
      cdft_vars_local.do_chrg = false;
      cdft_vars_local.do_spin = false;
    }

    for (uint j = 0; j < work[i].size(); j++) {
      int ind = work[i][j];
      Timer element;
      element.start_and_sync();
      HostMatrix<double> dummy_becke_dens;
      HostMatrix<double> dummy_becke_spin;
      HostMatrix<double>& b_dens =
          fortran_vars.becke ? becke_dens[i] : dummy_becke_dens;
      HostMatrix<double>& b_spin =
          (fortran_vars.becke && OPEN) ? becke_spin[i] : dummy_becke_spin;
      if (OPEN) {
        if (ind >= cubes.size()) {
          spheres[ind - cubes.size()]->solve_opened(
              ts, compute_rmm, lda, compute_forces, compute_energy,
              local_energy, fort_forces_ms[i],
              rmm_outputs_a[i], rmm_outputs_b[i], b_dens, b_spin,
              cdft_vars_local);
        } else {
          cubes[ind]->solve_opened(
              ts, compute_rmm, lda, compute_forces, compute_energy,
              local_energy, fort_forces_ms[i],
              rmm_outputs_a[i], rmm_outputs_b[i], b_dens, b_spin,
              cdft_vars_local);
        }
      } else {
        if (ind >= cubes.size()) {
          spheres[ind - cubes.size()]->solve_closed(
              ts, compute_rmm, lda, compute_forces, compute_energy,
              local_energy, fort_forces_ms[i], 1, rmm_outputs[i], b_dens,
              cdft_vars_local);
        } else {
          cubes[ind]->solve_closed(ts, compute_rmm, lda, compute_forces,
                                   compute_energy, local_energy,
                                   fort_forces_ms[i], 1, rmm_outputs[i],
                                   b_dens, cdft_vars_local);
        }
      }

      element.stop_and_sync();
      timeforgroup[ind] = element.getTotal();
    }
    t.stop_and_sync();

    next[i] = t.getTotal();
    return local_energy;
  };

  if (active_bins.size() == 1) {
    energy = run_bin(active_bins[0]);
  } else if (active_bins.size() > 1) {
#pragma omp parallel for num_threads(static_cast<int>(active_bins.size())) \
    schedule(static) reduction(+ : energy)
    for (uint a = 0; a < active_bins.size(); a++) {
      energy += run_bin(active_bins[a]);
    }
  }

  Timer enditer;
  enditer.start();
  if (active_bins.size() > 1) rebalance(timeforgroup, next);
  if (compute_forces) {
    FortranMatrix<double> fort_forces_out(fort_forces_ptr, fortran_vars.atoms,
                                          3, fortran_vars.max_atoms);
    for (uint a = 0; a < active_bins.size(); a++) {
      const uint k = active_bins[a];
      for (int i = 0; i < fortran_vars.atoms; i++) {
        for (int j = 0; j < 3; j++) {
          fort_forces_out(i, j) += fort_forces_ms[k](i, j);
        }
      }
    }
  }

  if (compute_rmm) {
#if GPU_KERNELS
    // Download per-iteration GPU-side packed Fock into the first GPU-thread
    // slot of rmm_outputs. The accumulation loop below sums only active CPU
    // bins plus this GPU slot into fortran_vars.rmm_output[_a/_b].
    const uint gpu_slot = static_cast<uint>(cpu_threads);
    if (has_gpu_work) {
      const unsigned int rmm_global_size =
          fortran_vars.m * (fortran_vars.m + 1) / 2;
      if (fortran_vars.OPEN) {
        gpu_scatter_download_global_fock_open(rmm_outputs_a[gpu_slot].data,
                                              rmm_outputs_b[gpu_slot].data,
                                              rmm_global_size);
      } else {
        gpu_scatter_download_global_fock(rmm_outputs[gpu_slot].data,
                                         rmm_global_size);
      }
    }
#endif
    if (fortran_vars.OPEN) {
      double* dst_a = fortran_vars.rmm_output_a.data;
      double* dst_b = fortran_vars.rmm_output_b.data;
      const int elements =
          fortran_vars.rmm_output_a.width * fortran_vars.rmm_output_a.height;
      const int elements_b =
          fortran_vars.rmm_output_b.width * fortran_vars.rmm_output_b.height;

      if (!(rmm_outputs_a.size() == rmm_outputs_b.size())) {
        std::cout << "ERROR in partition.solve: outputs A and B of different "
                     "size. \n";
      }

      if (!(elements == elements_b)) {
        std::cout << "ERROR in partition.solve: different number of elements A "
                     "and B.\n";
      }

      for (uint a = 0; a < active_bins.size(); a++) {
        const uint k = active_bins[a];
#if GPU_KERNELS
        if (k > gpu_slot) continue;
#endif
        const double* src_a = rmm_outputs_a[k].asArray();
        const double* src_b = rmm_outputs_b[k].asArray();
#if INTEL_COMP
#pragma ivdep
#pragma vector always
#endif
        for (int i = 0; i < elements; i++) {
          dst_a[i] += src_a[i];
          dst_b[i] += src_b[i];
        }
      }
#if GPU_KERNELS
      // Multi-GPU edge case: if gpu_slot itself had no work while a higher GPU
      // bin did, still accumulate the downloaded global GPU Fock at gpu_slot.
      if (has_gpu_work && work[gpu_slot].empty()) {
        const double* src_a = rmm_outputs_a[gpu_slot].asArray();
        const double* src_b = rmm_outputs_b[gpu_slot].asArray();
        for (int i = 0; i < elements; i++) {
          dst_a[i] += src_a[i];
          dst_b[i] += src_b[i];
        }
      }
#endif
    } else {
      double* dst = fortran_vars.rmm_output.data;
      const int elements =
          fortran_vars.rmm_output.width * fortran_vars.rmm_output.height;
      for (uint a = 0; a < active_bins.size(); a++) {
        const uint k = active_bins[a];
#if GPU_KERNELS
        if (k > gpu_slot) continue;
#endif
        const double* src = rmm_outputs[k].asArray();
#if INTEL_COMP
#pragma ivdep
#pragma vector always
#endif
        for (int i = 0; i < elements; i++) {
          dst[i] += src[i];
        }
      }
#if GPU_KERNELS
      if (has_gpu_work && work[gpu_slot].empty()) {
        const double* src = rmm_outputs[gpu_slot].asArray();
        for (int i = 0; i < elements; i++) {
          dst[i] += src[i];
        }
      }
#endif
    }
  }

  // Becke partitioning (energy-only/force passes only; never needed during SCF).
  if (compute_energy && !compute_rmm && fortran_vars.becke) {
    fortran_vars.becke_atom_dens.resize(fortran_vars.atoms);
    fortran_vars.becke_atom_dens.zero();
    for (int j = 0; j < fortran_vars.atoms; j++) {
      for (uint a = 0; a < active_bins.size(); a++) {
        fortran_vars.becke_atom_dens(j) += becke_dens[active_bins[a]](j);
      }
    }

    if (fortran_vars.OPEN) {
      fortran_vars.becke_atom_spin.resize(fortran_vars.atoms);
      fortran_vars.becke_atom_spin.zero();
      for (int j = 0; j < fortran_vars.atoms; j++) {
        for (uint a = 0; a < active_bins.size(); a++) {
          fortran_vars.becke_atom_spin(j) += becke_spin[active_bins[a]](j);
        }
      }
    }
  }

#if GPU_KERNELS
  if (use_gpu_scalar_energy) {
    energy += gpu_download_global_energy();
  }
#endif

  *fort_energy_ptr = energy;
  if (std::isnan(*fort_energy_ptr)) {
    std::cerr << "ERROR: g2g energy diverged to NaN; aborting." << std::endl;
#if GPU_KERNELS
    cudaDeviceReset();
#endif
    exit(1);
  }
}

#if FULL_DOUBLE
template class PointGroup<double>;
template class PointGroupCPU<double>;
#if GPU_KERNELS
template class PointGroupGPU<double>;
#endif
#else
template class PointGroup<float>;
template class PointGroupCPU<float>;
#if GPU_KERNELS
template class PointGroupGPU<float>;
#endif
#endif
}
