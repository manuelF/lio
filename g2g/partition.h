#ifndef __CUBES_H__
#define __CUBES_H__

#include <vector>
#include <set>
#include <algorithm>
#include <iostream>
#include <omp.h>
#include <cstdio>
#include <utility>

#include "scalar_vector_types.h"
#include "timer.h"

#include "global_memory_pool.h"

using std::cout;
using std::endl;
using std::pair;

namespace G2G {
struct Timers {
  Timer rmm, density, forces, functions, density_derivs;
};

std::ostream& operator<<(std::ostream& io, const Timers& t);

/********************
 * Point information
 ********************/
struct Point {
  // atom_weights is a by-value sink: callers std::move a local in.
  Point(uint _atom, uint _shell, uint _point, double3 _position, double _weight,
        G2G::HostMatrix<double> _atom_weights)
      : atom(_atom),
        shell(_shell),
        point(_point),
        position(_position),
        weight(_weight),
        atom_weights(std::move(_atom_weights)) {}

  uint atom, shell, point;
  double3 position;
  double weight;
  G2G::HostMatrix<double> atom_weights;
};

enum FunctionType { FUNCTION_S = 1, FUNCTION_P = 3, FUNCTION_D = 6 };

template <class scalar_type>
class PointGroup {
 public:
  PointGroup(void)
      : number_of_points(0),
        s_functions(0),
        p_functions(0),
        d_functions(0),
        inGlobal(false) {}
  virtual ~PointGroup(void);
  virtual void deallocate() = 0;
  std::vector<Point> points;
  uint number_of_points;
  uint s_functions, p_functions, d_functions;

  G2G::HostMatrixUInt func2global_nuc;  // size == total_functions_simple()
  G2G::HostMatrixUInt func2local_nuc;   // size == total_functions()

  std::vector<uint> local2global_func;  // size == total_functions_simple()
  std::vector<uint> local2global_nuc;   // size == total_nucleii()

  typedef vec_type<scalar_type, 2> vec_type2;
  typedef vec_type<scalar_type, 3> vec_type3;
  typedef vec_type<scalar_type, 4> vec_type4;
  long long cost() const;
  inline FunctionType small_function_type(uint f) const {
    if (f < s_functions)
      return FUNCTION_S;
    else if (f < s_functions + p_functions)
      return FUNCTION_P;
    else
      return FUNCTION_D;
  }
  // Las funciones totales, son totales del grupo, no las totales para todos los
  // grupos.
  inline uint total_functions(void) const {
    int v = s_functions + p_functions * 3 + d_functions * 6;
    return v;
  }
  inline uint total_functions_simple(void) const {
    return local2global_func.size();
  }  // == s_functions + p_functions + d_functions
  inline uint total_nucleii(void) const { return local2global_nuc.size(); }
  inline bool has_nucleii(uint atom) const {
    return (std::find(local2global_nuc.begin(), local2global_nuc.end(), atom) !=
            local2global_nuc.end());
  }

  virtual void get_rmm_input(G2G::HostMatrix<scalar_type>& rmm_input,
                             FortranMatrix<double>& source) const = 0;
  virtual void get_rmm_input(G2G::HostMatrix<scalar_type>& rmm_input) const = 0;
  virtual void get_rmm_input(
      G2G::HostMatrix<scalar_type>& rmm_input_a,
      G2G::HostMatrix<scalar_type>& rmm_input_b) const = 0;

  void add_rmm_output(const G2G::HostMatrix<scalar_type>& rmm_output,
                      FortranMatrix<double>& target) const;
  void add_rmm_output(const G2G::HostMatrix<scalar_type>& rmm_output) const;
  void add_rmm_output(const G2G::HostMatrix<scalar_type>& rmm_output,
                      G2G::HostMatrix<double>& rmm_destination) const;

  void add_rmm_output_a(const G2G::HostMatrix<scalar_type>& rmm_output) const;
  void add_rmm_output_b(const G2G::HostMatrix<scalar_type>& rmm_output) const;
  void add_rmm_open_output(
      const G2G::HostMatrix<scalar_type>& rmm_output_a,
      const G2G::HostMatrix<scalar_type>& rmm_output_b) const;

  void compute_nucleii_maps(void);

  void add_point(const Point& p);
  virtual void compute_weights(void) = 0;

  virtual bool is_big_group() const = 0;
  void compute_indexes();
  std::vector<uint> rmm_rows;
  std::vector<uint> rmm_cols;
  std::vector<uint> rmm_bigs;
  virtual void compute_functions(bool forces, bool gga) = 0;

  virtual void solve_opened(Timers& timers, bool compute_rmm, bool lda,
                            bool compute_forces, bool compute_energy,
                            double& energy, double&, double&, double&, double&,
                            HostMatrix<double>&, HostMatrix<double>&,
                            HostMatrix<double>&, HostMatrix<double>&,
                            HostMatrix<double>&, CDFTVars&) = 0;

  virtual void solve_closed(Timers& timers, bool compute_rmm, bool lda,
                            bool compute_forces, bool compute_energy,
                            double& energy, HostMatrix<double>&, int,
                            HostMatrix<double>&, HostMatrix<double>&, CDFTVars&) = 0;

  virtual void solve(Timers& timers, bool compute_rmm, bool lda,
                     bool compute_forces, bool compute_energy, double& energy,
                     double&, double&, double&, double&, HostMatrix<double>&,
                     int, HostMatrix<double>&, bool) = 0;

  virtual void lr_closed_init() = 0;
  virtual void solve_closed_lr(double* T, HostMatrix<double>& Fock) = 0;
  virtual void solve_3rd_der(double* Tmat,HostMatrix<double>& Fock,int DER) = 0;
  virtual void solve_for_exc(double* P,double* V,HostMatrix<double>& F, int met) = 0;
  virtual void calc_W_mat(HostMatrix<double>& , CDFTVars& ) = 0;

  bool is_significative(FunctionType, double exponent, double coeff, double d2);

  void assign_functions_as_sphere(uint, double, const std::vector<double>&,
                                  const std::vector<double>&);
  void assign_functions_as_cube(const double3&, const std::vector<double>&,
                                const std::vector<double>&);
  void assign_functions(HostMatrix<double>, const std::vector<double>&,
                        const std::vector<double>&);

  bool operator<(const PointGroup<scalar_type>& T) const;
  size_t size_in_gpu() const;
  int elements() const;

  bool inGlobal;
};

template <class scalar_type>
class PointGroupCPU : public PointGroup<scalar_type> {
 public:
  virtual ~PointGroupCPU(void);
  virtual void deallocate();
  virtual void compute_functions(bool, bool);
  virtual void compute_weights(void);
  void output_cost() const;
  bool is_big_group() const;
  virtual void get_rmm_input(G2G::HostMatrix<scalar_type>& rmm_input,
                             FortranMatrix<double>& source) const;
  virtual void get_rmm_input(G2G::HostMatrix<scalar_type>& rmm_input) const;
  virtual void get_rmm_input(G2G::HostMatrix<scalar_type>& rmm_input_a,
                             G2G::HostMatrix<scalar_type>& rmm_input_b) const;
  virtual void solve_opened(Timers& timers, bool compute_rmm, bool lda,
                            bool compute_forces, bool compute_energy,
                            double& energy, double&, double&, double&, double&,
                            HostMatrix<double>&, HostMatrix<double>&,
                            HostMatrix<double>&, HostMatrix<double>&,
                            HostMatrix<double>&, CDFTVars&);

  virtual void solve_closed(Timers& timers, bool compute_rmm, bool lda,
                            bool compute_forces, bool compute_energy,
                            double& energy, HostMatrix<double>&, int,
                            HostMatrix<double>&, HostMatrix<double>&, CDFTVars&);

  virtual void solve(Timers& timers, bool compute_rmm, bool lda,
                     bool compute_forces, bool compute_energy, double& energy,
                     double&, double&, double&, double&, HostMatrix<double>&,
                     int, HostMatrix<double>&, bool);

  virtual void get_tred_input(G2G::HostMatrix<scalar_type>& tre_input,G2G::HostMatrix<double>& source) const;
  virtual void lr_closed_init();
  virtual void solve_closed_lr(double* T,HostMatrix<double>& Fock);
  virtual void solve_3rd_der(double* Tmat,HostMatrix<double>& Fock,int DER);
  virtual void solve_for_exc(double* P,double* V,HostMatrix<double>& F,int met);
  virtual void calc_W_mat(HostMatrix<double>&, CDFTVars&);

  typedef vec_type<scalar_type, 2> vec_type2;
  typedef vec_type<scalar_type, 3> vec_type3;
  typedef vec_type<scalar_type, 4> vec_type4;
  G2G::HostMatrix<scalar_type> function_values;
  G2G::HostMatrix<scalar_type> rho_values;
  G2G::HostMatrix<scalar_type> gX, gY, gZ;
  G2G::HostMatrix<scalar_type> hIX, hIY, hIZ;
  G2G::HostMatrix<scalar_type> hPX, hPY, hPZ;
  G2G::HostMatrix<scalar_type> function_values_transposed;
  // Reused scratch for batched GGA density outputs (10 vectors per spin),
  // sized to the group's point count. Avoids per-iteration heap churn.
  std::vector<scalar_type> density_scratch_a, density_scratch_b;

  // Rho linear-search endpoint reuse: cached grid densities (10 vectors each:
  // pd + 9 gradient/hessian terms) at the two endpoint density matrices
  // lambda=0 and lambda=1. Because the grid density is linear in the density
  // matrix, every intermediate-lambda energy eval blends these instead of
  // recomputing the O(npoints*m^2) contraction. _b buffers used for open shell.
  std::vector<scalar_type> ls_d0a, ls_d1a, ls_d0b, ls_d1b;
  // Compute the 10 density-output vectors for `rmm_input` into `out` (10*np).
  void ls_compute_density(const HostMatrix<scalar_type>& rmm_input,
                          std::vector<scalar_type>& out);
  // Blend the cached endpoints at `lambda` and accumulate the XC energy for
  // this group's points (closed or open shell). Returns the group energy.
  double ls_energy_at_lambda(double lambda, bool open);
};

template<class scalar_type>
class PointGroupGPU: public PointGroup<scalar_type> {
  public:
    virtual ~PointGroupGPU(void);
    virtual void deallocate();
    virtual void compute_functions(bool, bool);
    virtual void compute_weights(void);
    bool is_big_group() const;
    virtual void get_rmm_input(G2G::HostMatrix<scalar_type>& rmm_input, FortranMatrix<double>& source) const;
    virtual void get_rmm_input(G2G::HostMatrix<scalar_type>& rmm_input) const;
    virtual void get_rmm_input(G2G::HostMatrix<scalar_type>& rmm_input_a, G2G::HostMatrix<scalar_type>& rmm_input_b) const;
    virtual void solve_opened(Timers& timers, bool compute_rmm, bool lda, bool compute_forces,
                              bool compute_energy, double& energy, double &, double &, double &, double &,
                              HostMatrix<double> &, HostMatrix<double> &, HostMatrix<double> &,
                              HostMatrix<double>&, HostMatrix<double>&, CDFTVars&);
    virtual void solve_closed(Timers& timers, bool compute_rmm, bool lda, bool compute_forces,
                              bool compute_energy, double& energy, HostMatrix<double> &, int,
                              HostMatrix<double> &, HostMatrix<double>&, CDFTVars& );

    virtual void solve(Timers& timers, bool compute_rmm, bool lda, bool compute_forces,
        bool compute_energy, double& energy, double &, double &, double &, double &,
        HostMatrix<double> &, int, HostMatrix<double> &, bool);

    virtual void get_tred_input(G2G::HostMatrix<scalar_type>& tre_input,G2G::HostMatrix<double>& source) const;
    virtual void lr_closed_init();
    virtual void solve_closed_lr(double* T,HostMatrix<double>& Fock);
    virtual void solve_3rd_der(double* Tmat,HostMatrix<double>& Fock,int DER);
    virtual void solve_for_exc(double* P,double* V,HostMatrix<double>& F,int met);
    virtual void calc_W_mat(HostMatrix<double>& , CDFTVars&);

    typedef vec_type<scalar_type,2> vec_type2;
    typedef vec_type<scalar_type,3> vec_type3;
    typedef vec_type<scalar_type,4> vec_type4;
    G2G::CudaMatrix<scalar_type> function_values;
    G2G::CudaMatrix<vec_type4> gradient_values;
    G2G::CudaMatrix<vec_type4> hessian_values_transposed;
    // Transposed views of function_values and gradient_values used by
    // gpu_compute_density (layout [m, coalesced_pts] instead of [coalesced_pts, m]).
    // Populated once in compute_functions() and reused across all subsequent
    // SCF iterations alongside the source matrices.
    G2G::CudaMatrix<scalar_type> function_values_transposed_cached;
    G2G::CudaMatrix<vec_type4>   gradient_values_transposed_cached;
    // Quadrature weights per point — constant across all SCF iterations,
    // uploaded once on first solve_*.
    G2G::CudaMatrix<scalar_type> point_weights_gpu_cached;
    G2G::CudaMatrix<scalar_type> rmm_accum_gpu;
    G2G::CudaMatrix< vec_type<scalar_type,4> > dxyz_accum_gpu;
    // Scratch buffer for the cuBLAS-based update_rmm path: holds
    // diag(factors) * function_values, sized identically to function_values
    // (lda = COALESCED_DIM(points), height = group_m). Allocated lazily on
    // first multi-block update_rmm call and reused across iterations.
    G2G::CudaMatrix<scalar_type> rmm_scaled_scratch;
    int current_device;

    // Device-side scatter indexes (lazy uploaded from host rmm_bigs/rows/cols
    // on the first solve_*; reused on every iteration). Used by the
    // gpu_scatter_rmm kernel to atomicAdd this group's local Fock into the
    // global packed Fock buffer maintained in cuda/iteration.cu.
    G2G::CudaMatrix<unsigned int> rmm_bigs_gpu;
    G2G::CudaMatrix<unsigned int> rmm_rows_gpu;
    G2G::CudaMatrix<unsigned int> rmm_cols_gpu;

    // Cached cudaArray + cudaTextureObject_t for the RMM-as-texture binding.
    // A cudaTextureObject_t bound directly to the gather output buffer via
    // cudaResourceTypePitch2D. Reused across SCF iterations and rebuilt only
    // when the underlying buffer pointer or dimensions change (cudaMallocAsync
    // may return a new ptr on resize). Stored as opaque types so partition.h
    // stays CUDA-free for non-GPU TUs.
    unsigned long long cached_tex = 0; // cudaTextureObject_t (uint64) or 0
    unsigned long long cached_tex_b = 0;
    unsigned int cached_rmm_w = 0;     // dims the cached texture was built for
    unsigned int cached_rmm_h = 0;
    void* cached_tex_src   = 0;        // device ptr backing cached_tex
    void* cached_tex_src_b = 0;        // device ptr backing cached_tex_b

    // Per-group cached scratch reused across SCF/TD iterations. Sizes depend
    // only on number_of_points and group_m (both constant for the lifetime
    // of the group), so resize() is a no-op after the first call. The _a
    // buffers serve closed-shell; open-shell uses both _a and _b plus
    // rmm_output_ab. Avoids ~10 cudaMallocAsync + cudaFreeAsync calls per
    // group per iteration.
    G2G::CudaMatrix<scalar_type>               partial_densities_a_cached;
    G2G::CudaMatrix<scalar_type>               partial_densities_b_cached;
    G2G::CudaMatrix< vec_type<scalar_type,4> > dxyz_a_cached;
    G2G::CudaMatrix< vec_type<scalar_type,4> > dd1_a_cached;
    G2G::CudaMatrix< vec_type<scalar_type,4> > dd2_a_cached;
    G2G::CudaMatrix< vec_type<scalar_type,4> > dxyz_b_cached;
    G2G::CudaMatrix< vec_type<scalar_type,4> > dd1_b_cached;
    G2G::CudaMatrix< vec_type<scalar_type,4> > dd2_b_cached;
    G2G::CudaMatrix<scalar_type>               factors_a_cached;
    G2G::CudaMatrix<scalar_type>               factors_b_cached;
    G2G::CudaMatrix<scalar_type>               energy_cached;
    G2G::CudaMatrix<scalar_type>               rmm_output_cached;     // closed-shell
    G2G::CudaMatrix<scalar_type>               rmm_output_ab_cached;  // open-shell fused [a|b]

    // Per-group dense scratch holding the local P submatrix fed to the
    // density-kernel texture. Populated each iteration by an on-GPU gather
    // from the global packed-triangular P (uploaded once per
    // Partition::solve), replacing the legacy CPU pack + Host→Array path.
    // Dimensions: width = COALESCED_DIMENSION(group_m), height = group_m +
    // DENSITY_BLOCK_SIZE.
    G2G::CudaMatrix<scalar_type> rdm_local_dev_a_cached;
    G2G::CudaMatrix<scalar_type> rdm_local_dev_b_cached;  // open-shell only
};

#if FULL_DOUBLE
typedef double base_scalar_type;
#else
typedef float base_scalar_type;
#endif

// =======Partition Class ========//

class Partition {
  public:
    void compute_work_partition();
    void clear(void);
    void regenerate(void);

    void solve(Timers& timers, bool compute_rmm,bool lda,bool compute_forces, bool compute_energy,
               double* fort_energy_ptr, double* fort_forces_ptr, bool OPEN);
    void compute_functions(bool forces, bool gga);
    // Rho linear-search endpoint reuse (CPU-only fast path). Returns 1 if the
    // fast path is usable (all groups CPU, no libxc), 0 to signal the caller to
    // fall back to per-lambda recompute. ls_set_endpoints caches the grid
    // densities at the two endpoint density matrices; ls_energy(lambda) blends
    // them and returns the total XC energy for that lambda.
    int ls_set_endpoints(double* p0a, double* p1a, double* p0b, double* p1b,
                         bool open);
    double ls_energy(double lambda, bool open);
    bool ls_open;  // spin mode of the currently cached LS endpoints
    void compute_Wmat_global(HostMatrix<double>& fort_Wmat);
    void rebalance(std::vector<double> &, std::vector<double> &);

    void lr_init();
    void cdft_copy_to_local(CDFTVars&);
    void solve_lr(double* T, double* F);
    void solve_Gxc(double* Tmat,double* F,int DER);
    void solveForcesExc(double* P,double* V,double* F,int met);

    std::vector<PointGroup<base_scalar_type>*> cubes;
    std::vector<PointGroup<base_scalar_type>*> spheres;

    std::vector< HostMatrix<double> > fort_forces_ms;
    std::vector< HostMatrix<double> > rmm_outputs;
    std::vector< HostMatrix<double> > rmm_outputs_a;
    std::vector< HostMatrix<double> > rmm_outputs_b;

    // For Becke partitioning
    std::vector< HostMatrix<double> > becke_dens;
    std::vector< HostMatrix<double> > becke_spin;

    std::vector< std::vector< int > > work;
    std::vector< double > next;
    std::vector< double > timeforgroup;

};

extern int MINCOST, THRESHOLD, SPLITPOINTS;
extern int cpu_threads, gpu_threads;
}

#endif
