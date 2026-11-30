#ifndef __COULOMB_H__
#define __COULOMB_H__

#include <cstdint>
#include <vector>
#include <set>
#include <algorithm>
#include <iostream>
#include "../scalar_vector_types.h"
#include "../timer.h"
#include "os_integral.h"

namespace AINT {

template <class scalar_type>
class CoulombIntegral {
 public:
  //
  // Common data
  //
  OSIntegral<scalar_type>& os_int;

  //
  // On host
  //
  uint s_end;
  uint p_offset, p_end;
  uint d_offset, d_end;
  uint input_size;

  std::vector<uint> input_ind_cpu;

#if GPU_KERNELS
  //
  // On device
  //
  G2G::CudaMatrix<scalar_type> fit_dens_dev;

  // Coulomb-only input for O-S integral evaluation
  G2G::CudaMatrix<G2G::vec_type<scalar_type, 2> > factor_ac_dens_dev;
  G2G::CudaMatrix<G2G::vec_type<scalar_type, 3> > nuc_dens_dev;
  G2G::CudaMatrix<uint> nuc_ind_dens_dev;
  G2G::CudaMatrix<double> rc_partial_dev;
  size_t aux_pool_reserved = 0;
  uint64_t aux_pool_gen = 0;
  size_t out_pool_reserved = 0;
  uint64_t out_pool_gen = 0;
#endif

  //
  // Functions
  //
  CoulombIntegral(OSIntegral<scalar_type>& _os_int) : os_int(_os_int) {}

  // Allocate Coulomb auxiliary basis on GPU
  // (Needs to be done only once)
  bool load_aux_basis(void);

  // Allocate Coulomb-only input on GPU
  bool load_input(void);
  bool alloc_output(void);

  // Main kernel calls
  void compute_rc(double* rc_out);
  void set_fit_density(const double* af_in);
  void calc_fock(double& Es);
  void calc_gradient(double* qm_forces, bool cpu_fit_dens);

  void clear(void);
};
}

#endif
