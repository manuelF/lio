#ifndef __G2G_COMMON_H__
#define __G2G_COMMON_H__

#include <stdexcept>
#include <sys/types.h>
#include <float.h>

#ifdef _DEBUG
#define _DBG(x) x
#else
#define _DBG(x)
#endif

#define MAX_CONTRACTIONS 13

/* Los block sizes deben ser multiplos de 16 */

#define FUNCTIONS_BLOCK_SIZE 128
#define WEIGHT_BLOCK_SIZE 128
#define RMM_BLOCK_SIZE_XY 16

#define DENSITY_BATCH_SIZE 128
#define DENSITY_ACCUM_BLOCK_SIZE 128
#define DENSITY_BLOCK_SIZE 64

#define DENSITY_DERIV_BLOCK_SIZE 128
#define DENSITY_DERIV_BATCH_SIZE 128
#define DENSITY_DERIV_BATCH_SIZE2 128

#define FORCE_BLOCK_SIZE 256

// Upper bound on QM atoms: bounded by CUDA's 64 KB __constant__ memory bank
// (gpu_atom_positions + gpu_atom_Z: 16 B/atom hybrid, 28 B/atom double).
#if FULL_DOUBLE
#define MAX_ATOMS 1536
#else
#define MAX_ATOMS 3072
#endif

#define COMPUTE_RMM 0
#define COMPUTE_ENERGY_ONLY 1
#define COMPUTE_ENERGY_FORCE 2
#define COMPUTE_FORCE_ONLY 3
#define COMPUTE_RMM_ENERGY 4
#endif

#if FULL_DOUBLE
   #define MIN_PRECISION DBL_MIN
#else
   #define MIN_PRECISION FLT_MIN
#endif
