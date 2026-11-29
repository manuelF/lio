/* CPU-only build stubs for the cuSOLVER DSYEVD GPU offload
 * (see cuda/gpu_dsyevd.cu). Reports ok=0 so matrix_diagon_dsyevd always runs
 * on the CPU.
 */
#ifndef GPU_KERNELS
extern "C" {
void g2g_gpu_dsyevd_(int*, double*, double*, int* ok) { *ok = 0; }
void g2g_gpu_dsyevd_finalize_(void) {}
}
#endif
