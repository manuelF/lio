/*
 * Minimal POSIX C11 IPC client for the LIO-JAX AMBER `sander` bridge.
 *
 * Spawns a single persistent `python -m lio_jax.amber_server` child process
 * on `init_lio_amber` and exchanges coordinates, energies, and analytical
 * QM/MM forces over dedicated binary pipes (`--fd-in` / `--fd-out`), keeping
 * JAX/XLA warm on GPU across the entire AMBER MD trajectory.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <libgen.h>
#include <limits.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

enum {
    OP_OK = 0,
    OP_INIT = 1,
    OP_SCF = 2,
    OP_QM_FORCES = 3,
    OP_MM_FORCES = 4,
    OP_FINALIZE = 5,
    OP_ERR = 0xFFFFFFFFu
};

static pid_t g_child_pid = -1;
static int g_fd_to_child = -1;
static int g_fd_from_child = -1;
static int32_t g_natom = 0;
static int32_t g_nsol = 0;

static int write_exact(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, p + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int read_exact(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(fd, p + got, len - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        got += (size_t)n;
    }
    return 0;
}

static void send_frame(uint32_t opcode, const void *payload, uint32_t len) {
    uint32_t hdr[2] = {opcode, len};
    if (write_exact(g_fd_to_child, hdr, sizeof(hdr)) != 0 ||
        (len > 0 && write_exact(g_fd_to_child, payload, len) != 0)) {
        fprintf(stderr, "[liblio-g2g (JAX)] IPC write failed (opcode=%u)\n", opcode);
        exit(1);
    }
}

static void recv_frame(uint32_t *out_opcode, uint8_t **out_buf, uint32_t *out_len) {
    uint32_t hdr[2] = {0, 0};
    if (read_exact(g_fd_from_child, hdr, sizeof(hdr)) != 0) {
        fprintf(stderr, "[liblio-g2g (JAX)] IPC read header failed (worker died?)\n");
        exit(1);
    }
    *out_opcode = hdr[0];
    *out_len = hdr[1];
    if (hdr[1] > 0) {
        uint8_t *buf = (uint8_t *)malloc(hdr[1] + 1);
        if (!buf) {
            fprintf(stderr, "[liblio-g2g (JAX)] OOM allocating %u bytes\n", hdr[1]);
            exit(1);
        }
        if (read_exact(g_fd_from_child, buf, hdr[1]) != 0) {
            free(buf);
            fprintf(stderr, "[liblio-g2g (JAX)] IPC read payload failed (%u bytes)\n", hdr[1]);
            exit(1);
        }
        buf[hdr[1]] = '\0';
        *out_buf = buf;
    } else {
        *out_buf = NULL;
    }
}

static void expect_ok(uint8_t **out_buf, uint32_t *out_len) {
    uint32_t op = 0, len = 0;
    uint8_t *buf = NULL;
    recv_frame(&op, &buf, &len);
    if (op != OP_OK) {
        fprintf(stderr, "[liblio-g2g (JAX)] Worker error: %s\n",
                buf ? (const char *)buf : "(no message)");
        free(buf);
        exit(1);
    }
    if (out_buf) {
        *out_buf = buf;
    } else {
        free(buf);
    }
    if (out_len) *out_len = len;
}

static void resolve_paths(char *py_dir, size_t py_dir_sz, char *py_exe, size_t py_exe_sz) {
    py_dir[0] = '\0';
    py_exe[0] = '\0';

    /* 1. Locate directory containing this shared library: <repo>/py/amber_bridge/liblio-g2g.so */
    Dl_info info;
    if (dladdr((void *)&resolve_paths, &info) && info.dli_fname) {
        char so_real[PATH_MAX];
        if (realpath(info.dli_fname, so_real)) {
            char *bridge_dir = dirname(so_real);
            char *parent_py = dirname(bridge_dir);
            snprintf(py_dir, py_dir_sz, "%s", parent_py);
        }
    }

    if (py_dir[0] == '\0') {
        const char *liohome = getenv("LIOHOME");
        if (liohome && liohome[0] != '\0') {
            snprintf(py_dir, py_dir_sz, "%s/py", liohome);
        }
    }

    const char *env_py = getenv("LIO_JAX_PYTHON");
    if (env_py && env_py[0] != '\0') {
        snprintf(py_exe, py_exe_sz, "%s", env_py);
    } else if (py_dir[0] != '\0') {
        char cand[PATH_MAX + 32];
        snprintf(cand, sizeof(cand), "%s/.venv/bin/python", py_dir);
        if (access(cand, X_OK) == 0) {
            snprintf(py_exe, py_exe_sz, "%s", cand);
        }
    }
    if (py_exe[0] == '\0') {
        snprintf(py_exe, py_exe_sz, "python3");
    }
}

static void cleanup_child(void) {
    if (g_fd_to_child >= 0) {
        close(g_fd_to_child);
        g_fd_to_child = -1;
    }
    if (g_fd_from_child >= 0) {
        close(g_fd_from_child);
        g_fd_from_child = -1;
    }
    if (g_child_pid > 0) {
        int status = 0;
        waitpid(g_child_pid, &status, 0);
        g_child_pid = -1;
    }
}

static void start_worker(void) {
    if (g_child_pid > 0) return;

    int p_to_child[2];
    int p_from_child[2];
    if (pipe(p_to_child) != 0 || pipe(p_from_child) != 0) {
        perror("[liblio-g2g (JAX)] pipe");
        exit(1);
    }

    char py_dir[PATH_MAX];
    char py_exe[PATH_MAX];
    resolve_paths(py_dir, sizeof(py_dir), py_exe, sizeof(py_exe));

    pid_t pid = fork();
    if (pid < 0) {
        perror("[liblio-g2g (JAX)] fork");
        exit(1);
    }
    if (pid == 0) {
        /* Child process */
        close(p_to_child[1]);
        close(p_from_child[0]);

        if (py_dir[0] != '\0') {
            const char *old_pp = getenv("PYTHONPATH");
            char new_pp[PATH_MAX * 2];
            if (old_pp && old_pp[0] != '\0') {
                snprintf(new_pp, sizeof(new_pp), "%s:%s", py_dir, old_pp);
            } else {
                snprintf(new_pp, sizeof(new_pp), "%s", py_dir);
            }
            setenv("PYTHONPATH", new_pp, 1);

            if (!getenv("JAX_COMPILATION_CACHE_DIR")) {
                char cache_dir[PATH_MAX + 32];
                snprintf(cache_dir, sizeof(cache_dir), "%s/.jax-cache", py_dir);
                setenv("JAX_COMPILATION_CACHE_DIR", cache_dir, 1);
            }
        }
        if (!getenv("XLA_PYTHON_CLIENT_PREALLOCATE")) {
            setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false", 1);
        }
        /* Avoid OpenBLAS 16+-thread futex spin-wait thrashing alongside XLA/CUDA threads */
        if (!getenv("OPENBLAS_NUM_THREADS")) {
            setenv("OPENBLAS_NUM_THREADS", "4", 1);
        }

        char fd_in_str[32], fd_out_str[32];
        snprintf(fd_in_str, sizeof(fd_in_str), "%d", p_to_child[0]);
        snprintf(fd_out_str, sizeof(fd_out_str), "%d", p_from_child[1]);

        char *argv[] = {
            py_exe,
            "-m",
            "lio_jax.interfaces.amber_server",
            "--fd-in",
            fd_in_str,
            "--fd-out",
            fd_out_str,
            NULL
        };
        execvp(py_exe, argv);
        fprintf(stderr, "[liblio-g2g (JAX)] execvp(%s) failed: %s\n", py_exe, strerror(errno));
        _exit(127);
    }

    /* Parent process */
    close(p_to_child[0]);
    close(p_from_child[1]);
    g_child_pid = pid;
    g_fd_to_child = p_to_child[1];
    g_fd_from_child = p_from_child[0];
    atexit(cleanup_child);
}

static void json_append_escaped(char **dst, size_t *cap, size_t *len, const char *s) {
    size_t slen = strlen(s);
    size_t need = *len + slen * 2 + 8;
    if (need > *cap) {
        *cap = need * 2;
        *dst = (char *)realloc(*dst, *cap);
    }
    (*dst)[(*len)++] = '"';
    for (size_t i = 0; i < slen; ++i) {
        char c = s[i];
        if (c == '"' || c == '\\') {
            (*dst)[(*len)++] = '\\';
        }
        (*dst)[(*len)++] = c;
    }
    (*dst)[(*len)++] = '"';
    (*dst)[*len] = '\0';
}

static void json_append_raw(char **dst, size_t *cap, size_t *len, const char *s) {
    size_t slen = strlen(s);
    size_t need = *len + slen + 8;
    if (need > *cap) {
        *cap = need * 2;
        *dst = (char *)realloc(*dst, *cap);
    }
    memcpy(*dst + *len, s, slen);
    *len += slen;
    (*dst)[*len] = '\0';
}

void c_lio_jax_init_amber(
    int32_t natom, const int32_t *iz, int32_t nclatom, int32_t charge,
    const char *basis, const char *fcoord, const char *fmulliken,
    const char *frestart, const char *frestartin,
    int32_t verbose, int32_t open_shell, int32_t nmax, int32_t nunp,
    int32_t vcinp, double gold, double told, double rmax, double rmaxs,
    int32_t writexyz, int32_t diis, int32_t ndiis, int32_t iexch,
    int32_t igrid, int32_t igrid2, int32_t timedep, double tdstep,
    int32_t ntdstep, int32_t field, double a0, double epsilon,
    double fx, double fy, double fz, int32_t nbch, int32_t propagator,
    int32_t writedens, int32_t tdrestart
) {
    start_worker();
    g_natom = natom;
    g_nsol = nclatom;

    size_t cap = 4096, len = 0;
    char *js = (char *)malloc(cap);
    js[0] = '\0';

    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "{\"natom\":%d,\"nclatom\":%d,\"charge\":%d,\"iz\":[",
             natom, nclatom, charge);
    json_append_raw(&js, &cap, &len, tmp);
    for (int32_t i = 0; i < natom; ++i) {
        snprintf(tmp, sizeof(tmp), "%s%d", (i == 0 ? "" : ","), iz[i]);
        json_append_raw(&js, &cap, &len, tmp);
    }
    json_append_raw(&js, &cap, &len, "],\"basis\":");
    json_append_escaped(&js, &cap, &len, basis);
    json_append_raw(&js, &cap, &len, ",\"fcoord\":");
    json_append_escaped(&js, &cap, &len, fcoord);
    json_append_raw(&js, &cap, &len, ",\"fmulliken\":");
    json_append_escaped(&js, &cap, &len, fmulliken);
    json_append_raw(&js, &cap, &len, ",\"frestart\":");
    json_append_escaped(&js, &cap, &len, frestart);
    json_append_raw(&js, &cap, &len, ",\"frestartin\":");
    json_append_escaped(&js, &cap, &len, frestartin);

    snprintf(
        tmp, sizeof(tmp),
        ",\"verbose\":%s,\"open_shell\":%s,\"nmax\":%d,\"nunp\":%d,\"vcinp\":%s"
        ",\"gold\":%.17g,\"told\":%.17g,\"rmax\":%.17g,\"rmaxs\":%.17g"
        ",\"writexyz\":%s,\"diis\":%s,\"ndiis\":%d,\"iexch\":%d"
        ",\"igrid\":%d,\"igrid2\":%d,\"timedep\":%d,\"tdstep\":%.17g,\"ntdstep\":%d"
        ",\"field\":%s,\"a0\":%.17g,\"epsilon\":%.17g"
        ",\"fx\":%.17g,\"fy\":%.17g,\"fz\":%.17g"
        ",\"nbch\":%d,\"propagator\":%d,\"writedens\":%s,\"tdrestart\":%s}",
        verbose ? "true" : "false",
        open_shell ? "true" : "false",
        nmax, nunp,
        vcinp ? "true" : "false",
        gold, told, rmax, rmaxs,
        writexyz ? "true" : "false",
        diis ? "true" : "false",
        ndiis, iexch, igrid, igrid2, timedep, tdstep, ntdstep,
        field ? "true" : "false",
        a0, epsilon, fx, fy, fz,
        nbch, propagator,
        writedens ? "true" : "false",
        tdrestart ? "true" : "false"
    );
    json_append_raw(&js, &cap, &len, tmp);

    send_frame(OP_INIT, js, (uint32_t)len);
    free(js);
    expect_ok(NULL, NULL);
}

void c_lio_jax_scf_in(
    double *energy_out, const double *qmcoords, const double *clcoords,
    int32_t nsolin, double *dipxyz_out
) {
    g_nsol = nsolin;
    size_t qm_bytes = (size_t)g_natom * 3u * sizeof(double);
    size_t mm_bytes = (nsolin > 0) ? ((size_t)nsolin * 4u * sizeof(double)) : 0u;
    size_t total_len = sizeof(int32_t) + qm_bytes + mm_bytes;

    uint8_t *buf = (uint8_t *)malloc(total_len);
    if (!buf) {
        fprintf(stderr, "[liblio-g2g (JAX)] OOM in scf_in (%zu bytes)\n", total_len);
        exit(1);
    }
    memcpy(buf, &nsolin, sizeof(int32_t));
    if (qm_bytes > 0) memcpy(buf + sizeof(int32_t), qmcoords, qm_bytes);
    if (mm_bytes > 0) memcpy(buf + sizeof(int32_t) + qm_bytes, clcoords, mm_bytes);

    send_frame(OP_SCF, buf, (uint32_t)total_len);
    free(buf);

    uint8_t *resp = NULL;
    uint32_t resp_len = 0;
    expect_ok(&resp, &resp_len);
    if (resp_len != 4u * sizeof(double)) {
        fprintf(stderr, "[liblio-g2g (JAX)] Unexpected SCF reply size: %u\n", resp_len);
        free(resp);
        exit(1);
    }
    double vals[4];
    memcpy(vals, resp, sizeof(vals));
    free(resp);

    *energy_out = vals[0];
    dipxyz_out[0] = vals[1];
    dipxyz_out[1] = vals[2];
    dipxyz_out[2] = vals[3];
}

void c_lio_jax_qm_forces(double *dxyzqm) {
    send_frame(OP_QM_FORCES, NULL, 0);
    uint8_t *resp = NULL;
    uint32_t resp_len = 0;
    expect_ok(&resp, &resp_len);

    size_t expected = (size_t)g_natom * 3u * sizeof(double);
    if (resp_len != expected) {
        fprintf(stderr, "[liblio-g2g (JAX)] Unexpected QM forces size: %u vs %zu\n",
                resp_len, expected);
        free(resp);
        exit(1);
    }
    if (expected > 0) memcpy(dxyzqm, resp, expected);
    free(resp);
}

void c_lio_jax_mm_forces(double *dxyzcl) {
    if (g_nsol <= 0) return;

    send_frame(OP_MM_FORCES, &g_nsol, sizeof(int32_t));
    uint8_t *resp = NULL;
    uint32_t resp_len = 0;
    expect_ok(&resp, &resp_len);

    size_t expected = (size_t)g_nsol * 3u * sizeof(double);
    if (resp_len != expected) {
        fprintf(stderr, "[liblio-g2g (JAX)] Unexpected MM forces size: %u vs %zu\n",
                resp_len, expected);
        free(resp);
        exit(1);
    }
    memcpy(dxyzcl, resp, expected);
    free(resp);
}

void c_lio_jax_finalize(void) {
    if (g_child_pid <= 0) return;
    send_frame(OP_FINALIZE, NULL, 0);
    expect_ok(NULL, NULL);
    cleanup_child();
}
