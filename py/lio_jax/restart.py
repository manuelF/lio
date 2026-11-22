"""LIO packed storage and restart.in / restart.out I/O (drive.f90, liomain.f90, packed_storage.f90)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def pack_lower_operator(mat: np.ndarray) -> np.ndarray:
    """Pack symmetric (M, M) operator matrix into column-major lower triangle (length M*(M+1)/2)."""
    m = mat.shape[0]
    # Column-major lower triangle == row-major upper triangle of mat.T (= mat)
    iu, ju = np.triu_indices(m)
    return np.asarray(mat[ju, iu], dtype=np.float64)


def unpack_lower_operator(vec: np.ndarray, m: int) -> np.ndarray:
    """Unpack column-major lower-triangular operator vector into dense symmetric (M, M)."""
    mat = np.zeros((m, m), dtype=np.float64)
    iu, ju = np.triu_indices(m)
    mat[ju, iu] = vec
    mat[iu, ju] = vec
    return mat


def pack_lower_density(rho: np.ndarray) -> np.ndarray:
    """Pack true symmetric density matrix P into LIO's doubled-off-diagonal packed vector."""
    m = rho.shape[0]
    doubled = rho * 2.0
    doubled[np.diag_indices(m)] = np.diag(rho)
    iu, ju = np.triu_indices(m)
    return np.asarray(doubled[ju, iu], dtype=np.float64)


def unpack_lower_density(vec: np.ndarray, m: int) -> np.ndarray:
    """Unpack LIO's doubled-off-diagonal density vector into a true symmetric density matrix P."""
    mat = unpack_lower_operator(vec, m)
    diag = np.diag(mat).copy()
    mat *= 0.5
    mat[np.diag_indices(m)] = diag
    return mat


def read_restart(
    path: str | Path,
    m: int,
    nco: int,
    nunp: int,
    open_shell: bool,
    indexii: np.ndarray,
    rst_dens: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read LIO restart.in and return true dense AO density matrices (P_a, P_b or (P_tot, None)).

    Note LIO's spin convention:
      - Closed shell: returns (P_tot, None) with P_tot = 2 * C @ C.T, N_occ = nco.
      - Open shell:
          P_a ('alpha' / spin 1 / MO UP)   has N_occ = nco         (minority spin)
          P_b ('beta'  / spin 2 / MO DOWN) has N_occ = nco + nunp  (majority spin)
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    # Support Fortran 'D' exponents if present
    raw_tokens = text.replace("D", "E").replace("d", "e")
    vals = np.fromstring(raw_tokens, sep=" ", dtype=np.float64)

    if rst_dens > 0:
        if not open_shell:
            expected = m * m
            if vals.size < expected:
                raise ValueError(f"restart file {path}: expected {expected} floats, got {vals.size}")
            doubled = vals[:expected].reshape((m, m)).copy()
            diag = np.diag(doubled).copy()
            doubled *= 0.5
            doubled[np.diag_indices(m)] = diag
            return doubled, None
        else:
            expected = 2 * m * m
            if vals.size < expected:
                raise ValueError(f"restart file {path}: expected {expected} floats, got {vals.size}")
            da = vals[: m * m].reshape((m, m)).copy()
            db = vals[m * m : 2 * m * m].reshape((m, m)).copy()
            diag_a = np.diag(da).copy()
            diag_b = np.diag(db).copy()
            da *= 0.5
            db *= 0.5
            da[np.diag_indices(m)] = diag_a
            db[np.diag_indices(m)] = diag_b
            return da, db

    # Default rst_dens == 0: MO coefficients in pre-reorder n_orig AO row order
    if not open_shell:
        expected = m * nco
        if vals.size < expected:
            raise ValueError(f"restart file {path}: expected {expected} floats, got {vals.size}")
        c_file = vals[:expected].reshape((m, nco))
        c_int = c_file[indexii, :]
        p_tot = 2.0 * (c_int @ c_int.T)
        return p_tot, None
    else:
        nco_a = nco
        nco_b = nco + nunp
        n_a = m * nco_a
        n_b = m * nco_b
        if vals.size < n_a + n_b:
            raise ValueError(
                f"restart file {path}: expected {n_a + n_b} floats, got {vals.size}"
            )
        c_a_file = vals[:n_a].reshape((m, nco_a))
        c_b_file = vals[n_a : n_a + n_b].reshape((m, nco_b))
        c_a = c_a_file[indexii, :]
        c_b = c_b_file[indexii, :]
        p_a = c_a @ c_a.T
        p_b = c_b @ c_b.T
        return p_a, p_b


def read_restart_with_mos(
    path: str | Path,
    m: int,
    nco: int,
    nunp: int,
    open_shell: bool,
    indexii: np.ndarray,
    rst_dens: int = 0,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Read `restart.in` and return `(P_a, P_b, mo_occ_a, mo_occ_b)` where `P_s = mo_occ_s @ mo_occ_s.T`."""
    if rst_dens > 0:
        pa, pb = read_restart(path, m=m, nco=nco, nunp=nunp, open_shell=open_shell, indexii=indexii, rst_dens=rst_dens)
        return pa, pb, None, None

    text = Path(path).read_text(encoding="utf-8", errors="replace")
    raw_tokens = text.replace("D", "E").replace("d", "e")
    vals = np.fromstring(raw_tokens, sep=" ", dtype=np.float64)

    if not open_shell:
        expected = m * nco
        if vals.size < expected:
            raise ValueError(f"restart file {path}: expected {expected} floats, got {vals.size}")
        c_file = vals[:expected].reshape((m, nco))
        c_int = c_file[indexii, :]
        mo_scaled = np.sqrt(2.0) * c_int
        p_tot = 2.0 * (c_int @ c_int.T)
        return p_tot, None, mo_scaled, None

    nco_a = nco
    nco_b = nco + nunp
    n_a = m * nco_a
    n_b = m * nco_b
    if vals.size < n_a + n_b:
        raise ValueError(f"restart file {path}: expected {n_a + n_b} floats, got {vals.size}")
    c_a = vals[:n_a].reshape((m, nco_a))[indexii, :]
    c_b = vals[n_a : n_a + n_b].reshape((m, nco_b))[indexii, :]
    return c_a @ c_a.T, c_b @ c_b.T, c_a, c_b


def write_restart(
    path: str | Path,
    mo_a: np.ndarray,
    mo_b: np.ndarray | None,
    rho_a: np.ndarray,
    rho_b: np.ndarray | None,
    nco: int,
    nunp: int,
    open_shell: bool,
    indexii: np.ndarray,
    rst_dens: int = 0,
) -> None:
    """Write LIO restart.out matching liomain.f90:311-375."""
    m = mo_a.shape[0]
    out_path = Path(path)
    if rst_dens == 2:
        blocks = []
        if not open_shell:
            doubled = rho_a * 2.0
            doubled[np.diag_indices(m)] = np.diag(rho_a)
            blocks.append(doubled)
        else:
            assert rho_b is not None
            for r in (rho_a, rho_b):
                doubled = r * 2.0
                doubled[np.diag_indices(m)] = np.diag(r)
                blocks.append(doubled)
        with out_path.open("w", encoding="utf-8") as fh:
            for blk in blocks:
                for row in blk:
                    fh.write(" ".join(f"{v:25.16E}" for v in row) + "\n")
        return

    # Write MO coefficients reordered back to pre-reorder n_orig order:
    # coef(indexii(icount), j) = MO_coef_at(icount, j)
    c_a_orig = np.empty((m, nco), dtype=np.float64)
    c_a_orig[indexii, :] = mo_a[:, :nco]
    blocks_mo = [c_a_orig]
    if open_shell:
        assert mo_b is not None
        nco_b = nco + nunp
        c_b_orig = np.empty((m, nco_b), dtype=np.float64)
        c_b_orig[indexii, :] = mo_b[:, :nco_b]
        blocks_mo.append(c_b_orig)

    with out_path.open("w", encoding="utf-8") as fh:
        for blk in blocks_mo:
            for row in blk:
                fh.write(" ".join(f"{v:25.16E}" for v in row) + "\n")
