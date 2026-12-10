"""External file I/O codecs, CLI entry point, and AMBER IPC bridge.

Eagerly exports the leaf Layer-0-only file codecs (``input_parser``,
``restart``, ``cubegen``). Top-level application entry points live in
``lio_jax.interfaces.cli`` and ``lio_jax.interfaces.amber_server``.
"""

from __future__ import annotations

from lio_jax.interfaces import cubegen, input_parser, restart
from lio_jax.interfaces.cubegen import MovieWriter, write_density_cube
from lio_jax.interfaces.input_parser import read_namelist_file, read_xyz_coords
from lio_jax.interfaces.restart import (
    read_restart,
    read_restart_with_mos,
    write_restart,
)

__all__ = [
    "cubegen",
    "input_parser",
    "restart",
    "MovieWriter",
    "read_namelist_file",
    "read_restart",
    "read_restart_with_mos",
    "read_xyz_coords",
    "write_density_cube",
    "write_restart",
]
