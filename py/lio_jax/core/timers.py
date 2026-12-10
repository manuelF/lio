"""Hierarchical GPU-synced timing system compatible with LIO (`g2g/timer.cpp` & `SCF.f90`).

Supports:
  - `timers = 0`: disabled (zero sync overhead)
  - `timers = 1`: top phases down to depth 3 (`Total > SCF > Initialize/Iteration/Finalize > children`)
  - `timers >= 2`: full section hierarchy (`Nuclear attraction`, `G invert`, `Coulomb fit + Fock`,
    `Exchange-correlation Fock`, `Conv setup - BChange AOtoON`, etc.)
  - Exact `LIO TIMING INFORMATION:` printout matching `g2g/timer.cpp:312-353`, plus
    JAX-specific separation of Iter-1 (XLA cache load / JIT warmup) vs Steady-State (`iter >= 2`).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import time

import jax

__all__ = [
    "PHASE_MAX_DEPTH",
    "HierarchicalTimer",
    "IterTimingRecord",
    "SyncTarget",
    "sync_jax",
]


PHASE_MAX_DEPTH: int = 3
SyncTarget = jax.Array | Sequence[jax.Array | None] | None


def sync_jax(tensors: SyncTarget = None) -> None:
    """Block until any asynchronous JAX GPU computation on `tensors` completes."""
    if tensors is None:
        return
    if isinstance(tensors, (tuple, list)):
        for item in tensors:
            if item is not None:
                jax.block_until_ready(item)
    else:
        jax.block_until_ready(tensors)


@dataclass
class IterTimingRecord:
    """Per-iteration wall-clock breakdown matching `SCF.f90:878-884` `[iter]` line (in seconds)."""

    step: int
    fock_s: float = 0.0
    coulomb_s: float = 0.0
    xc_s: float = 0.0
    build_s: float = 0.0
    accel_setup_s: float = 0.0
    bchange_s: float = 0.0
    commut_s: float = 0.0
    emat_s: float = 0.0
    accel_extrap_s: float = 0.0
    diag_s: float = 0.0
    moc_s: float = 0.0
    dens_s: float = 0.0
    rho_check_s: float = 0.0
    rest_s: float = 0.0
    total_s: float = 0.0

    def format_iter_line(self) -> str:
        return (
            f"  [iter]{self.step:3d}"
            f"  fock={self.fock_s * 1e3:7.1f}"
            f" build={self.build_s * 1e3:7.1f}"
            f" accel={self.accel_setup_s * 1e3:7.1f}"
            f" diag={self.diag_s * 1e3:7.1f}"
            f" rest={self.rest_s * 1e3:7.1f}"
            f" tot={self.total_s * 1e3:7.1f}ms"
        )


@dataclass
class HierarchicalTimer:
    """Cumulative hierarchical timer matching `g2g_timer_sum_*` (`g2g/timer.cpp`)."""

    level: int = 0
    totals_s: dict[str, float] = field(default_factory=dict)
    children: dict[str, set[str]] = field(default_factory=dict)
    top_nodes: set[str] = field(default_factory=set)
    iter_records: list[IterTimingRecord] = field(default_factory=list)

    _stack: list[str] = field(default_factory=list, init=False)
    _starts: dict[str, float] = field(default_factory=dict, init=False)
    _depth: int = field(default=0, init=False)

    def _recorded(self, node_depth: int) -> bool:
        if self.level <= 0:
            return False
        if self.level >= 2:
            return True
        return node_depth <= PHASE_MAX_DEPTH

    def start(self, name: str, sync_before: SyncTarget = None) -> None:
        if self.level <= 0:
            return
        node_depth = self._depth
        self._depth += 1
        if not self._recorded(node_depth):
            return
        if sync_before is not None:
            sync_jax(sync_before)

        self.children.setdefault(name, set())
        if not self._stack:
            self.top_nodes.add(name)
        else:
            parent = self._stack[-1]
            self.children[parent].add(name)

        self.totals_s.setdefault(name, 0.0)
        self._stack.append(name)
        self._starts[name] = time.perf_counter()

    def pause(self, name: str, sync_after: SyncTarget = None) -> float:
        if self.level <= 0:
            return 0.0
        self._depth -= 1
        node_depth = self._depth
        if not self._recorded(node_depth):
            return 0.0
        if sync_after is not None:
            sync_jax(sync_after)

        elapsed = time.perf_counter() - self._starts.pop(name)
        self.totals_s[name] = self.totals_s.get(name, 0.0) + elapsed
        if self._stack and self._stack[-1] == name:
            self._stack.pop()
        return elapsed

    stop = pause

    @contextmanager
    def section(self, name: str, sync_before: SyncTarget = None) -> Iterator[None]:
        if self.level <= 0:
            yield
            return
        self.start(name, sync_before=sync_before)
        try:
            yield
        finally:
            self.pause(name)

    def _format_node(
        self,
        indent: str,
        name: str,
        parent_time: float,
        parent_name: str,
        visited: set[str],
        lines: list[str],
    ) -> None:
        t_sec = self.totals_s.get(name, 0.0)
        pct = (100.0 * t_sec / parent_time) if parent_time > 0.0 else 0.0
        lines.append(f"{indent}{name:<35s}{t_sec:12.6f}s ({pct:6.2f}% of {parent_name})")
        if name in visited:
            lines.append(f"{indent}  [cycle: {name} already visited as ancestor]")
            return
        visited.add(name)
        next_indent = indent + "  "
        for child in sorted(self.children.get(name, set())):
            self._format_node(next_indent, child, t_sec, name, visited, lines)
        visited.remove(name)

    def format_summary(self) -> str:
        """Render exact `LIO TIMING INFORMATION:` block plus JAX warmup vs steady-state stats."""
        if self.level <= 0 or "Total" not in self.totals_s:
            return ""
        total_t = self.totals_s["Total"]
        sep = "-" * 91
        lines = [
            sep,
            "                   LIO TIMING INFORMATION:",
            sep,
            "",
            f"Total time: {total_t:.4f}s",
        ]
        for root in sorted(self.top_nodes):
            self._format_node("", root, total_t, "Total", set(), lines)

        if self.iter_records:
            lines.append("")
            lines.append("JAX Iteration Breakdown (Warmup vs Steady-State):")
            first = self.iter_records[0]
            lines.append(
                f"  Iter 1 (JIT/cache warmup) : tot={first.total_s * 1e3:7.2f}ms "
                f"(fock={first.fock_s * 1e3:6.2f} [J={first.coulomb_s * 1e3:5.2f}, XC={first.xc_s * 1e3:6.2f}], "
                f"accel={first.accel_setup_s * 1e3:6.2f}, diag={first.diag_s * 1e3:6.2f}, rest={first.rest_s * 1e3:5.2f})"
            )
            if len(self.iter_records) > 1:
                steady = self.iter_records[1:]
                n_s = len(steady)
                mean_tot = sum(r.total_s for r in steady) * 1e3 / n_s
                sorted_tots = sorted(r.total_s * 1e3 for r in steady)
                med_tot = (
                    sorted_tots[n_s // 2]
                    if n_s % 2 == 1
                    else 0.5 * (sorted_tots[n_s // 2 - 1] + sorted_tots[n_s // 2])
                )
                mean_j = sum(r.coulomb_s for r in steady) * 1e3 / n_s
                mean_xc = sum(r.xc_s for r in steady) * 1e3 / n_s
                mean_bld = sum(r.build_s for r in steady) * 1e3 / n_s
                mean_acc = sum(r.accel_setup_s for r in steady) * 1e3 / n_s
                mean_diag = sum(r.diag_s for r in steady) * 1e3 / n_s
                mean_rest = sum(r.rest_s for r in steady) * 1e3 / n_s
                lines.append(
                    f"  Steady Mean (iters 2..{len(self.iter_records):3d}): tot={mean_tot:7.2f}ms (median={med_tot:6.2f}ms) "
                    f"(fock={mean_j + mean_xc:6.2f} [J={mean_j:5.2f}, XC={mean_xc:6.2f}], "
                    f"build={mean_bld:5.2f}, accel={mean_acc:6.2f}, diag={mean_diag:6.2f}, rest={mean_rest:5.2f})"
                )

        lines.append(sep)
        return "\n".join(lines)
