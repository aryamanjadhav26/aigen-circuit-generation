"""Placing circuits on ABC's size–depth frontier (E101, E102; docs/DESIGN_NOTE.md P6).

Per table, every ABC script gives one point (gates, depth) and the seconds it took. A construction with its own
(gates, depth, seconds) is placed against the ABC points available within a time budget:

* **size gap**: its gates minus the fewest ABC gates at depth no greater than its own (NaN when no ABC point is that
  shallow: the construction is beyond the frontier on depth);
* **depth gap**: its depth minus the least ABC depth at gates no greater than its own (NaN when no ABC point is that
  small);
* **dominated**: some ABC point is no worse on both and better on one;
* **hypervolume gain**: area added to the ABC frontier's dominated region by adding the construction, relative to the
  ABC frontier's own area, inside a fixed box per table (one more than the largest ABC gates and depth, so the box
  depends only on ABC's points, never on the construction or on the others compared).

Budgets: ``None`` (every ABC script), a number of seconds, or ``"matched"`` (per table, the construction's own seconds).
When no script fits the budget, the fastest script on that table is used, so there is always a comparison.
Both coordinates are minimized.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

Point = Tuple[int, int]


def pareto(points: Sequence[Point]) -> List[Point]:
    """The non-dominated (gates, depth) points, sorted by gates ascending (depth then strictly descending)."""
    out: List[Point] = []
    best_d = None
    for g, d in sorted(set((int(g), int(d)) for g, d in points)):
        if best_d is None or d < best_d:
            out.append((g, d))
            best_d = d
    return out


def hypervolume(points: Sequence[Point], ref: Point) -> float:
    """Area dominated by ``points`` inside the box [0, ref) (both coordinates minimized)."""
    Rg, Rd = ref
    front = [(g, d) for g, d in pareto(points) if g < Rg and d < Rd]
    hv = 0.0
    for k, (g, d) in enumerate(front):
        g_next = front[k + 1][0] if k + 1 < len(front) else Rg
        hv += (g_next - g) * (Rd - d)
    return hv


def dominated(g: int, d: int, points: Sequence[Point]) -> bool:
    return any(pg <= g and pd <= d and (pg < g or pd < d) for pg, pd in points)


def place(g: int, d: int, pts: Sequence[Point], ref: Point) -> Dict[str, float]:
    """One construction against one table's ABC points (already restricted to the budget)."""
    shallow = [pg for pg, pd in pts if pd <= d]
    small = [pd for pg, pd in pts if pg <= g]
    hv0 = hypervolume(pts, ref)
    hv1 = hypervolume(list(pts) + [(g, d)], ref)
    return {"size_gap": float(g - min(shallow)) if shallow else float("nan"),
            "depth_gap": float(d - min(small)) if small else float("nan"),
            "dominated": float(dominated(g, d, pts)),
            "beyond_depth": float(not shallow), "beyond_size": float(not small),
            "hv_gain": (hv1 - hv0) / hv0 if hv0 > 0 else float("nan")}


def table_points(abc: Dict[str, Dict[str, np.ndarray]], p: int,
                 budget: Optional[float] = None) -> List[Point]:
    """ABC points of table ``p`` whose seconds fit ``budget`` (all when None); the fastest one if none fits."""
    ok = [(s, v) for s, v in abc.items() if bool(v["ok"][p])]
    if not ok:
        return []
    fit = [(s, v) for s, v in ok if budget is None or float(v["secs"][p]) <= budget]
    if not fit:
        fit = [min(ok, key=lambda sv: float(sv[1]["secs"][p]))]
    return [(int(v["gates"][p]), int(v["depth"][p])) for _, v in fit]


def table_ref(abc: Dict[str, Dict[str, np.ndarray]], p: int) -> Point:
    pts = table_points(abc, p)
    return (max(g for g, _ in pts) + 1, max(d for _, d in pts) + 1)


def score(G: np.ndarray, D: np.ndarray, S: Optional[np.ndarray], abc: Dict[str, Dict[str, np.ndarray]],
          budget: Union[None, float, str] = None) -> Dict[str, np.ndarray]:
    """Per-table placement arrays (T,) of constructions with gates G, depth D and seconds S. Tables where ABC has no
    point, or the construction is missing (NaN), get NaN everywhere."""
    T = len(G)
    keys = ("size_gap", "depth_gap", "dominated", "beyond_depth", "beyond_size", "hv_gain")
    out = {k: np.full(T, np.nan) for k in keys}
    for p in range(T):
        if not np.isfinite(G[p]) or not np.isfinite(D[p]):
            continue
        b = float(S[p]) if budget == "matched" else budget
        pts = table_points(abc, p, b)
        if not pts:
            continue
        r = place(int(G[p]), int(D[p]), pts, table_ref(abc, p))
        for k in keys:
            out[k][p] = r[k]
    return out


def abc_frontier_stats(abc: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Per table: fewest ABC gates, least ABC depth, number of frontier points; per script: on the frontier (T,)."""
    names = list(abc)
    T = len(next(iter(abc.values()))["gates"])
    min_g, min_d, n_front = np.full(T, np.nan), np.full(T, np.nan), np.zeros(T)
    on = {s: np.zeros(T) for s in names}
    for p in range(T):
        pts = {s: (int(abc[s]["gates"][p]), int(abc[s]["depth"][p])) for s in names if bool(abc[s]["ok"][p])}
        if not pts:
            continue
        front = set(pareto(list(pts.values())))
        min_g[p] = min(g for g, _ in pts.values())
        min_d[p] = min(d for _, d in pts.values())
        n_front[p] = len(front)
        for s, pt in pts.items():
            on[s][p] = float(pt in front)
    return {"min_gates": min_g, "min_depth": min_d, "frontier_points": n_front,
            **{f"on_frontier__{s}": v for s, v in on.items()}}
