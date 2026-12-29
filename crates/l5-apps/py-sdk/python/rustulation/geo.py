"""Declarative geometric domain selectors (`rl.geo`) backed by L2 `kits::spatial`.

Composable with Python boolean operators (`&`, `|`, `~`) and serializable to plain dicts
for `Session.select_elements(...)`, `Session.select_nodes(...)`, `FvMesh.select_cells(...)`,
`WorkflowSpec`, and MCP tool payloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


def _vec3(p: Sequence[float]) -> list[float]:
    if len(p) == 2:
        return [float(p[0]), float(p[1]), 0.0]
    if len(p) == 3:
        return [float(p[0]), float(p[1]), float(p[2])]
    raise ValueError(f"Expected 2D or 3D point/vector, got length {len(p)}")


@dataclass(frozen=True)
class GeoSelector:
    """Immutable declarative geometric predicate supporting `&`, `|`, and `~`."""

    spec: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return self.spec

    def __and__(self, other: GeoSelector | dict[str, Any]) -> GeoSelector:
        rhs = other.spec if isinstance(other, GeoSelector) else other
        return GeoSelector({"kind": "and", "predicates": [self.spec, rhs]})

    def __or__(self, other: GeoSelector | dict[str, Any]) -> GeoSelector:
        rhs = other.spec if isinstance(other, GeoSelector) else other
        return GeoSelector({"kind": "or", "predicates": [self.spec, rhs]})

    def __invert__(self) -> GeoSelector:
        return GeoSelector({"kind": "not", "predicate": self.spec})


def box(min_pt: Sequence[float], max_pt: Sequence[float]) -> GeoSelector:
    """Axis-aligned bounding box `min_pt[a] <= x[a] <= max_pt[a]`."""
    return GeoSelector({"kind": "box", "min": _vec3(min_pt), "max": _vec3(max_pt)})


def sphere(center: Sequence[float], radius: float) -> GeoSelector:
    """Closed ball `||x - center|| <= radius`."""
    return GeoSelector({"kind": "sphere", "center": _vec3(center), "radius": float(radius)})


def cylinder(p0: Sequence[float], p1: Sequence[float], radius: float) -> GeoSelector:
    """Finite closed cylinder between `p0` and `p1` with given `radius`."""
    return GeoSelector(
        {
            "kind": "cylinder",
            "p0": _vec3(p0),
            "p1": _vec3(p1),
            "radius": float(radius),
        }
    )


def half_space(point: Sequence[float], normal: Sequence[float]) -> GeoSelector:
    """Closed half-space `(x - point) . normal >= 0`."""
    return GeoSelector({"kind": "half_space", "point": _vec3(point), "normal": _vec3(normal)})


def to_predicate_dict(pred: GeoSelector | dict[str, Any]) -> dict[str, Any]:
    return pred.spec if isinstance(pred, GeoSelector) else pred


__all__ = [
    "GeoSelector",
    "box",
    "sphere",
    "cylinder",
    "half_space",
    "to_predicate_dict",
]
