"""What makes the viewers' ``show`` and ``show_all`` take any object that implements
``__cad_interface__``. Importing this module registers it, which the entry point of
the group ``ocp_viewer.kernels.show`` does in the user's process.

Every result becomes OCCT shapes, which take the viewer's OCCT path: OCCT tessellates
them, and the measurement backend measures them as OCCT shapes. So the plugin has no
tessellation and no backend of its own: ``ocp_tessellate`` hands an OCCT shape to OCCT,
whichever plugin made it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ocp_tessellate.ocp_utils.bbox import BoundingBox, bounding_box
from ocp_tessellate.plugin import OcpObject, Placement, ShowProtocol, TessellationProtocol, register_show
from ocp_tessellate.utils import Color

from ._read import ACCEPT, classify, read_shape

__all__ = ["KERNEL", "CadInterfaceShow"]

KERNEL = "cadinterface"

# Libraries that ocp-tessellate draws itself. Their objects keep that richer path
# (joints, parents, their own colours) also once they implement the protocol, since
# the viewer asks plugins before its own dispatch.
NATIVE = frozenset({"build123d", "cadquery"})


class _Item:
    """A node of a converted result: an optional OCCT shape and children, with the
    node's own placement and its effective colour. Plugin-owned, so that `convert` is
    called for it and can give it its colour: the pipeline gives the children of a
    container only the container's colour."""

    __slots__ = ("_name", "children", "color", "placement", "shape")

    def __init__(
        self,
        name: str | None,
        shape: Any = None,
        color: tuple[float, float, float, float] | None = None,
        placement: Placement | None = None,
        children: Sequence[_Item] = (),
    ):
        self._name = name
        self.shape = shape
        self.color = color
        self.placement = placement
        self.children = list(children)

    @property
    def name(self) -> str:
        """The name the viewer gives the node when `show` gives it none: its own, else
        the type of its shape, as for an OCCT shape, else that of a group."""
        if self._name is not None:
            return self._name
        if self.shape is not None and not self.children:
            return classify(self.shape)[1]
        return "Group"

    def __repr__(self) -> str:
        return f"_Item(name={self._name!r}, shape={type(self.shape).__name__}, children={len(self.children)})"


def is_producer(obj: object) -> bool:
    """Whether `obj` implements ``__cad_interface__`` and is not an object that
    ocp-tessellate draws itself, also through a subclass defined elsewhere."""
    cls = type(obj)
    return callable(getattr(cls, "__cad_interface__", None)) and not any(
        base.__module__.partition(".")[0] in NATIVE for base in cls.__mro__
    )


def _call(obj: object) -> Any:
    return obj.__cad_interface__(accept=list(ACCEPT))  # type: ignore[attr-defined]


def _checked(obj: object, result: Any, expected: str | None = None) -> Mapping[str, Any]:
    """A ShapeDict or AssemblyDict of version 1, or with `expected` one of that type: the
    top-level result and every entry of an assembly's ``shapes``."""
    what = f"{type(obj).__name__}.__cad_interface__ returned"
    if expected is not None:
        what += " an assembly with"
    if not isinstance(result, Mapping):
        raise TypeError(f"{what} a {type(result).__name__}, not a dict")
    if result.get("version") != 1:
        raise ValueError(f"{what} version {result.get('version')!r}; ocp-viewer-cadinterface reads version 1")
    if expected is not None and result.get("type") != expected:
        raise ValueError(f"{what} a {result.get('type')!r} among its shapes")
    return result


def _color(value: Any) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    rgba = tuple(float(c) for c in value)
    if len(rgba) != 4 or not all(0.0 <= c <= 1.0 for c in rgba):
        raise ValueError(f"__cad_interface__ colour must be sRGBA in [0, 1], not {value!r}")
    return rgba  # type: ignore[return-value]


def _placement(matrix: Any) -> Placement:
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (4, 4):
        raise ValueError(f"__cad_interface__ location must be a 4x4 matrix, not of shape {m.shape}")
    rotation = m[:3, :3]
    if not (
        np.allclose(m[3], (0, 0, 0, 1))
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9)
        and np.linalg.det(rotation) > 0
    ):
        raise ValueError(f"__cad_interface__ location must be a rigid transform, not {m.tolist()}")
    return Placement.from_axes(tuple(m[:3, 3]), tuple(m[:3, 0]), tuple(m[:3, 2]))


def to_item(obj: object) -> _Item:
    """The result of ``obj.__cad_interface__`` as a tree of OCCT shapes.

    A shape is a node of its own; so is an assembly whose root has no name, the root
    with its placement. An assembly whose root has a name holds the root as its one
    child, so the name stays in the viewer's tree."""
    result = _checked(obj, _call(obj))
    kind = result.get("type")
    if kind == "shape":
        return _Item(None, read_shape(result))
    if kind != "assembly":
        raise ValueError(f"{type(obj).__name__}.__cad_interface__ returned unknown type {kind!r}")

    # shared geometry is read once, and stays one shape: the viewer meshes it once
    shapes = [read_shape(_checked(obj, entry, "shape")) for entry in result["shapes"]]

    def node(n: Mapping[str, Any], inherited: tuple[float, float, float, float] | None) -> _Item:
        color = _color(n.get("color")) or inherited  # None inherits the parent's colour
        index = n.get("shape")
        return _Item(
            n.get("name"),
            None if index is None else shapes[index],
            color,
            _placement(n["location"]),
            [node(child, color) for child in n.get("children", ())],
        )

    root = node(result["root"], None)
    if root._name is None:
        return root
    return _Item(None, children=[root])


def _children_of(item: _Item) -> list[tuple[str | None, object, Placement | None]] | None:
    """The children of a node, None for one that is a single drawable shape."""
    children: list[tuple[str | None, object, Placement | None]] = []
    if item.shape is not None:
        kind, typ, payload = classify(item.shape)
        if kind == "mixed":
            # a compound of several kinds: each part is drawn as what it is
            children += [(None, _Item(None, part, item.color), None) for part in payload]
        elif kind != "empty":
            if not item.children:
                return None
            children.append((None, _Item(typ, item.shape, item.color), None))
    children += [(None, child, None) for child in item.children]
    return children


# The producer that `get_children` converted last, with the result. The pipeline asks
# `get_children` first about an object, then `convert` and `get_location` (or only
# `get_location`) about the same one; those reuse it, so a show calls the producer
# once. Each show starts with `get_children`, which always calls the producer, so a
# changed object is shown as it is now.
_last: tuple[object, _Item] | None = None


def _item_of(obj: object, *, fresh: bool = False) -> _Item:
    global _last
    if isinstance(obj, _Item):
        return obj
    if not fresh and _last is not None and _last[0] is obj:
        return _last[1]
    item = to_item(obj)
    _last = (obj, item)
    return item


class CadInterfaceShow(ShowProtocol):
    def is_object(self, obj: object) -> bool:
        """An object that implements ``__cad_interface__``, unless build123d or CadQuery
        draws it, or a node of one that was converted. Cheap: it does not call the
        method."""
        return isinstance(obj, _Item) or is_producer(obj)

    def get_children(self, obj: object) -> list[tuple[str | None, object, Placement | None]] | None:
        return _children_of(_item_of(obj, fresh=True))

    def get_location(self, obj: object) -> Placement | None:
        return _item_of(obj).placement

    def convert(self, obj: object, name: str, color: Any, alpha: float | None, helper_scale: float) -> OcpObject:
        """A single shape as an OcpObject holding OCCT's shape. A colour passed to
        ``show`` wins over the producer's, and so does an alpha over its sRGBA alpha."""
        item = _item_of(obj)
        kind, _, payload = classify(item.shape)
        assert kind not in ("mixed", "empty"), "get_children answers for those"
        if color is not None:
            rgba: Color | None = Color(color)
        elif item.color is not None:
            rgba = Color(item.color)
        else:
            rgba = None
        if rgba is not None and alpha is not None:
            rgba.a = alpha
        return OcpObject(kind, payload, name=name, color=rgba)

    def line(self, start: tuple[float, float, float], end: tuple[float, float, float]) -> Any:
        raise NotImplementedError("ocp-viewer-cadinterface draws only OCCT shapes, which OCCT draws helpers for")

    def serialize(self, shape: object) -> bytes:
        raise NotImplementedError("ocp-viewer-cadinterface hands OCCT shapes to the backend, which OCCT serializes")


class _OcctTessellation(TessellationProtocol):
    """`convert` returns OCCT shapes, and ocp-tessellate tessellates those with OCCT, so
    only `bounding_box` is called: for the extent of a scene, which sizes relative helpers,
    ocp-tessellate asks about the plugin's objects before converting them."""

    def tessellate(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("OCCT tessellates the shapes of ocp-viewer-cadinterface")

    def discretize_edges(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("OCCT discretizes the edges of ocp-viewer-cadinterface")

    def convert_vertices(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("OCCT converts the vertices of ocp-viewer-cadinterface")

    def bounding_box(self, shape: object) -> BoundingBox:
        """OCCT's box of the shape of a single drawable object, in its own frame: the
        pipeline applies its placement."""
        item = _item_of(shape)
        if item.shape is None:
            raise ValueError("a node without a shape has no bounding box of its own")
        return bounding_box(item.shape)


register_show(KERNEL, _OcctTessellation(), CadInterfaceShow(), api=1)
