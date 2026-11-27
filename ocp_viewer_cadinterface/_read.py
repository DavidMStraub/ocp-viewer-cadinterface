"""The shapes of a ``__cad_interface__`` result as OCCT shapes, and what the viewer
draws them as.

Everything here is OCCT's: once a result is read, the shapes take the viewer's OCCT
path, which tessellates and measures them.
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from collections import OrderedDict
from collections.abc import Mapping
from types import ModuleType
from typing import Any

from ocp_tessellate._kernel import binding_of, kernel
from ocp_tessellate.convert import get_kind, get_type
from ocp_tessellate.ocp_utils.predicates import is_topods_compound
from ocp_tessellate.ocp_utils.topology import downcast, get_compound_type, get_edges, get_vertices

__all__ = ["ACCEPT", "classify", "read_shape"]

# most preferred first: "ocp" shares the producer's shape, the binary BREP is the
# fastest to read, STEP the slowest
ACCEPT = ["ocp", "brep_binary", "brep_text", "step"]

# what was read, by format and a digest of the bytes: each show asks the producer
# again, and a STEP file is only parsed once. Returning the same shape again also
# lets ocp-tessellate reuse its mesh.
_CACHE_SIZE = 128
_cache: OrderedDict[tuple[str, bytes], Any] = OrderedDict()


def read_shape(entry: Mapping[str, Any]) -> Any:
    """The ``TopoDS_Shape`` of a ShapeDict, downcast to its type."""
    fmt = entry.get("format")
    data = entry.get("data")
    if fmt == "ocp":
        binding = binding_of(data)
        if binding is None or binding.__name__ != "OCP":
            raise TypeError(f'__cad_interface__ format "ocp" needs an OCP TopoDS_Shape, not {type(data).__name__}')
        return downcast(data)
    if fmt not in _READERS:
        raise ValueError(f"__cad_interface__ returned format {fmt!r}, which was not asked for (accept={ACCEPT})")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"__cad_interface__ format {fmt!r} needs bytes, not {type(data).__name__}")
    data = bytes(data)
    key = (fmt, hashlib.blake2b(_content(fmt, data), digest_size=16).digest())
    shape = _cache.get(key)
    if shape is None:
        shape = downcast(_READERS[fmt](kernel(), data))
        _cache[key] = shape
        if len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    else:
        _cache.move_to_end(key)
    return shape


def _content(fmt: str, data: bytes) -> bytes:
    """What decides the shape: a STEP file's header holds a time stamp, which differs
    each time a producer writes the same shape."""
    if fmt == "step":
        start = data.find(b"\nDATA;")
        if start >= 0:
            return data[start:]
    return data


def _read_brep_text(k: ModuleType, data: bytes) -> Any:
    shape = k.TopoDS.TopoDS_Shape()
    builder = k.BRep.BRep_Builder()
    # OCP takes a bytes stream, nanocct a text stream
    stream = io.BytesIO(data) if k.__name__ == "OCP" else io.StringIO(data.decode("latin-1"))
    try:
        k.BRepTools.BRepTools.Read_s(shape, stream, builder)
    except Exception:  # noqa: BLE001  # a binding without stream support reads a file
        with _temp_file(data, ".brep") as path:
            k.BRepTools.BRepTools.Read_s(shape, path, builder)
    return _checked(shape, "brep_text")


def _read_brep_binary(k: ModuleType, data: bytes) -> Any:
    shape = k.TopoDS.TopoDS_Shape()
    try:
        k.BinTools.BinTools.Read_s(shape, io.BytesIO(data))
    except Exception:  # noqa: BLE001
        with _temp_file(data, ".bin.brep") as path:
            k.BinTools.BinTools.Read_s(shape, path)
    return _checked(shape, "brep_binary")


def _read_step(k: ModuleType, data: bytes) -> Any:
    reader = k.STEPControl.STEPControl_Reader()
    with _temp_file(data, ".step") as path:
        status = reader.ReadFile(path)
    if status != k.IFSelect.IFSelect_RetDone:
        raise ValueError(f"__cad_interface__ returned STEP data that OCCT cannot read ({status})")
    reader.TransferRoots()
    return _checked(reader.OneShape(), "step")


def _checked(shape: Any, fmt: str) -> Any:
    if shape.IsNull():
        raise ValueError(f"__cad_interface__ returned {fmt!r} data without a shape")
    return shape


class _temp_file:  # a context manager, used like a function
    """A temporary file holding `data`, removed afterwards."""

    def __init__(self, data: bytes, suffix: str):
        self.data, self.suffix = data, suffix

    def __enter__(self) -> str:
        fd, self.path = tempfile.mkstemp(suffix=self.suffix, prefix="cadinterface-")
        with os.fdopen(fd, "wb") as f:
            f.write(self.data)
        return self.path

    def __exit__(self, *exc: object) -> None:
        os.unlink(self.path)


_READERS = {"brep_binary": _read_brep_binary, "brep_text": _read_brep_text, "step": _read_step}


def classify(shape: Any) -> tuple[str, str, Any]:
    """What the viewer draws `shape` as, as OCCT's own path does for a raw shape:
    ``(kind, type name, payload)``.

    - kind ``"solid"`` or ``"face"`` (faces and shells): the payload is the shape
    - kind ``"edge"`` (edges and wires) or ``"vertex"``: the payload is a list of them
    - kind ``"mixed"``: a compound of shapes of several kinds, the payload is the list
      of its direct children, each to be classified on its own
    - kind ``"empty"``: a compound without shapes, the payload is None
    """
    shape = downcast(shape)
    if is_topods_compound(shape):
        typ = get_compound_type(shape)
        if typ is None:
            return "empty", "Compound", None
        if typ == "mixed":
            return "mixed", "Compound", _children(shape)
    else:
        typ = get_type(shape)
    kind = get_kind(typ)
    if kind == "edge":
        return kind, typ, list(get_edges(shape))
    if kind == "vertex":
        return kind, typ, list(get_vertices(shape))
    return kind, typ, shape


def _children(compound: Any) -> list[Any]:
    k = binding_of(compound)
    assert k is not None, "an OCCT compound"
    result = []
    iterator = k.TopoDS.TopoDS_Iterator(compound)
    while iterator.More():
        result.append(downcast(iterator.Value()))
        iterator.Next()
    return result
