"""Minimal producers of the protocol: hand-written dicts, with geometry made by plain OCP."""

from __future__ import annotations

import math
import os
import tempfile
from io import BytesIO

from OCP.BinTools import BinTools
from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.BRepTools import BRepTools
from OCP.gp import gp_Pnt
from OCP.IFSelect import IFSelect_RetDone
from OCP.Message import Message_ProgressRange
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS_Compound
from OCP.TopTools import TopTools_FormatVersion


def box(dx=1.0, dy=2.0, dz=3.0):
    return BRepPrimAPI_MakeBox(dx, dy, dz).Shape()


def edge(a=(0, 0, 0), b=(1, 0, 0)):
    return BRepBuilderAPI_MakeEdge(gp_Pnt(*a), gp_Pnt(*b)).Edge()


def vertex(p=(0, 0, 0)):
    return BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex()


def first_face(shape):
    return TopExp_Explorer(shape, TopAbs_FACE).Current()


def compound(*shapes):
    result = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(result)
    for shape in shapes:
        builder.Add(result, shape)
    return result


def brep_text(shape) -> bytes:
    buf = BytesIO()
    version = TopTools_FormatVersion.TopTools_FormatVersion_VERSION_1
    BRepTools.Write_s(shape, buf, False, False, version, Message_ProgressRange())
    return buf.getvalue()


def brep_binary(shape) -> bytes:
    buf = BytesIO()
    BinTools.Write_s(shape, buf)
    return buf.getvalue()


def step(shape) -> bytes:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    fd, path = tempfile.mkstemp(suffix=".step")
    os.close(fd)
    try:
        assert writer.Write(path) == IFSelect_RetDone
        with open(path, "rb") as f:
            return f.read()
    finally:
        os.unlink(path)


def shape_dict(shape, fmt):
    if fmt == "ocp":
        return {"version": 1, "type": "shape", "format": "ocp", "data": shape}
    if fmt == "step":
        return {"version": 1, "type": "shape", "format": "step", "data": step(shape)}
    write = brep_text if fmt == "brep_text" else brep_binary
    return {"version": 1, "type": "shape", "format": fmt, "data": write(shape), "brep_version": 1}


class Producer:
    """One shape in one format, as a producer that offers only that format."""

    def __init__(self, shape, fmt="brep_text"):
        self.shape, self.fmt = shape, fmt
        self.calls = 0

    def __cad_interface__(self, *, accept=None):
        self.calls += 1
        if accept is not None and self.fmt not in accept:
            raise ValueError(f"can only produce {self.fmt}")
        return shape_dict(self.shape, self.fmt)


def translation(x, y, z):
    return [[1.0, 0, 0, x], [0, 1.0, 0, y], [0, 0, 1.0, z], [0, 0, 0, 1.0]]


def rotation_z(degrees, x=0.0):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return [[c, -s, 0, x], [s, c, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]


def node(name, location, color=None, shape=None, children=()):
    return {"name": name, "location": location, "color": color, "shape": shape, "children": list(children)}


RED = (1.0, 0.0, 0.0, 1.0)
BLUE = (0.0, 0.0, 1.0, 0.5)


class Assembly:
    """Two nodes sharing one box, one coloured, one inheriting the root's colour."""

    def __init__(self, root_name="root", fmt="brep_text"):
        self.root_name, self.fmt = root_name, fmt

    def __cad_interface__(self, *, accept=None):
        if accept is not None and self.fmt not in accept:
            raise ValueError(f"can only produce {self.fmt}")
        return {
            "version": 1,
            "type": "assembly",
            "shapes": [shape_dict(box(), self.fmt)],
            "root": node(
                self.root_name,
                translation(0, 0, 10),
                BLUE,
                children=[node("a", translation(5, 0, 0), RED, shape=0), node(None, rotation_z(90, x=-5), shape=0)],
            ),
        }


class Raw:
    """Returns whatever dict it is given."""

    def __init__(self, result):
        self.result = result

    def __cad_interface__(self, *, accept=None):
        return self.result
