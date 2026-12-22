"""The tree the show pipeline builds for producers of the protocol."""

import re

import build123d as bd
import numpy as np
import pytest
from OCP.gp import gp_Trsf
from OCP.TopLoc import TopLoc_Location
from ocp_tessellate._kernel import binding_of
from ocp_tessellate.cad_objects import OcpGroup, OcpObject
from ocp_tessellate.convert import to_ocpgroup
from ocp_tessellate.kernels import is_external_object
from ocp_tessellate.ocp_utils.bbox import nested_bounding_box
from ocp_tessellate.ocp_utils.bindings import to_nanocct, to_ocp
from producers import (
    RED,
    Assembly,
    Producer,
    Raw,
    box,
    compound,
    edge,
    first_face,
    rotation_z,
    shape_dict,
    step,
    translation,
    vertex,
)

from ocp_viewer_cadinterface import _read
from ocp_viewer_cadinterface.show import KERNEL

FORMATS = ["ocp", "brep_text", "brep_binary", "step"]


def show(*objs, **kwargs):
    group, instances = to_ocpgroup(*objs, **kwargs)
    return group, instances


def leaves(group, at=None):
    """(path, world placement, object) of every OcpObject in the tree."""
    at = group.loc if at is None else (at if group.loc is None else at.mul(group.loc))
    for child in group.objects:
        if isinstance(child, OcpGroup):
            yield from ((f"{group.name}/{p}", w, o) for p, w, o in leaves(child, at))
        else:
            world = at if child.loc is None else (child.loc if at is None else at.mul(child.loc))
            yield f"{group.name}/{child.name}", world, child


# The plugin reads with the binding ocp-tessellate runs on, nanocct where it is installed
# (build123d brings it), else OCP; "ocp" shapes stay OCP. These helpers take either.


def volume(shape):
    k = binding_of(shape)
    props = k.GProp.GProp_GProps()
    k.BRepGProp.BRepGProp.VolumeProperties_s(shape, props)
    return props.Mass()


def corners(shape):
    k = binding_of(shape)
    bb = k.Bnd.Bnd_Box()
    k.BRepBndLib.BRepBndLib.Add_s(shape, bb)
    lo, hi = bb.CornerMin(), bb.CornerMax()
    return np.array([lo.X(), lo.Y(), lo.Z()]), np.array([hi.X(), hi.Y(), hi.Z()])


def centre(shape):
    lo, hi = corners(shape)
    return (lo + hi) / 2


def world_centre(placement, instance):
    m = placement.matrix()
    return (m @ np.append(centre(instance["obj"]), 1.0))[:3]


def rgba(color):
    return (color.r, color.g, color.b, color.a)


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_shape_in_every_format_is_an_occt_solid(fmt):
    group, instances = show(Producer(box(), fmt), names=["part"])
    [(path, _, obj)] = list(leaves(group))
    assert path == "Group/part"
    assert obj.kind == "solid" and obj.ref is not None
    assert volume(instances[obj.ref]["obj"]) == pytest.approx(6)


def test_the_plugin_owns_producers_but_never_calls_them_to_decide():
    producer = Producer(box())
    assert is_external_object(producer)
    assert producer.calls == 0


def test_a_shape_without_a_name_is_named_by_its_type():
    group, _ = show(Producer(box()))
    assert [path for path, _, _ in leaves(group)] == ["Group/Producer"]


def test_an_assembly_keeps_names_colours_placements_and_shared_geometry():
    group, instances = show(Assembly(), names=["asm"])
    found = {path: (world, obj) for path, world, obj in leaves(group)}
    assert set(found) == {"asm/root/a", "asm/root/Solid"}

    (a_at, a), (b_at, b) = found["asm/root/a"], found["asm/root/Solid"]
    assert rgba(a.color) == (255, 0, 0, 1.0)
    assert rgba(b.color) == (0, 0, 255, 0.5)  # inherits the root's colour, with its alpha

    assert a.ref == b.ref and len(instances) == 1  # one geometry, one mesh
    assert world_centre(a_at, instances[a.ref]) == pytest.approx((5.5, 1, 11.5))
    assert world_centre(b_at, instances[b.ref]) == pytest.approx((-6, 0.5, 11.5))  # rotated 90° about Z


def test_an_assembly_with_an_unnamed_root_has_no_extra_level():
    group, instances = show(Assembly(root_name=None), names=["asm"])
    found = {path: (world, obj) for path, world, obj in leaves(group)}
    assert set(found) == {"asm/a", "asm/Solid"}
    at, obj = found["asm/a"]
    assert world_centre(at, instances[obj.ref]) == pytest.approx((5.5, 1, 11.5))


@pytest.mark.parametrize("fmt", FORMATS)
def test_an_assembly_in_every_format(fmt):
    group, instances = show(Assembly(fmt=fmt), names=["asm"])
    assert len(list(leaves(group))) == 2 and len(instances) == 1


def test_a_colour_passed_to_show_wins_over_the_producers():
    group, _ = show(Assembly(), names=["asm"], colors=["green"])
    assert {rgba(obj.color)[:3] for _, _, obj in leaves(group)} == {(0, 128, 0)}


def test_an_alpha_passed_to_show_wins_over_the_producers():
    group, _ = show(Assembly(), names=["asm"], alphas=[0.25])
    colours = sorted(rgba(obj.color) for _, _, obj in leaves(group))
    assert colours == [(0, 0, 255, 0.25), (255, 0, 0, 0.25)]


def test_a_shape_without_a_colour_gets_the_viewers_default():
    group, _ = show(Producer(box()), names=["part"])
    [(_, _, obj)] = list(leaves(group))
    assert obj.color is not None


def test_a_node_may_have_a_shape_and_children():
    result = {
        "version": 1,
        "type": "assembly",
        "shapes": [shape_dict(box(), "ocp")],
        "root": {
            "name": "top",
            "location": np.eye(4).tolist(),
            "color": RED,
            "shape": 0,
            "children": [{"name": "child", "location": np.eye(4).tolist(), "color": None, "shape": 0, "children": []}],
        },
    }
    group, _ = show(Raw(result), names=["asm"])
    assert sorted(path for path, _, _ in leaves(group)) == ["asm/top/Solid", "asm/top/child"]


@pytest.mark.parametrize(
    ("shape", "kind", "count"),
    [
        (edge(), "edge", 1),
        (compound(edge(), edge((0, 1, 0), (1, 1, 0))), "edge", 2),
        (vertex(), "vertex", 1),
        (compound(vertex(), vertex((1, 1, 1))), "vertex", 2),
    ],
)
def test_edges_and_vertices_are_lists(shape, kind, count):
    group, _ = show(Producer(shape, "brep_text"), names=["x"])
    [(_, _, obj)] = list(leaves(group))
    assert obj.kind == kind and isinstance(obj.obj, list) and len(obj.obj) == count


def test_a_face_is_a_face():
    group, _ = show(Producer(first_face(box()), "brep_binary"), names=["x"])
    [(_, _, obj)] = list(leaves(group))
    assert obj.kind == "face"


def test_a_mixed_compound_is_split_by_kind():
    group, _ = show(Producer(compound(box(), edge(), vertex()), "brep_text"), names=["mixed"])
    found = {path: obj.kind for path, _, obj in leaves(group)}
    assert found == {"mixed/Solid": "solid", "mixed/Edge": "edge", "mixed/Vertex": "vertex"}


def test_an_empty_compound_is_drawn_as_nothing():
    group, _ = show(Producer(compound(), "ocp"), names=["empty"])
    assert all(isinstance(obj, OcpObject) for _, _, obj in leaves(group))


def test_a_step_file_is_parsed_once(monkeypatch):
    reads = []
    reader = _read._READERS["step"]
    monkeypatch.setitem(_read._READERS, "step", lambda k, data: reads.append(1) or reader(k, data))
    _read._cache.clear()
    data = step(box(4, 5, 6))
    # the same shape, written at another time
    later = re.sub(rb"'\d{4}-\d\d-\d\dT[\d:]+'", b"'2030-01-01T00:00:00'", data, count=1)
    assert later != data
    _, first = show(Raw({"version": 1, "type": "shape", "format": "step", "data": data}), names=["p"])
    _, second = show(Raw({"version": 1, "type": "shape", "format": "step", "data": later}), names=["p"])
    assert len(reads) == 1
    assert first[0]["obj"].TShape() == second[0]["obj"].TShape()  # and meshed once


def test_ocp_data_is_passed_as_is():
    shape = box()
    _, instances = show(Producer(shape, "ocp"), names=["p"])
    assert instances[0]["obj"].TShape() == shape.TShape()


@pytest.mark.parametrize(
    ("result", "error", "match"),
    [
        ({"version": 2, "type": "shape"}, ValueError, "version 2"),
        ({"version": 1, "type": "mesh"}, ValueError, "unknown type"),
        ({"version": 1, "type": "shape", "format": "obj", "data": b""}, ValueError, "not asked for"),
        ({"version": 1, "type": "shape", "format": "ocp", "data": b""}, TypeError, "OCP TopoDS_Shape"),
        ({"version": 1, "type": "shape", "format": "step", "data": "text"}, TypeError, "needs bytes"),
        ({"version": 1, "type": "shape", "format": "step", "data": b"not step"}, ValueError, "cannot read"),
        ("no dict", TypeError, "not a dict"),
    ],
)
def test_a_bad_result_raises(result, error, match):
    with pytest.raises(error, match=match):
        show(Raw(result), names=["bad"])


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        ({"version": 2}, "version 2"),
        ({"type": "assembly"}, "'assembly' among its shapes"),
    ],
)
def test_a_bad_shape_in_an_assembly_raises(entry, match):
    result = Assembly().__cad_interface__(accept=["brep_text"])
    result["shapes"][0] = {**result["shapes"][0], **entry}
    with pytest.raises(ValueError, match=match):
        show(Raw(result), names=["bad"])


def test_a_bad_location_raises():
    result = Assembly().__cad_interface__(accept=["brep_text"])
    result["root"]["location"] = [[2.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]
    with pytest.raises(ValueError, match="rigid"):
        show(Raw(result), names=["bad"])


def test_what_the_producer_raises_reaches_the_caller():
    with pytest.raises(ValueError, match="can only produce"):
        show(Producer(box(), "smlib"), names=["p"])


def test_the_kernel_tag():
    assert KERNEL == "cadinterface"


def test_one_show_calls_the_producer_once():
    producer = Producer(box(), "step")
    show(producer, names=["p"])
    assert producer.calls == 1
    assembly = Assembly()
    calls = []
    original = type(assembly).__cad_interface__
    assembly.__class__ = type(
        "Counted", (Assembly,), {"__cad_interface__": lambda self, **kw: calls.append(1) or original(self, **kw)}
    )
    show(assembly, names=["asm"])
    assert len(calls) == 1


def test_each_show_sees_the_object_as_it_is_now():
    producer = Producer(box(1, 2, 3), "ocp")
    _, before = show(producer, names=["p"])
    producer.shape = box(2, 2, 3)
    _, after = show(producer, names=["p"])
    assert producer.calls == 2
    assert volume(before[0]["obj"]) == pytest.approx(6) and volume(after[0]["obj"]) == pytest.approx(12)


def extent(*objs):
    bb = nested_bounding_box(list(objs))
    return (bb.xmin, bb.ymin, bb.zmin), (bb.xmax, bb.ymax, bb.zmax)


def test_a_shape_counts_for_the_extent_of_the_scene():
    low, high = extent(Producer(box(1, 2, 3), "brep_binary"))
    assert low == pytest.approx((0, 0, 0), abs=1e-6) and high == pytest.approx((1, 2, 3), abs=1e-6)


def placed(shape, matrix):
    trsf = gp_Trsf()
    trsf.SetValues(*[v for row in np.asarray(matrix)[:3] for v in row])
    return shape.Moved(TopLoc_Location(trsf))


def test_an_assembly_counts_for_the_extent_of_the_scene_where_its_parts_are():
    root = np.array(translation(0, 0, 10))
    as_occt = [placed(box(), root @ translation(5, 0, 0)), placed(box(), root @ np.array(rotation_z(90, x=-5)))]
    # build123d wraps them, as the extent of a scene reads only wrapped OCCT shapes;
    # build123d 0.15 and later are on nanocct
    to_build123d = to_nanocct if binding_of(bd.Vertex().wrapped).__name__ == "nanocct" else to_ocp
    ours, theirs = extent(Assembly()), extent(*[bd.Solid(to_build123d(shape)) for shape in as_occt])
    assert np.array(ours) == pytest.approx(np.array(theirs), abs=1e-6)
    assert extent(Assembly())[1] == pytest.approx((6, 2, 13), abs=1e-6)
