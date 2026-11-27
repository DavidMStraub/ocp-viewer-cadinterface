"""A solidfunc part and a build123d part in one scene, measured against each other by
ocp-viewer-core's backend, the way the viewers send the scene to it."""

import build123d as bd
import orjson
import pytest
from ocp_tessellate.convert import tessellate_group, to_ocpgroup
from ocp_tessellate.kernels import encode_kernel_shapes
from ocp_viewer_core.backend import ViewerBackend
from ocp_viewer_core.codec import default
from ocp_viewer_core.comms import Comms, MessageType, Session
from ocp_viewer_core.config import Config
from ocp_viewer_core.show import Viewer

sf = pytest.importorskip("solidfunc")


def solidfunc_plate():
    """80 x 50 x 10 with a hole, centred on the origin in x and y as solidfunc's box is."""
    plate = sf.box(size_x=80, size_y=50, size_z=10)
    return plate - sf.cylinder(diameter=20, height=10)


def build123d_box():
    """A 10 mm cube whose nearest face is 20 mm beyond the plate's +x face."""
    return bd.Pos(sf.bounds(solidfunc_plate()).max[0] + 25, 0, 5) * bd.Box(10, 10, 10)


def mesh_leaves(shapes):
    if "parts" in shapes:
        return [leaf for part in shapes["parts"] for leaf in mesh_leaves(part)]
    return [shapes]


def shown(*objects, names):
    """The objects through the show pipeline, encoded and through JSON as the viewers send
    them, loaded by a measurement backend. Returns the backend and the mesh's leaves."""
    group, instances = to_ocpgroup(*objects, names=names)
    _, shapes, mapping = tessellate_group(group, instances, {"deviation": 0.1, "angular_tolerance": 0.2})
    model = orjson.loads(orjson.dumps(encode_kernel_shapes(mapping), default=default))
    backend = ViewerBackend()
    backend.load_model(model)
    return backend, {leaf["name"]: leaf for leaf in mesh_leaves(shapes)}


def distance(backend, id1, id2):
    backend.handle_event({"activeTool": "DistanceMeasurement"}, MessageType.UPDATES)
    response = backend.handle_event({"selectedShapeIDs": [id1, id2, False]}, MessageType.UPDATES)
    assert response["tool_type"] == "DistanceMeasurement"
    return response["result"][0]["distance"]


def properties(backend, id_):
    backend.handle_event({"activeTool": "PropertiesMeasurement"}, MessageType.UPDATES)
    return backend.handle_event({"selectedShapeIDs": [id_, "shift"]}, MessageType.UPDATES)


def test_both_parts_are_occt_shapes_in_the_backend():
    backend, leaves = shown(solidfunc_plate(), build123d_box(), names=["plate", "box"])
    assert backend.kernels[leaves["plate"]["id"]] == "OCCT"
    assert backend.kernels[leaves["box"]["id"]] == "OCCT"


def test_a_distance_between_a_solidfunc_and_a_build123d_part_is_measured():
    backend, leaves = shown(solidfunc_plate(), build123d_box(), names=["plate", "box"])
    assert distance(backend, leaves["plate"]["id"], leaves["box"]["id"]) == pytest.approx(20)


def test_every_face_of_the_solidfunc_part_is_selectable():
    part = solidfunc_plate()
    backend, leaves = shown(part, names=["plate"])
    plate = leaves["plate"]["id"]
    faces = [key for key in backend.model if key.startswith(f"{plate}/faces/")]
    assert len(faces) == len(sf.faces(part))
    response = properties(backend, plate)
    assert response["tool_type"] == "PropertiesMeasurement"
    assert orjson.dumps(response)


class SinkComms(Comms[None]):
    """A viewer connection that keeps what is sent."""

    def __init__(self):
        super().__init__()
        self.sent, self.backend = [], []

    def workspace_config(self):
        return {"_splash": False}

    def status(self):
        return {}

    def send_data(self, data, port=None, timeit=False):
        self.sent.append(data)

    def send_backend(self, data, port=None, timeit=False):
        self.backend.append(data)


def test_the_viewers_show_takes_both_parts_and_its_backend_measures_them():
    viewer = Viewer(Config(Session(SinkComms()), ()))
    viewer.show(solidfunc_plate(), build123d_box(), names=["plate", "box"])
    paths = [leaf["id"] for leaf in mesh_leaves(viewer.comms.sent[-1]["data"]["shapes"])]
    assert sorted(path.rsplit("/", 1)[-1] for path in paths) == ["box", "plate"]

    backend = ViewerBackend()
    backend.load_model(orjson.loads(orjson.dumps(viewer.comms.backend[-1]["model"], default=default)))
    plate, box = sorted(paths, key=lambda p: not p.endswith("plate"))
    assert distance(backend, plate, box) == pytest.approx(20)
