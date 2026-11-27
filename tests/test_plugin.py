"""How the plugin is found, and what it leaves to others."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import build123d as bd
import pytest
from ocp_tessellate.convert import to_ocpgroup
from ocp_tessellate.kernels import is_external_object
from producers import Producer, box


def _in_a_fresh_process(script):
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parent))
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)], env=env, capture_output=True, text=True, check=False
    )


def test_the_entry_point_is_declared_for_the_kernel_tag():
    pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    assert (
        '[project.entry-points."ocp_viewer.kernels.show"]\ncadinterface = "ocp_viewer_cadinterface.show"\n' in pyproject
    )
    assert "ocp_viewer.kernels.backend" not in pyproject


def test_a_script_that_never_imports_the_plugin_draws_a_producer():
    result = _in_a_fresh_process(
        """
        import sys
        from ocp_tessellate.convert import to_ocpgroup
        from producers import Producer, box
        assert "ocp_viewer_cadinterface" not in sys.modules
        group, instances = to_ocpgroup(Producer(box(), "step"), names=["part"])
        assert group.objects[0].kind == "solid" and len(instances) == 1
        assert "ocp_viewer_cadinterface.show" in sys.modules
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("Kernel plugin 'cadinterface' registered for drawing") == 1


def test_the_backend_needs_nothing_of_the_plugin():
    """The backend's model holds plain OCCT leaves: no kernel tag, so the backend's
    process never looks for a plugin of ours."""
    result = _in_a_fresh_process(
        """
        import sys
        from ocp_tessellate.convert import tessellate_group, to_ocpgroup
        from ocp_tessellate.kernels import encode_kernel_shapes
        from producers import Producer, box
        group, instances = to_ocpgroup(Producer(box(), "brep_text"), names=["part"])
        _, _, mapping = tessellate_group(group, instances, {"deviation": 0.1, "angular_tolerance": 0.2})
        def leaves(m):
            for p in m["parts"]:
                yield from leaves(p) if p.get("parts") is not None else [p]
        [leaf] = leaves(encode_kernel_shapes(mapping))
        assert not (isinstance(leaf["shape"], dict) and "kernel" in leaf["shape"]), leaf["shape"]
        """
    )
    assert result.returncode == 0, result.stderr


def test_build123d_objects_are_not_claimed():
    assert not is_external_object(bd.Box(1, 1, 1))
    assert not is_external_object(bd.Pos(1, 2, 3))


def test_build123d_objects_are_not_claimed_once_they_implement_the_protocol(monkeypatch):
    def produce(self, *, accept=None):
        raise AssertionError("ocp-tessellate draws build123d objects itself")

    monkeypatch.setattr(bd.Shape, "__cad_interface__", produce, raising=False)
    part = bd.Box(1, 2, 3)
    assert not is_external_object(part)
    group, _ = to_ocpgroup(part, names=["box"])
    assert group.objects[0].kind == "solid"


class CustomBox(bd.Box):
    """A user's subclass, defined outside build123d."""


def test_subclasses_of_build123d_classes_are_not_claimed(monkeypatch):
    monkeypatch.setattr(bd.Shape, "__cad_interface__", lambda self, *, accept=None: None, raising=False)
    assert CustomBox.__module__ == __name__
    assert not is_external_object(CustomBox(1, 2, 3))


def test_cadquery_objects_are_not_claimed(monkeypatch):
    cq = pytest.importorskip("cadquery")
    monkeypatch.setattr(cq.Shape, "__cad_interface__", lambda self, *, accept=None: None, raising=False)
    assert not is_external_object(cq.Workplane().box(1, 1, 1).val())


def test_a_raw_occt_shape_is_never_the_plugins():
    assert not is_external_object(box())


def test_a_class_is_not_a_producer():
    assert not is_external_object(Producer)
