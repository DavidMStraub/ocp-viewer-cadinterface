# ocp-viewer-cadinterface

A plugin for the OCP viewers ([OCP CAD Viewer for VS Code](https://github.com/bernhard-42/vscode-ocp-cad-viewer),
OCP Viewer, Jupyter CadQuery, build123d Studio). With it, `show` and `show_all` display any
object that implements the [`__cad_interface__`](https://github.com/DavidMStraub/cad-interface)
protocol, and the viewer's measurement tools work on it, including between it and build123d
or CadQuery objects in the same scene.

```python
import build123d as bd
import solidfunc as sf          # a CAD library on a non-OCCT kernel
from ocp_vscode import show

plate = sf.box(size_x=80, size_y=50, size_z=10) - sf.cylinder(diameter=20, height=10)
cube = bd.Pos(65, 0, 5) * bd.Box(10, 10, 10)

show(plate, cube, names=["plate", "cube"])   # measure the 20 mm between them in the viewer
```

[examples/demo.ipynb](examples/demo.ipynb) has the full example.

## Install

```bash
pip install ocp-viewer-cadinterface
```

Install it in the environment your script runs in. Your script does not import it: the viewer
finds it through its entry point at the first `show`. A Jupyter kernel that has already shown
something needs a restart after the install.

The measurement backend's environment needs nothing extra, because the plugin hands only OCCT
shapes to the viewer (see below).

It needs ocp-tessellate 3.7 and, for the viewer, ocp-viewer-core 1.2 or later.

## What it shows

- A `ShapeDict` in any version 1 format: `"ocp"`, `"brep_binary"`, `"brep_text"`, `"step"`.
  The plugin asks for them in that order. `"ocp"` shapes are used as they are, without a copy.
- An `AssemblyDict`: a tree of groups, with the nodes' names, locations and colours. A node
  without a colour takes its parent's. Geometry used by several nodes is read and meshed once.
- Solids, shells, faces, wires, edges, vertices and compounds of them, including compounds that
  mix several kinds.

Names, colours and alphas passed to `show` take precedence over the producer's, as the protocol
asks consumers to do. An unnamed shape is named by its type, as an OCCT shape is.

build123d and CadQuery objects, and objects of your own subclasses of their classes, are never
taken by this plugin, even once they implement the protocol. The viewer draws them itself, with more information (joints, parents, materials).

## How it works

Every result becomes OCCT shapes, read with the OCCT binding ocp-tessellate runs on. From there
the shapes take the viewer's OCCT path: OCCT tessellates them, and the measurement backend
measures them as OCCT shapes. So the plugin has only the drawing half of a
[kernel plugin](https://bernhard-42.github.io/ocp_viewer_docs/plugins/overview/), one module
registered through the entry point group `ocp_viewer.kernels.show`, and no tessellation and no
backend of its own.

Each `show` calls `__cad_interface__` once per object, so a changed object is shown as it is now. What
was read is cached by its content, so the same STEP data is parsed once (a STEP header's time
stamp is ignored), and OCCT reuses its mesh.

## Limits

- The viewer shows and measures OCCT's reading of the producer's data (for solidfunc, of its
  STEP output), not the producer's kernel's own geometry. Showing a kernel's own geometry needs a
  kernel plugin. The two complement each other: the protocol makes any library visible with one
  method, and a kernel plugin makes one kernel first-class.
- Faces and edges can only be shown on their own if the producer implements the protocol on
  them. A face picked in the viewer does not map back to the producer's face: names of
  sub-shapes are not part of version 1 of the protocol.
- Kernel plugins are asked in no defined order. If a kernel with its own plugin also implemented
  the protocol, both plugins would claim its objects.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
pytest
ruff check . && ruff format --check .
```

The tests use producers written by hand with plain OCP, one per format, plus solidfunc and
build123d parts measured against each other through ocp-viewer-core's backend.

## Licence

MIT
