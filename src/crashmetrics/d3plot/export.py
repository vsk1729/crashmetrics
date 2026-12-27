"""d3plot results for other tools: VTU files (ParaView) and NumPy arrays."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import numpy as np
from numpy.typing import NDArray

from crashmetrics.d3plot.reader import D3plot, Parts, States, as_d3plot

__all__ = ["write_npz", "write_vtu"]

# Cell types of the VTK format: triangle, quadrilateral, line, tetrahedron,
# hexahedron.
_TRIANGLE, _QUAD, _LINE, _TETRA, _HEXAHEDRON = 5, 9, 3, 10, 12


def _array(name: str, a: NDArray[Any]) -> str:
    kind = {"f": "Float32", "i": "Int64", "u": "UInt8"}[a.dtype.kind]
    dtype = {"f": "<f4", "i": "<i8", "u": "u1"}[a.dtype.kind]
    raw = np.ascontiguousarray(a, dtype=dtype).tobytes()
    size = np.uint32(len(raw)).astype("<u4").tobytes()
    parts = f' NumberOfComponents="{a.shape[1]}"' if a.ndim == 2 else ""
    return (
        f'<DataArray type="{kind}" Name={quoteattr(name)}{parts} format="binary">'
        f"{base64.b64encode(size + raw).decode('ascii')}</DataArray>"
    )


def _cells(
    kind: str, nodes: NDArray[np.int64]
) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
    """Cell type of every element, and which of its nodes are used: triangles
    and tetrahedra repeat their last node in d3plot."""
    used = np.ones(nodes.shape, dtype=bool)
    if kind == "beam":
        return np.full(len(nodes), _LINE, dtype=np.uint8), used
    if kind == "shell":
        short = nodes[:, 2] == nodes[:, 3]
        used[short, 3:] = False
        return np.where(short, _TRIANGLE, _QUAD).astype(np.uint8), used
    short = np.all(nodes[:, 4:] == nodes[:, 3:4], axis=1)
    used[short, 4:] = False
    return np.where(short, _TETRA, _HEXAHEDRON).astype(np.uint8), used


def write_vtu(
    run: D3plot | str | Path,
    path: str | Path,
    states: States = -1,
    quantities: Sequence[str] = ("plastic_strain",),
    parts: Parts = None,
) -> list[Path]:
    """Write states as VTU files, which ParaView (free) and other VTK tools
    open.

    Every file has the deformed mesh, the displacement per node and, per
    element, the part ID, the element ID and the ``quantities`` (names of
    `D3plot.quantities`; NaN where an element type does not have one).
    Deleted elements are left out.

    Parameters
    ----------
    run:
        A `D3plot` or the path of one.
    path:
        The ``.vtu`` file. For several states a number is added to its name
        and a ``.pvd`` file written that lists them with their times: open
        that one.
    states:
        One state (default the last), several, or None for all.

    Returns
    -------
    list of Path
        The files written, the ``.pvd`` file last.
    """
    d3 = as_d3plot(run)
    one = isinstance(states, (int, np.integer))
    wanted = d3._state_list(states)
    target = Path(path)
    if target.suffix.lower() != ".vtu":
        target = target.with_name(target.name + ".vtu")
    known = {q for k in d3.kinds for q in d3.quantities(k)}
    unknown = [q for q in quantities if q not in known]
    if unknown:
        raise ValueError(f"Not in this file: {', '.join(unknown)}.")
    rows = d3.part_nodes(parts)
    place = np.zeros(d3.n_nodes, dtype=np.int64)
    place[rows] = np.arange(len(rows))
    if d3._layout.control["nel8"] < 0 and len(d3._rows("solid", parts)):
        raise ValueError(
            "Solids with 10 nodes cannot be written as VTU yet: choose parts "
            "without them."
        )
    found = [d3.elements(k, parts) for k in d3.kinds]
    elements = {e.kind: e for e in found if len(e)}
    cells = {k: _cells(k, e.nodes) for k, e in elements.items()}
    out = []
    for n, s in enumerate(wanted):
        name = target if one else target.with_name(f"{target.stem}_{n:04d}.vtu")
        keep = {
            k: d3.alive(k, s, parts) if d3.has_failure else np.ones(len(e), dtype=bool)
            for k, e in elements.items()
        }
        connectivity, sizes, types, part_ids, element_ids = (
            np.concatenate(pieces)
            for pieces in zip(
                *(
                    (
                        place[e.nodes[keep[k]][cells[k][1][keep[k]]]],
                        cells[k][1][keep[k]].sum(axis=1),
                        cells[k][0][keep[k]],
                        e.part_ids[keep[k]],
                        e.ids[keep[k]],
                    )
                    for k, e in elements.items()
                ),
                strict=True,
            )
        )
        columns = [_array("part_id", part_ids), _array("element_id", element_ids)]
        for q in quantities:
            values = [
                d3.values(q, k, s, parts)[keep[k]]
                if q in d3.quantities(k)
                else np.full(int(keep[k].sum()), np.nan)
                for k in elements
            ]
            columns.append(_array(q, np.concatenate(values)))
        x = d3._nodal_values("coordinates", s, rows)
        lines = [
            '<?xml version="1.0"?>',
            '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',
            "<UnstructuredGrid>",
            f'<Piece NumberOfPoints="{len(rows)}" NumberOfCells="{len(types)}">',
            '<PointData Vectors="displacement">',
            _array("displacement", x - d3.nodes[rows]),
            _array("node_id", d3.node_ids[rows]),
            "</PointData>",
            "<CellData>",
            *columns,
            "</CellData>",
            "<Points>",
            _array("Points", x),
            "</Points>",
            "<Cells>",
            _array("connectivity", connectivity),
            _array("offsets", np.cumsum(sizes).astype(np.int64)),
            _array("types", types),
            "</Cells>",
            "</Piece>",
            "</UnstructuredGrid>",
            "</VTKFile>",
        ]
        name.write_text("\n".join(lines), encoding="ascii")
        out.append(name)
    if not one:
        index = target.with_suffix(".pvd")
        sets = [
            f'<DataSet timestep="{d3.time[s]:.9g}" file={quoteattr(p.name)}/>'
            for s, p in zip(wanted, out, strict=True)
        ]
        index.write_text(
            "\n".join(
                [
                    '<?xml version="1.0"?>',
                    '<VTKFile type="Collection" version="0.1" '
                    'byte_order="LittleEndian">',
                    "<Collection>",
                    *sets,
                    "</Collection>",
                    "</VTKFile>",
                ]
            ),
            encoding="ascii",
        )
        out.append(index)
    return out


def write_npz(
    run: D3plot | str | Path,
    path: str | Path,
    quantities: Sequence[str] = ("plastic_strain",),
    parts: Parts = None,
    states: States = None,
) -> Path:
    """Write the fields of a run as arrays for training a model on the mesh.

    The compressed ``.npz`` file (``numpy.load``) holds:

    - ``time``: (states,)
    - ``node_id``: (nodes,); ``coordinates``: initial, (nodes, 3);
      ``displacement``: (states, nodes, 3)
    - per element type, e.g. ``shell``: ``shell_id``, ``shell_part``
      (elements,), ``shell_nodes``: rows of the nodes above,
      ``shell_alive``: (states, elements), and one array (states,
      elements) per quantity the type has, e.g. ``shell_plastic_strain``
      (NaN for deleted elements)
    - ``part_id`` and ``part_name``

    Values are in single precision, as in most d3plots.
    """
    d3 = as_d3plot(run)
    wanted = d3._state_list(states)
    rows = d3.part_nodes(parts)
    chosen = d3.select_parts(parts)
    data: dict[str, NDArray[Any]] = {
        "time": d3.time[wanted],
        "node_id": d3.node_ids[rows],
        "coordinates": d3.nodes[rows].astype(np.float32),
        "displacement": np.array(
            [
                d3._nodal_values("displacement", s, rows).astype(np.float32)
                for s in wanted
            ]
        ).reshape(len(wanted), len(rows), 3),
        "part_id": np.array(chosen, dtype=np.int64),
        "part_name": np.array([d3.parts[p].name for p in chosen], dtype=np.str_),
    }
    known = {q for k in d3.kinds for q in d3.quantities(k)}
    unknown = [q for q in quantities if q not in known]
    if unknown:
        raise ValueError(f"Not in this file: {', '.join(unknown)}.")
    for kind in d3.kinds:
        e = d3.elements(kind, parts)
        if not len(e):
            continue
        data[f"{kind}_id"] = e.ids
        data[f"{kind}_part"] = e.part_ids
        data[f"{kind}_nodes"] = np.searchsorted(rows, e.nodes)
        if d3.has_failure:
            data[f"{kind}_alive"] = np.array([d3.alive(kind, s, parts) for s in wanted])
        for q in quantities:
            if q in d3.quantities(kind):
                data[f"{kind}_{q}"] = np.array(
                    [d3.values(q, kind, s, parts).astype(np.float32) for s in wanted]
                )
    p = Path(path)
    if p.suffix != ".npz":
        p = p.with_name(p.name + ".npz")
    np.savez_compressed(p, **data)  # type: ignore[arg-type]
    return p
