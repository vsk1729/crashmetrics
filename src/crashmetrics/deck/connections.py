"""Parts that are joined to nothing: the bracket that falls off in the run.

`loose_parts` follows everything that holds a model together and returns
the groups of parts that hang together. In a complete car there is one
large group; whatever is in another group is not attached to it.

Counted as a joint: shared nodes, rigid parts, nodal rigid bodies, extra
nodes, merged rigid bodies, node sets and spot welds of
``*CONSTRAINED``, joints, springs, belts, and tied, spot weld and tiebreak
contacts. For contacts the geometry is checked as the solver does: a node
is tied only if it is close enough to a segment, so a weld listed in the
contact but 5 mm away from the sheet joins nothing. Sliding contact is not
a joint.

It looks at pieces, not only at part IDs: a part with two separate pieces,
of which one is attached and one is not, is found too.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from crashmetrics.deck._fields import is_param, split_line, to_int
from crashmetrics.deck.bulk import (
    Elements,
    _file_offset,
    elements,
    nodes,
    record_id,
    sets,
)
from crashmetrics.deck.model import model_summary
from crashmetrics.deck.reader import Block, Deck

__all__ = ["LooseParts", "PartGroup", "PartPiece", "Tie", "loose_parts"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_SURFACE = {
    0: "set_segment",
    1: "set_shell",
    2: "set_part",
    3: "part",
    4: "set_node",
    6: "set_part",
}
"""Contact SSTYP / MSTYP -> what SSID / MSID is (5: all parts)."""

_STATUS = {
    "main": "the main group",
    "free": "FREE: joined to nothing",
    "weld": "WELDS joined to nothing",
    "rigid": "rigid body on its own",
    "held": "on its own, held by a boundary condition",
}


@dataclass(frozen=True)
class PartPiece:
    """What a group has of one part."""

    id: int
    title: str
    elements: int
    of: int
    """Elements of the whole part."""

    @property
    def whole(self) -> bool:
        return self.elements == self.of

    def __str__(self) -> str:
        name = f"{self.id} {self.title}".strip()
        if self.whole:
            return name
        return f"{name} ({self.elements} of its {self.of} elements)"


@dataclass(frozen=True)
class PartGroup:
    """Parts, or pieces of parts, that hang together."""

    status: str
    """``main`` (the group with most parts), ``free``, ``weld`` (weld
    elements only), ``rigid`` (one rigid body: a wall, an impactor) or
    ``held`` (fixed or moved by a boundary condition)."""
    parts: tuple[PartPiece, ...]
    elements: int
    mass: float
    """Model mass unit; the mass of a part is shared by element count."""
    centre: tuple[float, float, float]
    """Middle of the box around its nodes."""
    size: tuple[float, float, float]
    node: int
    """One of its nodes, to find it in a pre-processor."""
    pieces: int = 1
    """Separate pieces (more than 1 only for welds, listed together)."""

    def names(self, n: int = 3) -> str:
        more = f" and {len(self.parts) - n} more" if len(self.parts) > n else ""
        return ", ".join(str(p) for p in self.parts[:n]) + more


@dataclass(frozen=True)
class Tie:
    """What a tied, spot weld or tiebreak contact really ties."""

    contact: str
    nodes: int
    """Nodes of its tied side (SURFA)."""
    tied: int
    """Of these, near enough to a segment of the other side."""
    where: str
    chosen: bool = False
    """The nodes were chosen for this contact (a node or segment set, or
    welds), so each of them should be tied. Of a whole part only the side
    that faces the other part is."""

    @property
    def suspect(self) -> bool:
        return self.tied == 0 or (self.chosen and self.tied < self.nodes)


@dataclass(frozen=True)
class LooseParts:
    deck: str
    groups: tuple[PartGroup, ...]
    """All groups, the main one first."""
    ties: tuple[Tie, ...]
    unit_system: str | None
    notes: tuple[str, ...] = ()

    @property
    def free(self) -> tuple[PartGroup, ...]:
        """The groups to look at: joined to nothing and held by nothing."""
        return tuple(g for g in self.groups if g.status in ("free", "weld"))

    @property
    def passed(self) -> bool:
        return not self.free

    def line(self) -> str:
        """The result in one line."""
        others = len(self.groups) - 1
        if others <= 0:
            return "all parts hang together"
        kinds: dict[str, int] = defaultdict(int)
        for g in self.groups[1:]:
            kinds[g.status] += 1
        words = {
            "free": "joined to nothing",
            "weld": "welds joined to nothing",
            "rigid": "rigid on its own",
            "held": "held by a boundary condition",
        }
        text = ", ".join(f"{n} {words[k]}" for k, n in kinds.items())
        return f"{others} group{'s' if others > 1 else ''} beside the main one: {text}"

    def summary(self, max_items: int = 10) -> str:
        lines = [f"{self.deck}: {self.line()}"]
        for n, g in enumerate(self.groups[: max_items + 1]):
            unit = self.unit_system or "model units"
            at = ", ".join(f"{x:.4g}" for x in g.centre)
            pieces = f", {g.pieces} pieces" if g.pieces > 1 else ""
            lines.append(
                f"  {n or 'Main'}{'.' if n else ':'} {_STATUS[g.status]}: {g.names()}"
            )
            lines.append(
                f"     {g.elements} elements{pieces}, mass {g.mass:.4g}, around "
                f"({at}) [{unit}], node {g.node}"
            )
        if len(self.groups) > max_items + 1:
            lines.append(f"  ... {len(self.groups) - max_items - 1} more groups")
        for t in self.ties:
            if t.suspect:
                lines.append(
                    f"  {t.contact} ({t.where}): {t.tied} of {t.nodes} nodes are "
                    "near enough to be tied"
                )
        lines += [f"  Note: {x}" for x in self.notes]
        return "\n".join(lines)

    def table(self) -> str:
        rows = [
            "| | Group | Elements | Mass | Around | Node |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for g in self.groups:
            at = ", ".join(f"{x:.4g}" for x in g.centre)
            rows.append(
                f"| {g.status} | {g.names()} | {g.elements} | {g.mass:.4g} | {at} | "
                f"{g.node} |"
            )
        return "\n".join(rows)


# --- Connected sets of nodes --------------------------------------------------


def _components(n: int, a: IntArray, b: IntArray) -> IntArray:
    """Label of each of ``n`` nodes: the smallest node it is connected to
    by the edges a-b."""
    label = np.arange(n, dtype=np.int64)
    while len(a):
        la, lb = label[a], label[b]
        apart = la != lb
        a, b, la, lb = a[apart], b[apart], la[apart], lb[apart]
        if not len(a):
            break
        np.minimum.at(label, np.maximum(la, lb), np.minimum(la, lb))
        while True:
            up = label[label]
            if np.array_equal(up, label):
                break
            label = up
    return label


class _Graph:
    """Nodes, rigid bodies and what joins them."""

    def __init__(self, ids: IntArray) -> None:
        self.ids = ids
        self.n = len(ids)
        self.bodies: dict[int, int] = {}
        """Rigid part or nodal rigid body -> its own place after the nodes."""
        self.a: list[IntArray] = []
        self.b: list[IntArray] = []

    def rows(self, node_ids: Iterable[int] | IntArray) -> IntArray:
        q = np.asarray(
            node_ids if isinstance(node_ids, np.ndarray) else list(node_ids),
            dtype=np.int64,
        )
        if not len(q) or not self.n:
            return np.zeros(0, dtype=np.int64)
        at = np.clip(np.searchsorted(self.ids, q), 0, self.n - 1)
        return np.asarray(at[self.ids[at] == q])

    def edges(self, a: IntArray, b: IntArray) -> None:
        self.a.append(np.asarray(a, dtype=np.int64))
        self.b.append(np.asarray(b, dtype=np.int64))

    def join(self, rows: IntArray) -> None:
        """All these rows hang together."""
        if len(rows) > 1:
            self.edges(np.full(len(rows) - 1, rows[0]), rows[1:])

    def body(self, pid: int) -> int:
        return self.bodies.setdefault(pid, self.n + len(self.bodies))

    def attach(self, rows: IntArray, pid: int) -> None:
        self.edges(rows, np.full(len(rows), self.body(pid)))

    def labels(self) -> IntArray:
        none = [np.zeros(0, dtype=np.int64)]
        return _components(
            self.n + len(self.bodies),
            np.concatenate(self.a or none),
            np.concatenate(self.b or none),
        )


# --- Which nodes are near enough to a segment ---------------------------------


def _triangle_distance(p: FloatArray, t: FloatArray) -> FloatArray:
    """Distance of points (n x 3) from triangles (n x 3 x 3)."""
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    normal = np.cross(b - a, c - a)
    nn = np.einsum("ij,ij->i", normal, normal)
    safe = np.where(nn > 0, nn, 1.0)
    out = np.full(len(p), np.inf)
    w = p - a
    v2 = np.einsum("ij,ij->i", np.cross(b - a, w), normal) / safe
    v1 = np.einsum("ij,ij->i", np.cross(w, c - a), normal) / safe
    inside = (nn > 0) & (v1 >= 0) & (v2 >= 0) & (v1 + v2 <= 1)
    out[inside] = (np.abs(np.einsum("ij,ij->i", w, normal)) / np.sqrt(safe))[inside]
    for s, e in ((a, b), (b, c), (c, a)):
        d = e - s
        dd = np.einsum("ij,ij->i", d, d)
        u = np.einsum("ij,ij->i", p - s, d) / np.where(dd > 0, dd, 1.0)
        q = s + np.clip(u, 0, 1)[:, None] * d
        out = np.minimum(out, np.linalg.norm(p - q, axis=1))
    return out


def _near(
    points: FloatArray,
    faces: FloatArray,
    reach: FloatArray,
) -> tuple[IntArray, IntArray]:
    """(point, face) pairs whose boxes, grown by the ``reach`` of the face,
    overlap. Points are sorted into cells, and each face looks only into the
    cells it touches."""
    empty = np.zeros(0, dtype=np.int64)
    lo = faces.min(axis=1) - reach[:, None]
    hi = faces.max(axis=1) + reach[:, None]
    p0, p1 = points.min(axis=0), points.max(axis=0)
    keep = np.flatnonzero(np.all((hi >= p0) & (lo <= p1), axis=1))
    if not len(keep):
        return empty, empty
    lo, hi = np.maximum(lo[keep], p0), np.minimum(hi[keep], p1)
    cell = max(float(np.median((hi - lo).max(axis=1))), float((p1 - p0).max()) / 2e5)
    cell = cell or 1.0
    dims = ((p1 - p0) // cell).astype(np.int64) + 1
    step = np.array([1, dims[0], dims[0] * dims[1]], dtype=np.int64)
    key = ((points - p0) // cell).astype(np.int64) @ step
    order = np.argsort(key, kind="stable")
    key = key[order]
    first = ((lo - p0) // cell).astype(np.int64)
    count = ((hi - p0) // cell).astype(np.int64) - first + 1
    out_p: list[IntArray] = []
    out_f: list[IntArray] = []
    shapes, which = np.unique(count, axis=0, return_inverse=True)
    which = which.ravel()
    for s, shape in enumerate(shapes):
        members = np.flatnonzero(which == s)
        if int(np.prod(shape)) > 4096:  # a very large face: try every point
            for f in members:
                hit = np.flatnonzero(
                    np.all((points >= lo[f]) & (points <= hi[f]), axis=1)
                )
                out_p.append(hit)
                out_f.append(np.full(len(hit), keep[f]))
            continue
        grid = np.stack(
            np.meshgrid(*[np.arange(k) for k in shape], indexing="ij"), axis=-1
        ).reshape(-1, 3)
        for part in np.array_split(members, max(1, len(members) * len(grid) // 2**22)):
            keys = (first[part][:, None, :] + grid[None]) @ step
            start = np.searchsorted(key, keys, side="left").ravel()
            stop = np.searchsorted(key, keys, side="right").ravel()
            face = np.repeat(keep[part], len(grid))
            n = stop - start
            some = n > 0
            start, n, face = start[some], n[some], face[some]
            if not len(n):
                continue
            total = int(n.sum())
            at = np.arange(total) - np.repeat(np.cumsum(n) - n, n) + np.repeat(start, n)
            out_p.append(order[at])
            out_f.append(np.repeat(face, n))
    if not out_p:
        return empty, empty
    return np.concatenate(out_p), np.concatenate(out_f)


def _tied_pairs(
    points: FloatArray,
    t_points: FloatArray,
    faces: FloatArray,
    t_faces: FloatArray,
    fixed: float | None,
) -> tuple[IntArray, IntArray]:
    """(point, face) pairs within the tying distance of the solver: the
    larger of 0.6 times the sum of both thicknesses and 0.05 times the
    shorter diagonal of the segment, or ``fixed``."""
    d1 = np.linalg.norm(faces[:, 2] - faces[:, 0], axis=1)
    d2 = np.linalg.norm(faces[:, 3] - faces[:, 1], axis=1)
    by_size = 0.05 * np.minimum(d1, np.where(d2 > 0, d2, d1))
    if fixed is not None:
        reach = np.full(len(faces), fixed)
    else:
        reach = np.maximum(
            0.6 * (t_faces + float(np.max(t_points, initial=0.0))), by_size
        )
    p, f = _near(points, faces, reach)
    if not len(p):
        return p, f
    limit = (
        np.full(len(p), fixed)
        if fixed is not None
        else np.maximum(0.6 * (t_points[p] + t_faces[f]), by_size[f])
    )
    limit = limit * (1 + 1e-9)
    ok = np.zeros(len(p), dtype=bool)
    for chunk in np.array_split(np.arange(len(p)), len(p) // 500_000 + 1):
        x, q = points[p[chunk]], faces[f[chunk]]
        d = np.minimum(
            _triangle_distance(x, q[:, [0, 1, 2]]),
            _triangle_distance(x, q[:, [0, 2, 3]]),
        )
        ok[chunk] = d <= limit[chunk]
    return p[ok], f[ok]


# --- The model ----------------------------------------------------------------

_HEX_FACES = np.array(
    [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
)


def _segments(e: Elements, mask: NDArray[np.bool_]) -> tuple[IntArray, IntArray]:
    """Surface segments (node IDs, n x 4) of elements, and their part."""
    ns, pid = e.nodes[mask], e.parts[mask]
    if e.kind == "shell":
        q = ns[:, :4].copy()
        q[:, 3] = np.where(q[:, 3] > 0, q[:, 3], q[:, 2])
        return q, pid
    ns = np.where(ns > 0, ns, ns[:, 3:4])
    q = ns[:, _HEX_FACES].reshape(-1, 4)
    pid = np.repeat(pid, 6)
    s = np.sort(q, axis=1)
    flat = (s[:, 1:] != s[:, :-1]).sum(axis=1) >= 2  # three different nodes
    q, pid, s = q[flat], pid[flat], s[flat]
    _, at, n = np.unique(s, axis=0, return_index=True, return_counts=True)
    at = at[n == 1]  # inside the part a face belongs to two solids
    return q[at], pid[at]


class _Model:
    def __init__(self, deck: Deck) -> None:
        self.deck = deck
        nd = nodes(deck)
        ids, at = np.unique(nd.ids, return_index=True)
        self.xyz = nd.xyz[at]
        self.g = _Graph(ids)
        self.elements = elements(deck)
        self.sets = sets(deck)
        self.summary = model_summary(deck)
        self.parts = {p.id: p for p in self.summary.parts}
        self.thickness = {
            p.id: p.thickness for p in self.summary.parts if p.thickness > 0
        }
        self.notes: list[str] = []
        self.held: list[IntArray] = []
        self.ties: list[Tie] = []

    # Reading ------------------------------------------------------------------

    def set_members(self, kind: str, sid: int, where: str) -> list[int]:
        s = self.sets.get((kind, sid))
        if s is None:
            return []
        if not s.resolved:
            self.notes.append(
                f"{kind} set {sid} ({where}) is of a type that is not read: what it "
                "joins is not counted."
            )
        return s.members

    def node_set(self, sid: int, where: str) -> IntArray:
        return self.g.rows(self.set_members("node", sid, where))

    def ints(self, block: Block, line: str, n: int = 8, width: int = 10) -> list[int]:
        out = []
        for text, _ in split_line(line, [20 if block.long else width] * n):
            try:
                if is_param(text):
                    v = float(
                        block.file.deck.resolver(block.file)(
                            text.strip().lstrip("-&").lower()
                        )
                    )
                    out.append(int(v))
                else:
                    out.append(to_int(text))
            except (ValueError, KeyError):
                out.append(0)
        return out

    def part_nodes(self, pids: Iterable[int]) -> IntArray:
        """Rows of the nodes of the elements of these parts."""
        wanted = np.array(sorted(set(pids)), dtype=np.int64)
        found = []
        for kind, e in self.elements.items():
            m = np.isin(e.parts, wanted)
            if m.any():
                found.append(np.unique(_own_nodes(kind, e.nodes[m])))
        return (
            np.unique(self.g.rows(np.concatenate(found))) if found else self.g.rows([])
        )

    # Joints -------------------------------------------------------------------

    def mesh(self) -> None:
        for kind, e in self.elements.items():
            ns = _own_nodes(kind, e.nodes)
            for j in range(1, ns.shape[1]):
                both = (ns[:, 0] > 0) & (ns[:, j] > 0)
                a = self._row(ns[both, 0])
                b = self._row(ns[both, j])
                ok = (a >= 0) & (b >= 0)
                self.g.edges(a[ok], b[ok])
            for i, mid in e.mid_nodes.items():
                self.g.join(self.g.rows([int(e.nodes[i, 0]), *mid]))

    def _row(self, ids: IntArray) -> IntArray:
        """Rows of node IDs, -1 where missing (keeps the length)."""
        if not self.g.n:
            return np.full(len(ids), -1, dtype=np.int64)
        at = np.clip(np.searchsorted(self.g.ids, ids), 0, self.g.n - 1)
        return np.where(self.g.ids[at] == ids, at, -1)

    def rigid(self) -> None:
        for p in self.summary.parts:
            if p.rigid:
                self.g.attach(self.part_nodes([p.id]), p.id)
        for r in self.deck.records("CONSTRAINED_NODAL_RIGID_BODY*"):
            pid = record_id(r, "pid", "part")
            nsid = record_id(r, "nsid", "set_node") or pid
            self.g.attach(self.node_set(nsid, r.block.where()), pid)
        for r in self.deck.records("CONSTRAINED_EXTRA_NODES_NODE"):
            self.g.attach(
                self.g.rows([record_id(r, "nid", "node")]), record_id(r, "pid", "part")
            )
        for r in self.deck.records("CONSTRAINED_EXTRA_NODES_SET"):
            rows = self.node_set(record_id(r, "nsid", "set_node"), r.block.where())
            self.g.attach(rows, record_id(r, "pid", "part"))
        for r in self.deck.records("CONSTRAINED_RIGID_BODIES*"):
            a = self.g.body(record_id(r, "pidl", "part"))
            b = self.g.body(record_id(r, "pidc", "part"))
            self.g.edges(np.array([a]), np.array([b]))

    def constraints(self) -> None:
        done = (
            "CONSTRAINED_NODAL_RIGID_BODY",
            "CONSTRAINED_EXTRA_NODES",
            "CONSTRAINED_RIGID_BODIES",
            "CONSTRAINED_RIGID_BODY",
            "CONSTRAINED_GLOBAL",
            "CONSTRAINED_JOINT_STIFFNESS",
        )
        unread: dict[str, str] = {}
        for b in self.deck.find("CONSTRAINED_*"):
            k = b.keyword
            if k.startswith(done):
                continue
            words = k.split("_")[1:]
            data = [t for _, t in b.data_lines()]
            if k.startswith("CONSTRAINED_SPOTWELD"):
                for r in b.records():
                    ids = [record_id(r, n, "node") for n in ("n1", "n2")]
                    self.g.join(self.g.rows(ids))
            elif k.startswith("CONSTRAINED_INTERPOLATION_SPOTWELD"):
                self.point_welds(b)
            elif words[0] == "JOINT":
                self.joints(b, words, data)
            elif words[:2] in (["NODE", "SET"], ["GENERALIZED", "WELD"]):
                head = int("ID" in words)
                n = head + 1 if words[0] == "GENERALIZED" else len(data)
                for line in data[head:n]:
                    off = _file_offset(b.file, "set_node")
                    self.g.join(self.node_set(self.ints(b, line)[0] + off, b.where()))
            elif words[:2] == ["TIED", "NODES"]:
                for line in data:
                    self.coincident(b, self.ints(b, line)[0])
            elif words[0] == "RIVET":
                step = 2 if "ID" in words else 1
                for line in data[step - 1 :: step]:
                    self.join_ids(b, self.ints(b, line)[:2])
            elif words[0] == "ADAPTIVITY":
                for line in data:
                    self.join_ids(b, self.ints(b, line)[:3])
            elif words[:3] == ["SHELL", "TO", "SOLID"]:
                for line in data:
                    nid, sid = self.ints(b, line)[:2]
                    rows = self.node_set(
                        sid + _file_offset(b.file, "set_node"), b.where()
                    )
                    one = self.g.rows([nid + _file_offset(b.file, "node")])
                    self.g.join(np.concatenate([one, rows]))
            elif words[0] == "INTERPOLATION" and data:
                self.interpolation(b, data)
            elif words[0] == "LINEAR":
                self.join_ids(b, [self.ints(b, line)[0] for line in data[1:]])
            else:
                unread.setdefault(k, b.where())
        for k, where in unread.items():
            self.notes.append(f"*{k} ({where}) is not read: it may join parts.")

    def join_ids(self, b: Block, ids: Iterable[int]) -> None:
        off = _file_offset(b.file, "node")
        self.g.join(self.g.rows([i + off for i in ids if i > 0]))

    def joints(self, b: Block, words: list[str], data: list[str]) -> None:
        """N1, N3, N5 are on one body and N2, N4, N6 on the other."""
        head = int(bool({"ID", "TITLE"} & set(words)))
        extra = int("LOCAL" in words) + 2 * int("FAILURE" in words)
        for i in range(head, len(data), 1 + head + extra):
            self.join_ids(b, self.ints(b, data[i])[:6])

    def interpolation(self, b: Block, data: list[str]) -> None:
        """One dependent node (or set) and its independent nodes or sets."""
        first = self.ints(b, data[0])
        by_set = first[4] == 1
        off_n, off_s = _file_offset(b.file, "node"), _file_offset(b.file, "set_node")
        rows = [self.g.rows([first[1] + off_n])]
        for line in data[1:]:
            i = self.ints(b, line)[0]
            if i <= 0:
                continue
            rows.append(
                self.node_set(i + off_s, b.where())
                if by_set
                else self.g.rows([i + off_n])
            )
        self.g.join(np.concatenate(rows))

    def coincident(self, b: Block, sid: int) -> None:
        """Nodes of a set that are at the same place."""
        rows = self.node_set(sid + _file_offset(b.file, "set_node"), b.where())
        if len(rows) < 2:
            return
        size = float(np.max(np.ptp(self.xyz[rows], axis=0))) or 1.0
        place = np.round(self.xyz[rows] / (size * 1e-6)).astype(np.int64)
        _, which = np.unique(place, axis=0, return_inverse=True)
        which = which.ravel()
        first = np.zeros(len(which), dtype=np.int64)
        first[which[::-1]] = rows[::-1]
        self.g.edges(first[which], rows)

    def point_welds(self, b: Block) -> None:
        """``*CONSTRAINED_INTERPOLATION_SPOTWELD``: points between two sheets."""
        for r in b.records():
            rows = self.node_set(record_id(r, "nsid", "set_node"), b.where())
            reach = max(float(r.get("thick", 0)), float(r.get("r", 0)))
            for name in ("pid1", "pid2"):
                quads, _ = self.part_faces([record_id(r, name, "part")])
                self.tie(rows, None, quads, None, reach)

    def belts(self) -> None:
        belts = self.elements.get("seatbelt")
        if belts is None:
            return
        first = dict(zip(belts.ids.tolist(), belts.nodes[:, 0].tolist()))
        for b in self.deck.find("ELEMENT_SEATBELT_*"):
            off = _file_offset(b.file, "seatbelt")
            noff = _file_offset(b.file, "node")
            data = [t for _, t in b.data_lines()]
            if b.keyword.endswith("SLIPRING"):
                for line in data:
                    f = self.ints(b, line)
                    ids = [first.get(f[1] + off, 0), first.get(f[2] + off, 0)]
                    self.g.join(self.g.rows([*ids, f[4] + noff]))
            elif b.keyword.endswith("RETRACTOR"):
                for line in data[::2]:
                    f = self.ints(b, line)
                    self.g.join(self.g.rows([first.get(f[2] + off, 0), f[1] + noff]))

    # Tied contacts ------------------------------------------------------------

    def part_faces(self, pids: Iterable[int] | None) -> tuple[IntArray, IntArray]:
        """Segments of parts (None: all), and the part of each."""
        q, p = [], []
        wanted = None if pids is None else np.array(sorted(set(pids)), dtype=np.int64)
        for kind in ("shell", "solid", "tshell"):
            e = self.elements.get(kind)
            if e is None:
                continue
            m = (
                np.ones(len(e.ids), dtype=bool)
                if wanted is None
                else np.isin(e.parts, wanted)
            )
            if m.any():
                a, b = _segments(e, m)
                q.append(a)
                p.append(b)
        if not q:
            return np.zeros((0, 4), dtype=np.int64), np.zeros(0, dtype=np.int64)
        return np.concatenate(q), np.concatenate(p)

    def tie(
        self,
        rows: IntArray,
        t_rows: FloatArray | None,
        quads: IntArray,
        t_quads: FloatArray | None,
        fixed: float | None,
    ) -> int:
        """Join nodes to the segments they are near enough to; the number of
        nodes that found one."""
        at = self._row(quads.ravel()).reshape(-1, 4)
        ok = np.all(at >= 0, axis=1)
        at = at[ok]
        if not len(rows) or not len(at):
            return 0
        p, f = _tied_pairs(
            self.xyz[rows],
            np.zeros(len(rows)) if t_rows is None else t_rows,
            self.xyz[at],
            np.zeros(len(at)) if t_quads is None else t_quads[ok],
            fixed,
        )
        other = np.all(at[f] != rows[p][:, None], axis=1)  # not its own segment
        p, f = p[other], f[other]
        self.g.edges(rows[p], at[f, 0])
        return len(np.unique(p))

    def side(
        self, kind: int, i: int, where: str
    ) -> tuple[IntArray, IntArray, IntArray] | None:
        """(rows of nodes, segments, part of each segment) of a contact
        side; None if it is not read."""
        none = np.zeros((0, 4), dtype=np.int64), np.zeros(0, dtype=np.int64)
        if kind == 4:
            return self.node_set(i, where), *none
        if kind == 0 and i:
            s = self.sets.get(("segment", i))
            if s is None or not s.resolved:
                return None
            q = np.array(
                [
                    [*x, x[-1]][:4] if len(x) == 3 else x[:4]
                    for x in s.segments
                    if len(x) >= 3
                ],
                dtype=np.int64,
            ).reshape(-1, 4)
            return (
                np.unique(self.g.rows(q.ravel())),
                q,
                np.zeros(len(q), dtype=np.int64),
            )
        if kind == 1:
            s = self.sets.get(("shell", i))
            e = self.elements.get("shell")
            if s is None or not s.resolved or e is None:
                return None
            q, p = _segments(e, np.isin(e.ids, np.array(s.members, dtype=np.int64)))
            return np.unique(self.g.rows(q.ravel())), q, p
        pids: Iterable[int]
        if kind == 3:
            pids = [i]
        elif kind == 2 and i:
            pids = self.set_members("part", i, where)
        elif kind == 6:
            out = set(self.set_members("part", i, where))
            pids = [p for p in self.parts if p not in out]
        elif kind in (0, 2, 5):
            pids = list(self.parts)
        else:
            return None
        q, p = self.part_faces(pids)
        return self.part_nodes(pids), q, p

    def contacts(self) -> None:
        for r in self.deck.records("CONTACT_*"):
            sub = r.block.subtype
            if not ("TIED" in sub or "SPOTWELD" in sub or "TIEBREAK" in sub):
                continue
            where = r.block.where()
            name = f"*{r.block.keyword}"
            if r.get("cid"):
                name += f" {record_id(r, 'cid', 'contact')}"
            sides = []
            for s in ("s", "m"):
                kind = int(r.get(f"{s}styp", 0))
                i = int(r.get(f"{s}sid", 0))
                if i > 0 and kind in _SURFACE:
                    i += _file_offset(r.block.file, _SURFACE[kind])
                sides.append(self.side(kind, i, where))
            a, b = sides
            if a is None or b is None or not len(b[1]):
                self.notes.append(
                    f"{name} ({where}): its surfaces are missing or not read; what it "
                    "ties is not counted."
                )
                continue
            sst, mst = float(r.get("sst", 0)), float(r.get("mst", 0))
            fixed = 0.6 * abs(sst + mst) if sst < 0 or mst < 0 else None
            count = self.tie(
                a[0],
                self.node_thickness(a[0], sst),
                b[1],
                self.segment_thickness(b[1], b[2], mst),
                fixed,
            )
            if sub.startswith("AUTOMATIC") and len(a[1]):  # both sides are searched
                self.tie(
                    b[0],
                    self.node_thickness(b[0], mst),
                    a[1],
                    self.segment_thickness(a[1], a[2], sst),
                    fixed,
                )
            chosen = int(r.get("sstyp", 0)) in (0, 4) or "SPOTWELD" in sub
            self.ties.append(Tie(name, len(a[0]), count, where, chosen))
        for blk in self.deck.find("CONTACT_*"):
            if blk.spec is None and "TIE" in blk.keyword:
                self.notes.append(
                    f"*{blk.keyword} ({blk.where()}) is not read: it may join parts."
                )

    def face_thickness(self, parts: IntArray, given: float) -> FloatArray:
        if given > 0:
            return np.full(len(parts), given)
        ids, which = np.unique(parts, return_inverse=True)
        t = np.array([self.thickness.get(int(p), 0.0) for p in ids], dtype=float)
        return np.asarray(t[which.ravel()] if len(ids) else np.zeros(0))

    def segment_thickness(
        self, quads: IntArray, parts: IntArray, given: float
    ) -> FloatArray:
        """Thickness of segments: of their part, or for a segment set (part 0)
        of the shells at their nodes."""
        t = self.face_thickness(parts, given)
        own = parts == 0
        if given <= 0 and own.any():
            at = self._row(quads[own].ravel())
            at_node = np.where(at >= 0, self.shell_thickness()[at], 0.0)
            t[own] = at_node.reshape(-1, 4).min(axis=1)
        return t

    def node_thickness(self, rows: IntArray, given: float) -> FloatArray:
        if given > 0:
            return np.full(len(rows), given)
        return np.asarray(self.shell_thickness()[rows])

    def shell_thickness(self) -> FloatArray:
        """Largest shell thickness at every node (0 without shells)."""
        if not hasattr(self, "_t"):
            t = np.zeros(self.g.n)
            e = self.elements.get("shell")
            if e is not None:
                per = self.face_thickness(e.parts, 0.0)
                per = np.where(np.isnan(e.thickness), per, e.thickness)
                for j in range(4):
                    at = self._row(e.nodes[:, j])
                    ok = at >= 0
                    np.maximum.at(t, at[ok], per[ok])
            self._t = t
        return self._t

    # Boundary conditions ------------------------------------------------------

    def supports(self) -> None:
        for pattern, by_set in (
            ("BOUNDARY_SPC_NODE*", False),
            ("BOUNDARY_SPC_SET*", True),
            ("BOUNDARY_PRESCRIBED_MOTION_NODE*", False),
            ("BOUNDARY_PRESCRIBED_MOTION_SET*", True),
        ):
            for r in self.deck.records(pattern):
                if "SPC" in pattern and not any(
                    r.get(d) for d in ("dofx", "dofy", "dofz")
                ):
                    continue
                self.held.append(
                    self.node_set(record_id(r, "id", "set_node"), r.block.where())
                    if by_set
                    else self.g.rows([record_id(r, "id", "node")])
                )
        for r in self.deck.records("BOUNDARY_PRESCRIBED_MOTION_RIGID*"):
            self.held.append(np.array([self.g.body(record_id(r, "id", "part"))]))
        fixed = set()
        for r in self.deck.records("MAT_*"):
            b = r.block
            if b.family != "MAT" or b.subtype != "020":
                continue
            data = [t for _, t in b.data_lines()]
            at = 2 if "TITLE" in b.options else 1
            if len(data) > at:
                f = self.ints(b, data[at], 3)
                if f[0] and f[1]:
                    fixed.add(record_id(r, "mid", "material"))
        for p in self.summary.parts:
            if p.rigid and p.material in fixed:
                self.held.append(np.array([self.g.body(p.id)]))


def _own_nodes(kind: str, ns: IntArray) -> IntArray:
    """The nodes an element holds: the third node of a beam only gives its
    direction."""
    return ns[:, :2] if kind in ("beam", "discrete", "seatbelt") else ns


def loose_parts(deck: Deck) -> LooseParts:
    """The groups of parts that hang together, and so the parts that are
    joined to nothing (see the module notes).

    ``free`` of the result is what to look at. A rigid wall, an impactor or
    a part held by a boundary condition is listed apart, since it is often
    meant to be on its own; a deformable barrier or a dummy that only
    touches the car is a group of its own too. Models of two bodies always
    have two groups.
    """
    m = _Model(deck)
    m.mesh()
    m.rigid()
    m.constraints()
    m.belts()
    m.contacts()
    m.supports()
    labels = m.g.labels()
    for note in deck.notes:
        if "not found" in note or "not followed" in note:
            m.notes.append(f"The model is not complete: {note}")

    # Elements of each (group, part)
    groups: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    totals: dict[int, int] = defaultdict(int)
    rows_of: dict[int, list[IntArray]] = defaultdict(list)
    for kind, e in m.elements.items():
        row = m._row(e.nodes[:, 0])
        known = row >= 0
        group = labels[row[known]]
        pairs, n = np.unique(
            np.stack([group, e.parts[known]], axis=1), axis=0, return_counts=True
        )
        for (g, pid), k in zip(pairs.tolist(), n.tolist()):
            groups[g][pid] += k
            totals[pid] += k
        used = np.unique(m.g.rows(_own_nodes(kind, e.nodes[known]).ravel()))
        by = labels[used]
        order = np.argsort(by, kind="stable")
        cuts = np.flatnonzero(np.diff(by[order])) + 1
        for chunk in np.split(used[order], cuts):
            if len(chunk):
                rows_of[int(labels[chunk[0]])].append(chunk)

    held = {int(x) for h in m.held for x in np.unique(labels[h])}
    welds = {
        p.id
        for p in m.summary.parts
        if p.material_type.startswith(("100", "SPOTWELD"))
        or "SPOTWELD" in p.material_type
    }
    found: list[PartGroup] = []
    weld_groups: list[int] = []
    for g, parts in groups.items():
        if set(parts) <= welds and g not in held:
            weld_groups.append(g)
            continue
        known_parts = [m.parts[p] for p in parts if p in m.parts]
        status = (
            "held"
            if g in held
            else "rigid"
            if known_parts and all(p.rigid for p in known_parts)
            else "free"
        )
        found.append(_group(m, status, parts, totals, rows_of[g]))
    found.sort(key=lambda g: (-len(g.parts), -g.elements))
    if found:
        main = found[0]
        found[0] = PartGroup(
            "main",
            main.parts,
            main.elements,
            main.mass,
            main.centre,
            main.size,
            main.node,
        )
    if weld_groups:
        together: dict[int, int] = defaultdict(int)
        rows: list[IntArray] = []
        for g in weld_groups:
            rows += rows_of[g]
            for pid, k in groups[g].items():
                together[pid] += k
        found.insert(
            1, _group(m, "weld", together, totals, rows, pieces=len(weld_groups))
        )
    order_of = {"main": 0, "free": 1, "weld": 2, "rigid": 3, "held": 4}
    found.sort(key=lambda g: order_of[g.status])
    return LooseParts(
        deck.main.name,
        tuple(found),
        tuple(m.ties),
        m.summary.unit_system,
        tuple(dict.fromkeys(m.notes)),
    )


def _group(
    m: _Model,
    status: str,
    parts: dict[int, int],
    totals: dict[int, int],
    rows: list[IntArray],
    pieces: int = 1,
) -> PartGroup:
    at = np.unique(np.concatenate(rows)) if rows else np.zeros(0, dtype=np.int64)
    xyz = m.xyz[at]
    lo = xyz.min(axis=0) if len(at) else np.zeros(3)
    hi = xyz.max(axis=0) if len(at) else np.zeros(3)
    infos = []
    mass = 0.0
    for pid, n in sorted(parts.items(), key=lambda x: (-x[1], x[0])):
        p = m.parts.get(pid)
        infos.append(PartPiece(pid, p.title if p else "", n, totals[pid]))
        if p is not None and np.isfinite(p.mass):
            mass += p.mass * n / totals[pid]
    c, s = (lo + hi) / 2, hi - lo
    return PartGroup(
        status,
        tuple(infos),
        sum(parts.values()),
        mass,
        (float(c[0]), float(c[1]), float(c[2])),
        (float(s[0]), float(s[1]), float(s[2])),
        int(m.g.ids[at[0]]) if len(at) else 0,
        pieces,
    )
