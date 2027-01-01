"""Registry of picture nodes. A node turns clip data into RGBA pixels.

Built-in kinds register here. Trusted third-party modules can be named in the
HC_PLUGINS environment variable. A project file can reference a node kind but
can never cause code to be imported.
"""

from dataclasses import dataclass, field
from typing import Any, Callable
import importlib
import os


@dataclass
class Context:
    """Everything a node may read. Treat every field as immutable."""

    root: Any
    project: dict
    clip: dict
    t: float  # local clip seconds
    time: float  # sequence seconds
    w: int
    h: int
    shared: dict = field(default_factory=dict)  # per-renderer scratch storage


@dataclass
class Node:
    kind: str
    render: Callable  # (Context) -> uint8 RGBA array of shape (h, w, 4)
    key: Callable | None = None  # hashable picture identity, enables frame reuse
    merged: bool = False  # one call paints every simultaneous clip of this kind
    summary: str = ""
    params: dict = field(default_factory=dict)


NODES: dict[str, Node] = {}
RESERVED = {"clip", "text", "shape", "adjust", "compound", "waveform", "lottie"}
_loaded = False


def register(kind, render, **options):
    if kind in RESERVED or not kind.isidentifier():
        raise ValueError("Choose an unreserved identifier for the node kind")
    if kind in NODES:
        raise ValueError("Node kind already registered: " + kind)
    NODES[kind] = Node(kind, render, **options)
    return NODES[kind]


def _builtin():
    def duel(ctx):
        from .duel import render_action

        return render_action(ctx.root, ctx.clip["score"], ctx.t, ctx.w, ctx.h)

    def gauge(ctx):
        from .lesson import draw

        return draw(ctx.root, ctx.project, ctx.time, ctx.w, ctx.h)

    def gauge_key(ctx):
        from .lesson import identity

        return identity(ctx.root, ctx.project, ctx.time)

    def scene(ctx):
        from .scene import render

        return render(ctx)

    def scene_key(ctx):
        from .scene import identity

        return identity(ctx)

    register("duel", duel, summary="Choreographed two-fighter film from a score JSON")
    register(
        "gauge",
        gauge,
        key=gauge_key,
        merged=True,
        summary="Gauge Blocks lesson renderer (1920x1080 design space)",
    )
    def neon(ctx):
        from .neon import render

        return render(ctx)

    register(
        "neon",
        neon,
        summary="Glowing words with flowing light that bend, zoom and slide",
        params=dict(text="Words", enter="zoom, fade, left, right, up or down"),
    )
    register(
        "scene",
        scene,
        key=scene_key,
        summary="Structured motion-graphics scene stored in the project",
    )


def nodes():
    """Return all kinds, importing operator-selected plugins once."""
    global _loaded
    if not _loaded:
        _loaded = True
        _builtin()
        for name in filter(None, os.getenv("HC_PLUGINS", "").split(",")):
            importlib.import_module(name.strip())
    return NODES


def get(kind):
    return nodes().get(kind)
