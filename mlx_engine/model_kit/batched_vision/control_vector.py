"""A control vector projected out of the model's streams after chosen layers (lmk design
2026-12-10-experimental-speed-projection): `h -= scale * (h . v) v` on each hyper-connection stream, `v` the
layer's unit direction — llama.cpp's `--cvec-mode project --cvec-dir per-layer`, with its numbering:
`direction.N` goes after layer N counted from 0.

mlx-vlm runs a Qwen4 layer in two places and both are wrapped: the layer's own call (reading a prompt) and
`Qwen4ExpBatchInvariantForward._layer` (one-token decoding and the speculative verifier), which runs the
layer's parts without calling it. Wrapping only the first projects the prompt read and no generated token
(lmk research 2026-12-10-refusal-direction, RDP-008). `counts` exists so a test can hold the two against the
number of times a layer actually ran."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np


class ControlVectorError(ValueError):
    """The file cannot be read as a control vector."""


class ControlVectorMismatch(ValueError):
    """The vector is readable and this model cannot take it. `reason`: architecture / shape."""

    def __init__(self, message: str, reason: str):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class ControlVector:
    directions: dict  # N of direction.N -> unit float32 vector
    width: int

    @property
    def count(self) -> int:
        return len(self.directions)


@dataclass
class Projection:
    """What `install` did, and how often each path has applied it since."""

    layers: tuple  # 0-based layer indexes that are projected
    scale: float
    counts: dict = field(default_factory=lambda: {"layer_call": 0, "decode_path": 0})


_GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_GGUF_STRING, _GGUF_ARRAY, _GGUF_F32 = 8, 9, 0


def read_control_vector(path: str | Path) -> ControlVector:
    """A GGUF v3 file of F32 tensors named `direction.N` (llama.cpp's controlvector layout), each normalized
    to unit length here. Standard library and numpy only."""
    try:
        with open(path, "rb") as f:

            def rd(fmt):
                raw = f.read(struct.calcsize("<" + fmt))
                return struct.unpack("<" + fmt, raw)[0]

            def string():
                return f.read(rd("Q")).decode()

            def value(kind):
                if kind == _GGUF_STRING:
                    return string()
                if kind == _GGUF_ARRAY:
                    element, n = rd("I"), rd("Q")
                    return [value(element) for _ in range(n)]
                return rd(_GGUF_SCALARS[kind])

            if f.read(4) != b"GGUF":
                raise ControlVectorError("not a GGUF file")
            version = rd("I")
            if version != 3:
                raise ControlVectorError(f"GGUF version {version}, expected 3")
            n_tensors, n_kv = rd("Q"), rd("Q")
            meta = {}
            for _ in range(n_kv):
                key = string()
                meta[key] = value(rd("I"))
            infos = []
            for _ in range(n_tensors):
                name = string()
                dims = [rd("Q") for _ in range(rd("I"))]
                dtype, offset = rd("I"), rd("Q")
                infos.append((name, dims, dtype, offset))
            align = meta.get("general.alignment", 32)
            base = (f.tell() + align - 1) // align * align
            directions = {}
            for name, dims, dtype, offset in infos:
                prefix, _, number = name.rpartition(".")
                if prefix != "direction" or not number.isdigit():
                    continue
                if dtype != _GGUF_F32 or len(dims) != 1:
                    raise ControlVectorError(f"{name}: expected one row of 32-bit floats")
                f.seek(base + offset)
                raw = f.read(4 * dims[0])
                if len(raw) != 4 * dims[0]:
                    raise ControlVectorError(f"{name}: the file ends before its data")
                v = np.frombuffer(raw, dtype="<f4").astype(np.float32)
                norm = float(np.linalg.norm(v))
                if not np.isfinite(norm) or norm == 0.0:
                    raise ControlVectorError(f"{name}: no direction (zero or non-finite)")
                directions[int(number)] = v / norm
    except (struct.error, KeyError, UnicodeDecodeError) as e:
        raise ControlVectorError(f"not a readable GGUF file ({e!r})") from e
    if not directions:
        raise ControlVectorError("no direction.N tensors in the file")
    widths = {len(v) for v in directions.values()}
    if len(widths) != 1:
        raise ControlVectorError("directions of different widths")
    return ControlVector(directions=directions, width=widths.pop())


class _Direction:
    """Held as a plain attribute of the layer: an mx.array set on an nn.Module would become a parameter."""

    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v


_ATTR = "_control_vector_direction"
_state: dict = {"projection": None, "patched": False}


def _project(out, direction: _Direction, scale: float):
    v = direction.v
    streams = out.reshape(*out.shape[:-1], -1, v.shape[0]).astype(mx.float32)
    streams = streams - scale * (streams @ v)[..., None] * v
    return streams.reshape(out.shape).astype(out.dtype)


def _patch_once() -> None:
    if _state["patched"]:
        return
    from mlx_vlm.models.qwen4_exp import language

    layer_call = language.Qwen4ExpDecoderLayer.__call__
    decode_layer = language.Qwen4ExpBatchInvariantForward._layer

    def projected_call(self, *args, **kwargs):
        out = layer_call(self, *args, **kwargs)
        direction = getattr(self, _ATTR, None)
        projection = _state["projection"]
        if direction is None or projection is None:
            return out
        projection.counts["layer_call"] += 1
        return _project(out, direction, projection.scale)

    def projected_decode_layer(self, layer, *args, **kwargs):
        out = decode_layer(self, layer, *args, **kwargs)
        direction = getattr(layer, _ATTR, None)
        projection = _state["projection"]
        if direction is None or projection is None:
            return out
        projection.counts["decode_path"] += 1
        return _project(out, direction, projection.scale)

    language.Qwen4ExpDecoderLayer.__call__ = projected_call
    language.Qwen4ExpBatchInvariantForward._layer = projected_decode_layer
    _state["patched"] = True


def install(model, vector: ControlVector, *, scale: float, first_layer: int, last_layer: int) -> Projection:
    """Project `vector` out after layers first_layer..last_layer (0-based, inclusive) of `model` for every
    later forward. One model per process: a second call replaces the first."""
    from mlx_vlm.models.qwen4_exp import language

    language_model = getattr(model, "language_model", model)
    layers = getattr(getattr(language_model, "model", None), "layers", None)
    if not layers or not all(isinstance(layer, language.Qwen4ExpDecoderLayer) for layer in layers):
        raise ControlVectorMismatch("control vectors are applied to the Qwen4 architecture only", "architecture")
    args = language_model.args
    wanted = range(first_layer, last_layer + 1)
    if (vector.width != args.hidden_size or last_layer >= len(layers)
            or any(n not in vector.directions for n in wanted)):
        raise ControlVectorMismatch(
            f"vector of {vector.count} directions x {vector.width}; model of {len(layers)} layers x "
            f"{args.hidden_size}; layers {first_layer}..{last_layer} asked for", "shape")
    _patch_once()
    for index, layer in enumerate(layers):
        if index in wanted:
            setattr(layer, _ATTR, _Direction(mx.array(vector.directions[index])))
        elif hasattr(layer, _ATTR):
            delattr(layer, _ATTR)
    projection = Projection(layers=tuple(wanted), scale=float(scale))
    _state["projection"] = projection
    return projection
