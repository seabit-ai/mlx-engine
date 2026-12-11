import struct

import mlx.core as mx
import numpy as np
import pytest

from mlx_engine.model_kit.batched_vision import control_vector as cv


def _gguf(path, tensors, *, magic=b"GGUF", version=3, dtype=0):
    """A minimal GGUF v3 file: one string key, the given name -> float32 vector tensors."""

    def s(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    head = magic + struct.pack("<IQQ", version, len(tensors), 1)
    head += s("general.architecture") + struct.pack("<I", 8) + s("controlvector")
    data, offset = b"", 0
    for name, values in tensors.items():
        head += s(name) + struct.pack("<IQIQ", 1, len(values), dtype, offset)
        raw = np.asarray(values, dtype="<f4").tobytes()
        raw += b"\0" * (-len(raw) % 32)
        data += raw
        offset += len(raw)
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head + data)
    return path


def test_reads_directions_by_number_and_normalizes_them(tmp_path):
    vector = cv.read_control_vector(
        _gguf(tmp_path / "v.gguf", {"direction.1": [3.0, 4.0, 0.0], "direction.7": [0.0, 0.0, 2.0]})
    )
    assert vector.count == 2 and vector.width == 3
    assert np.allclose(vector.directions[1], [0.6, 0.8, 0.0])
    assert np.allclose(vector.directions[7], [0.0, 0.0, 1.0])


@pytest.mark.parametrize(
    "kwargs, tensors",
    [
        ({"magic": b"NOPE"}, {"direction.1": [1.0]}),
        ({"version": 2}, {"direction.1": [1.0]}),
        ({"dtype": 1}, {"direction.1": [1.0]}),
        ({}, {"something.else": [1.0]}),
        ({}, {"direction.1": [0.0, 0.0]}),
        ({}, {"direction.1": [1.0], "direction.2": [1.0, 0.0]}),
    ],
)
def test_a_file_that_is_not_a_control_vector_is_refused(tmp_path, kwargs, tensors):
    with pytest.raises(cv.ControlVectorError):
        cv.read_control_vector(_gguf(tmp_path / "v.gguf", tensors, **kwargs))


def test_a_truncated_file_is_refused(tmp_path):
    path = _gguf(tmp_path / "v.gguf", {"direction.1": [1.0, 2.0, 3.0]})
    path.write_bytes(path.read_bytes()[:-30])
    with pytest.raises(cv.ControlVectorError):
        cv.read_control_vector(path)


def test_projection_removes_the_direction_from_every_stream_and_keeps_shape_and_dtype():
    v = np.array([0.6, 0.8, 0.0], dtype=np.float32)
    out = mx.array(np.arange(2 * 5 * 12, dtype=np.float32).reshape(2, 5, 12)).astype(mx.bfloat16)  # 4 streams of 3
    projected = cv._project(out, cv._Direction(mx.array(v)), 1.0)
    assert projected.shape == out.shape and projected.dtype == out.dtype
    streams = np.array(projected.astype(mx.float32)).reshape(2, 5, 4, 3)
    assert np.abs(streams @ v).max() < 0.5  # bfloat16 rounding of values up to ~120
    before = np.array(out.astype(mx.float32)).reshape(2, 5, 4, 3)
    assert np.allclose(streams[..., 2], before[..., 2])  # the component orthogonal to v is untouched


def test_scale_two_mirrors_the_component():
    v = np.array([1.0, 0.0], dtype=np.float32)
    out = mx.array([[[2.0, 5.0, -3.0, 1.0]]])
    assert np.allclose(np.array(cv._project(out, cv._Direction(mx.array(v)), 2.0)), [[[-2.0, 5.0, 3.0, 1.0]]])


def test_a_model_of_another_architecture_is_refused():
    class Other:
        language_model = None

    vector = cv.ControlVector(directions={1: np.ones(4, dtype=np.float32) / 2}, width=4)
    with pytest.raises(cv.ControlVectorMismatch) as e:
        cv.install(Other(), vector, scale=1.0, first_layer=1, last_layer=1)
    assert e.value.reason == "architecture"
