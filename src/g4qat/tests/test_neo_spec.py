"""Unit tests for Gemma4-Neo specs and streaming pack I/O."""
import os
import tempfile
import numpy as np

from g4qat.config import get_preset, PRESETS
from g4qat.io.pack_stream import PackReader, StreamingSafetensorsWriter, bf16_bits_to_f32, f32_to_bf16_bits


def test_neo_presets():
    for name in ("e2b", "neo_a", "neo_b"):
        s = get_preset(name)
        s.validate()
        assert len(s.layer_ff_dims) == 35
    b = PRESETS["neo_b"]
    assert b.ple_dim == 192
    assert b.layer_ff_dims[0] == 6144
    assert b.layer_ff_dims[15] == 9216
    assert b.layer_ff_dims[34] == 12288
    assert b.drop_shared_kv_zeros is True


def test_streaming_safetensors_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "test.safetensors")
        a = np.arange(64, dtype=np.uint32).reshape(8, 8)
        b_f32 = np.linspace(-2.0, 2.0, 32, dtype=np.float32)
        b_u16 = f32_to_bf16_bits(b_f32)
        w = StreamingSafetensorsWriter(p, [("a", "U32", (8, 8)), ("b", "BF16", (32,))], metadata={"format": "mlx"})
        w.write_chunk("a", a[:4].tobytes())
        w.write_chunk("a", a[4:].tobytes())
        w.write_tensor("b", b_u16)
        w.finalize()
        with PackReader(p) as r:
            assert np.array_equal(r.get("a"), a)
            assert np.array_equal(r.get_row_slice("a", 2, 5), a[2:5])
            assert np.allclose(bf16_bits_to_f32(r.get("b")), b_f32, atol=2e-2)
