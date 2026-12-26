"""Native MLX Gemma4-Neo Text Model (g4qat v3.0).

Completely decoupled from `mlx_lm.models.gemma4_text`.
Supports:
  - Arbitrary `ple_dim` (256 for E2B, 192 for Gemma4-Neo)
  - Per-layer `layer_ff_dims` (e.g., 6144 x 15 + 9216 x 15 + 12288 x 5 for Neo-2.16G)
  - KV Cache sharing (L15..34 reuse L13 sliding / L14 full)
  - Local sliding window (512) & Global proportional RoPE (theta=1e6, 25% dims)
  - Final logit softcapping (30.0)
  - Optional `W4A8` INT8 per-KC(6144) dynamic activation STE matching `gemma.cpp` M<=4 kernel
  - Direct loading from Q4_0 g32 exact-grid MLX pack (`model.safetensors`)
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from g4qat.config.model_spec import NeoModelSpec


def rms_norm(x: mx.array, weight: Optional[mx.array] = None, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    y = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    if weight is not None:
        y = y * weight.astype(mx.float32)
    return y.astype(x.dtype)


def simulate_a8_kc(x: mx.array, kc: int = 6144) -> mx.array:
    """STE simulation of gemma.cpp's M<=4 INT8 dynamic activation quantization per KC segment."""
    xf = x.astype(mx.float32)
    in_dim = xf.shape[-1]
    if in_dim <= kc:
        amax = mx.maximum(mx.max(mx.abs(xf), axis=-1, keepdims=True), 1e-12)
        s = amax / 127.0
        q = mx.clip(mx.round(xf / s), -127.0, 127.0) * s
    else:
        chunks = []
        for c0 in range(0, in_dim, kc):
            seg = xf[..., c0 : c0 + kc]
            amax = mx.maximum(mx.max(mx.abs(seg), axis=-1, keepdims=True), 1e-12)
            s = amax / 127.0
            chunks.append(mx.clip(mx.round(seg / s), -127.0, 127.0) * s)
        q = mx.concatenate(chunks, axis=-1)
    return (xf + mx.stop_gradient(q - xf)).astype(x.dtype)


class Q4Linear(nn.Module):
    """Stores MLX affine Q4_0 g32 packed weights (weight, scales, biases) and runs quantized_matmul."""

    def __init__(self, weight: mx.array, scales: mx.array, biases: mx.array, a8_ste: bool = False):
        super().__init__()
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.a8_ste = a8_ste

    def __call__(self, x: mx.array) -> mx.array:
        if self.a8_ste:
            x = simulate_a8_kc(x)
        return mx.quantized_matmul(x, self.weight, self.scales, self.biases, transpose=True, group_size=32, bits=4)


class Q4Embedding(nn.Module):
    """Row-gather dequantization on Q4_0 g32 packed embedding table (zero full-table dequant!)."""

    def __init__(self, weight: mx.array, scales: mx.array, biases: mx.array):
        super().__init__()
        self.weight = weight
        self.scales = scales
        self.biases = biases

    def __call__(self, ids: mx.array) -> mx.array:
        w = self.weight[ids]
        s = self.scales[ids]
        b = self.biases[ids]
        return mx.dequantize(w, s, b, group_size=32, bits=4)

    def as_linear(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(x, self.weight, self.scales, self.biases, transpose=True, group_size=32, bits=4)


class NeoAttention(nn.Module):
    def __init__(self, spec: NeoModelSpec, layer_idx: int, weights: Dict[str, mx.array], pfx: str, a8_ste: bool = False):
        super().__init__()
        self.spec = spec
        self.layer_idx = layer_idx
        self.is_global = (layer_idx % 5 == 4)
        self.head_dim = spec.global_head_dim if self.is_global else spec.head_dim
        self.num_heads = spec.num_attention_heads
        self.num_kv_heads = spec.num_key_value_heads
        self.is_shared = layer_idx >= spec.first_shared_layer

        def ql(name: str) -> Q4Linear:
            k = f"{pfx}self_attn.{name}"
            return Q4Linear(weights[k + ".weight"], weights[k + ".scales"], weights[k + ".biases"], a8_ste=a8_ste)

        self.q_proj = ql("q_proj")
        self.o_proj = ql("o_proj")
        self.q_norm = weights[f"{pfx}self_attn.q_norm.weight"]
        if not self.is_shared:
            self.k_proj = ql("k_proj")
            self.v_proj = ql("v_proj")
            self.k_norm = weights[f"{pfx}self_attn.k_norm.weight"]

        if self.is_global:
            rot = int(self.head_dim * spec.global_rope_proportion)  # 128
            inv = mx.zeros((self.head_dim // 2,), dtype=mx.float32)
            freqs = 1.0 / (spec.global_rope_theta ** (mx.arange(0, rot, 2, dtype=mx.float32) / self.head_dim))
            inv = mx.concatenate([freqs, mx.zeros((self.head_dim // 2 - rot // 2,), dtype=mx.float32)])
            self._inv_freq = inv
        else:
            self._inv_freq = 1.0 / (
                spec.local_rope_theta ** (mx.arange(0, self.head_dim, 2, dtype=mx.float32) / self.head_dim)
            )

    def _apply_rope(self, x: mx.array, offset: int) -> mx.array:
        # x: [B, H, L, D]
        L = x.shape[2]
        pos = mx.arange(offset, offset + L, dtype=mx.float32)[:, None]
        ang = pos * self._inv_freq[None, :]
        c = mx.cos(ang)[None, None, :, :]
        s = mx.sin(ang)[None, None, :, :]
        half = self.head_dim // 2
        xf = x.astype(mx.float32)
        x1, x2 = xf[..., :half], xf[..., half:]
        return mx.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1).astype(x.dtype)

    def __call__(
        self,
        x: mx.array,
        offset: int,
        cache: Optional[Tuple[mx.array, mx.array]],
        shared_kv: Optional[Tuple[mx.array, mx.array]],
    ) -> Tuple[mx.array, Optional[Tuple[mx.array, mx.array]]]:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.num_heads, self.head_dim)
        q = rms_norm(q, self.q_norm, self.spec.rms_norm_eps).transpose(0, 2, 1, 3)
        q = self._apply_rope(q, offset)

        if self.is_shared:
            assert shared_kv is not None
            k, v = shared_kv
            new_cache = None
        else:
            k = self.k_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim)
            k = rms_norm(k, self.k_norm, self.spec.rms_norm_eps).transpose(0, 2, 1, 3)
            k = self._apply_rope(k, offset)
            v = self.v_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim)
            v = rms_norm(v, None, self.spec.rms_norm_eps).transpose(0, 2, 1, 3)
            if cache is not None:
                k = mx.concatenate([cache[0], k], axis=2)
                v = mx.concatenate([cache[1], v], axis=2)
            new_cache = (k, v)

        S = k.shape[2]
        # Build attention mask
        if L == 1 and (self.is_global or S <= self.spec.sliding_window):
            mask = None
        else:
            q_pos = mx.arange(offset, offset + L)[:, None]
            k_pos = mx.arange(S)[None, :]
            diff = q_pos - k_pos
            if self.is_global:
                allowed = diff >= 0
            else:
                allowed = (diff >= 0) & (diff < self.spec.sliding_window)
            mask = mx.where(allowed, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))

        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=mask)
        o = o.transpose(0, 2, 1, 3).reshape(B, L, self.num_heads * self.head_dim)
        return self.o_proj(o), new_cache


class NeoBlock(nn.Module):
    def __init__(self, spec: NeoModelSpec, layer_idx: int, weights: Dict[str, mx.array], a8_ste: bool = False):
        super().__init__()
        self.spec = spec
        self.layer_idx = layer_idx
        pfx = f"language_model.model.layers.{layer_idx}."
        self.input_layernorm = weights[pfx + "input_layernorm.weight"]
        self.post_attention_layernorm = weights[pfx + "post_attention_layernorm.weight"]
        self.pre_feedforward_layernorm = weights[pfx + "pre_feedforward_layernorm.weight"]
        self.post_feedforward_layernorm = weights[pfx + "post_feedforward_layernorm.weight"]
        self.post_per_layer_input_norm = weights[pfx + "post_per_layer_input_norm.weight"]
        self.layer_scalar = weights[pfx + "layer_scalar"]

        self.self_attn = NeoAttention(spec, layer_idx, weights, pfx, a8_ste=a8_ste)

        def ql(name: str) -> Q4Linear:
            k = pfx + name
            return Q4Linear(weights[k + ".weight"], weights[k + ".scales"], weights[k + ".biases"], a8_ste=a8_ste)

        self.gate_proj = ql("mlp.gate_proj")
        self.up_proj = ql("mlp.up_proj")
        self.down_proj = ql("mlp.down_proj")
        self.per_layer_input_gate = ql("per_layer_input_gate")
        self.per_layer_projection = ql("per_layer_projection")

    def __call__(
        self,
        x: mx.array,
        pli_i: mx.array,
        offset: int,
        cache: Optional[Tuple[mx.array, mx.array]],
        shared_kv: Optional[Tuple[mx.array, mx.array]],
    ) -> Tuple[mx.array, Optional[Tuple[mx.array, mx.array]]]:
        eps = self.spec.rms_norm_eps
        h = rms_norm(x, self.input_layernorm, eps)
        a, new_cache = self.self_attn(h, offset, cache, shared_kv)
        x = x + rms_norm(a, self.post_attention_layernorm, eps)

        h = rms_norm(x, self.pre_feedforward_layernorm, eps)
        f = self.down_proj(nn.gelu_approx(self.gate_proj(h)) * self.up_proj(h))
        x = x + rms_norm(f, self.post_feedforward_layernorm, eps)

        g = nn.gelu_approx(self.per_layer_input_gate(x)) * pli_i
        x = x + rms_norm(self.per_layer_projection(g), self.post_per_layer_input_norm, eps)
        return x * self.layer_scalar, new_cache


class Gemma4NeoModel(nn.Module):
    """Standalone Native MLX Gemma4-Neo model."""

    def __init__(self, spec: NeoModelSpec, weights: Dict[str, mx.array], a8_ste: bool = False):
        super().__init__()
        self.spec = spec
        pfx = "language_model.model."
        self.embed_tokens = Q4Embedding(
            weights[pfx + "embed_tokens.weight"],
            weights[pfx + "embed_tokens.scales"],
            weights[pfx + "embed_tokens.biases"],
        )
        self.embed_tokens_per_layer = Q4Embedding(
            weights[pfx + "embed_tokens_per_layer.weight"],
            weights[pfx + "embed_tokens_per_layer.scales"],
            weights[pfx + "embed_tokens_per_layer.biases"],
        )
        self.per_layer_model_projection = Q4Linear(
            weights[pfx + "per_layer_model_projection.weight"],
            weights[pfx + "per_layer_model_projection.scales"],
            weights[pfx + "per_layer_model_projection.biases"],
            a8_ste=a8_ste,
        )
        self.per_layer_projection_norm = weights[pfx + "per_layer_projection_norm.weight"]
        self.norm = weights[pfx + "norm.weight"]
        self.layers = [NeoBlock(spec, i, weights, a8_ste=a8_ste) for i in range(spec.num_hidden_layers)]

    @classmethod
    def from_pack(cls, pack_dir: str, a8_ste: bool = False) -> "Gemma4NeoModel":
        cfg = json.load(open(os.path.join(pack_dir, "config.json"), "r", encoding="utf-8"))
        tc = cfg.get("text_config", cfg)
        ple_dim = int(tc.get("hidden_size_per_layer_input", 256))
        if "layer_intermediate_sizes" in tc:
            ff_dims = tuple(int(x) for x in tc["layer_intermediate_sizes"])
        else:
            inter = int(tc.get("intermediate_size", 6144))
            dbl = bool(tc.get("use_double_wide_mlp", True))
            n_sh = int(tc.get("num_kv_shared_layers", 20))
            n_l = int(tc.get("num_hidden_layers", 35))
            ff_dims = (inter,) * (n_l - n_sh) + ((inter * 2 if dbl else inter),) * n_sh
        spec = NeoModelSpec(
            name=tc.get("neo_arch", {}).get("name", "gemma4-neo"),
            vocab_size=int(tc.get("vocab_size", 262144)),
            hidden_size=int(tc.get("hidden_size", 1536)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 35)),
            ple_dim=ple_dim,
            layer_ff_dims=ff_dims,
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 30.0)),
        )
        weights = mx.load(os.path.join(pack_dir, "model.safetensors"))
        return cls(spec, weights, a8_ste=a8_ste)

    def forward_hidden(
        self,
        ids: mx.array,
        caches: Optional[List[Optional[Tuple[mx.array, mx.array]]]] = None,
    ) -> Tuple[mx.array, List[Optional[Tuple[mx.array, mx.array]]]]:
        B, L = ids.shape
        offset = 0 if (caches is None or caches[0] is None) else int(caches[0][0].shape[2])
        x = self.embed_tokens(ids) * math.sqrt(self.spec.hidden_size)
        ple = self.embed_tokens_per_layer(ids) * math.sqrt(self.spec.ple_dim)
        ple = ple.reshape(B, L, self.spec.num_hidden_layers, self.spec.ple_dim)
        pr = self.per_layer_model_projection(x) * (self.spec.hidden_size ** -0.5)
        pr = rms_norm(
            pr.reshape(B, L, self.spec.num_hidden_layers, self.spec.ple_dim),
            self.per_layer_projection_norm,
            self.spec.rms_norm_eps,
        )
        pli = (pr + ple) * (2.0 ** -0.5)

        if caches is None:
            caches = [None] * self.spec.first_shared_layer
        new_caches: List[Optional[Tuple[mx.array, mx.array]]] = list(caches)
        for i, layer in enumerate(self.layers):
            if i < self.spec.first_shared_layer:
                x, nc = layer(x, pli[:, :, i, :], offset, caches[i], None)
                new_caches[i] = nc
            else:
                src = self.spec.kv_source_layer(i)
                x, _ = layer(x, pli[:, :, i, :], offset, None, new_caches[src])

        x = rms_norm(x, self.norm, self.spec.rms_norm_eps)
        return x, new_caches

    def head_logits(self, h: mx.array) -> mx.array:
        logits = self.embed_tokens.as_linear(h)
        cap = self.spec.final_logit_softcapping
        if cap and cap > 0:
            logits = mx.tanh(logits / cap) * cap
        return logits.astype(mx.float32)

    def __call__(
        self,
        ids: mx.array,
        caches: Optional[List[Optional[Tuple[mx.array, mx.array]]]] = None,
    ) -> Tuple[mx.array, List[Optional[Tuple[mx.array, mx.array]]]]:
        h, new_caches = self.forward_hidden(ids, caches)
        return self.head_logits(h), new_caches

    def generate_greedy(self, prompt_ids: List[int], max_new_tokens: int = 64, eos_ids: Tuple[int, ...] = (1, 106)) -> List[int]:
        ids = mx.array([prompt_ids], dtype=mx.int32)
        logits, caches = self(ids, None)
        nxt = int(mx.argmax(logits[0, -1]).item())
        out: List[int] = []
        for _ in range(max_new_tokens):
            if nxt in eos_ids:
                break
            out.append(nxt)
            logits, caches = self(mx.array([[nxt]], dtype=mx.int32), caches)
            nxt = int(mx.argmax(logits[0, -1]).item())
        return out
