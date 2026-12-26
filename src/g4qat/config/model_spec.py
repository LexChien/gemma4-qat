"""Canonical architecture, quantization, and training specifications for Gemma4-Neo (g4qat v3.0)."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple

DEFAULT_CLEAN_MASTER = "out/canonical/clean-qat-g32exact"

LORA_TARGETS: Tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

PLE_TARGETS: Tuple[str, ...] = (
    "per_layer_input_gate",
    "per_layer_projection",
)


@dataclass(frozen=True)
class NeoModelSpec:
    name: str
    vocab_size: int = 262144
    hidden_size: int = 1536
    num_hidden_layers: int = 35
    num_attention_heads: int = 8
    num_key_value_heads: int = 1
    head_dim: int = 256
    global_head_dim: int = 512
    sliding_window: int = 512
    num_kv_shared_layers: int = 20
    ple_dim: int = 192
    # Per-layer MLP intermediate sizes (length == num_hidden_layers)
    layer_ff_dims: Tuple[int, ...] = field(
        default_factory=lambda: (6144,) * 15 + (9216,) * 15 + (12288,) * 5
    )
    final_logit_softcapping: float = 30.0
    rms_norm_eps: float = 1e-6
    local_rope_theta: float = 10000.0
    global_rope_theta: float = 1000000.0
    global_rope_proportion: float = 0.25
    drop_shared_kv_zeros: bool = True

    @property
    def first_shared_layer(self) -> int:
        return self.num_hidden_layers - self.num_kv_shared_layers

    @property
    def layer_types(self) -> Tuple[str, ...]:
        return tuple(
            "full_attention" if (i % 5 == 4) else "sliding_attention"
            for i in range(self.num_hidden_layers)
        )

    def kv_source_layer(self, layer_idx: int) -> int:
        if layer_idx < self.first_shared_layer:
            return layer_idx
        return (self.first_shared_layer - 1) if (layer_idx % 5 == 4) else (self.first_shared_layer - 2)

    def layer_head_dim(self, layer_idx: int) -> int:
        return self.global_head_dim if (layer_idx % 5 == 4) else self.head_dim

    def validate(self) -> None:
        assert len(self.layer_ff_dims) == self.num_hidden_layers
        assert self.ple_dim % 32 == 0 and self.ple_dim > 0
        assert self.hidden_size % 32 == 0
        for i, d in enumerate(self.layer_ff_dims):
            assert d % 32 == 0, f"layer {i} ff_dim {d} must be divisible by 32"

    def to_hf_config(self, base_cfg: dict) -> dict:
        cfg = dict(base_cfg)
        tc = dict(cfg.get("text_config", cfg))
        tc["vocab_size"] = self.vocab_size
        tc["vocab_size_per_layer_input"] = self.vocab_size
        tc["hidden_size"] = self.hidden_size
        tc["num_hidden_layers"] = self.num_hidden_layers
        tc["hidden_size_per_layer_input"] = self.ple_dim
        tc["intermediate_size"] = self.layer_ff_dims[0]
        tc["layer_intermediate_sizes"] = list(self.layer_ff_dims)
        tc["final_logit_softcapping"] = self.final_logit_softcapping
        tc["neo_arch"] = {
            "name": self.name,
            "ple_dim": self.ple_dim,
            "layer_ff_dims": list(self.layer_ff_dims),
            "drop_shared_kv_zeros": self.drop_shared_kv_zeros,
        }
        if "text_config" in cfg:
            cfg["text_config"] = tc
        else:
            cfg = tc
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class QuantSpec:
    bits: int = 4
    group_size: int = 32
    symmetric_bias_minus_8d: bool = True
    learnable_scale_on_surgery_layers: bool = True
    simulate_int8_activation: bool = True
    a8_kc_block: int = 6144


@dataclass(frozen=True)
class TrainSpec:
    base_pack: str = DEFAULT_CLEAN_MASTER
    lora_rank: int = 8
    lora_scale: float = 2.0
    train_ple_projections: bool = True
    lr: float = 4e-5
    warmup_steps: int = 15
    total_steps: int = 185
    sft_batch: int = 4
    micro_batch: int = 1
    kl_beta: float = 1.0
    gen_len: int = 384
    head_chunk_tokens: int = 128
    head_chunk_vocab: int = 16384
    mem_guard_mb: int = 1000
    seed: int = 0


PRESETS: Dict[str, NeoModelSpec] = {
    "e2b": NeoModelSpec(
        name="gemma4-e2b-orig",
        ple_dim=256,
        layer_ff_dims=(6144,) * 15 + (12288,) * 20,
        drop_shared_kv_zeros=False,
    ),
    "neo_a": NeoModelSpec(
        name="gemma4-neo-2.28g",
        ple_dim=192,
        layer_ff_dims=(6144,) * 15 + (12288,) * 20,
        drop_shared_kv_zeros=True,
    ),
    "neo_b": NeoModelSpec(
        name="gemma4-neo-2.16g",
        ple_dim=192,
        layer_ff_dims=(6144,) * 15 + (9216,) * 15 + (12288,) * 5,
        drop_shared_kv_zeros=True,
    ),
}


def get_preset(name: str) -> NeoModelSpec:
    if name not in PRESETS:
        raise KeyError(f"Unknown preset {name!r}. Valid: {sorted(PRESETS)}")
    spec = PRESETS[name]
    spec.validate()
    return spec
