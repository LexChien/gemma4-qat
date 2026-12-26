"""Native MLX QAT-v2 Teacher-Student Distillation Trainer for Gemma4-Neo (g4qat v0.3.0).

Zero dependency on `mlx_lm`.
Features:
  - Precomputes Clean Official QAT Teacher (`out/canonical/clean-qat-g32exact`) final hidden states `ht`
    on `general.jsonl` so Teacher memory is completely freed before Student training.
  - Wraps all 276 Q4Linear modules in Student (205 Decoder + 71 PLE gate/proj/model_proj) with
    on-grid QATLoRALinear (fixed official Q4_0 group scale `d`, STE, optional W4A8 INT8-Activation STE).
  - Unfreezes `per_layer_projection_norm` and per-layer `post_per_layer_input_norm` to heal the
    PLE 256 -> 192 RMS scale shift.
  - Chunked C=128 lm_head + softcap(30.0) + SFT CE + beta * KL(teacher || student).
  - Lossless on-grid merge & export back to Q4_0 g32 MLX pack (`max_abs == 0.0` verified).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import shutil
import time
from typing import Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from g4qat.engines.mlx_native.model import Gemma4NeoModel, Q4Linear, simulate_a8_kc
from g4qat.io.pack_stream import PackReader, StreamingSafetensorsWriter


def levels_fixed(w: mx.array, d: mx.array) -> mx.array:
    o, i = w.shape
    d32 = d.astype(mx.float32)[..., None]
    b = w.astype(mx.float32).reshape(o, i // 32, 32)
    return mx.clip(mx.round(b / mx.where(d32 == 0, 1.0, d32)), -8.0, 7.0).reshape(o, i)


def q4_fixed(w: mx.array, d: mx.array) -> mx.array:
    o, i = w.shape
    L = levels_fixed(w, d).reshape(o, i // 32, 32)
    return (L * d.astype(mx.float32)[..., None]).reshape(o, i)


def pack_u4_levels(levels_i8: np.ndarray) -> np.ndarray:
    """Pack integer levels in [-8, 7] of shape (out, in) into MLX uint32 (out, in // 8)."""
    o, i = levels_i8.shape
    u = (levels_i8.astype(np.int32) + 8).astype(np.uint32).reshape(o, i // 8, 8)
    packed = np.zeros((o, i // 8), dtype=np.uint32)
    for k in range(8):
        packed |= (u[..., k] & np.uint32(0xF)) << np.uint32(4 * k)
    return packed


class QATLoRALinear(nn.Module):
    """On-grid Q4_0 LoRA-QAT module with optional W4A8 INT8-Activation STE."""

    def __init__(self, q4: Q4Linear, rank: int = 8, scale: float = 2.0, seed: int = 0, a8_ste: bool = True):
        super().__init__()
        deq = mx.dequantize(q4.weight, q4.scales, q4.biases, group_size=32, bits=4).astype(mx.bfloat16)
        out_d, in_d = deq.shape
        self.weight = deq
        self.d = q4.scales
        self.scale = float(scale)
        self.a8_ste = bool(a8_ste)
        k = mx.random.key(seed)
        self.lora_a = mx.random.uniform(-1.0 / math.sqrt(in_d), 1.0 / math.sqrt(in_d), (in_d, rank), key=k).astype(
            mx.bfloat16
        )
        self.lora_b = mx.zeros((rank, out_d), dtype=mx.bfloat16)

    def merged_fp32(self) -> mx.array:
        return self.weight.astype(mx.float32) + self.scale * (
            self.lora_a.astype(mx.float32) @ self.lora_b.astype(mx.float32)
        ).T

    def __call__(self, x: mx.array) -> mx.array:
        if self.a8_ste:
            x = simulate_a8_kc(x)
        wm = self.merged_fp32()
        w = (wm + mx.stop_gradient(q4_fixed(wm, self.d) - wm)).astype(x.dtype)
        return x @ w.T


def apply_neo_qat_lora(
    model: Gemma4NeoModel,
    rank: int = 8,
    ple_rank: int = 16,
    scale: float = 2.0,
    a8_ste: bool = True,
) -> Tuple[int, int]:
    """Replace all 276 Q4Linear modules with QATLoRALinear and unfreeze PLE norms."""
    model.freeze()
    repl = []
    n_ple = 0
    n_dec = 0
    for name, mod in model.named_modules():
        if isinstance(mod, Q4Linear):
            is_ple = "per_layer" in name
            r = ple_rank if is_ple else rank
            q = QATLoRALinear(mod, rank=r, scale=scale, seed=len(repl) + 17, a8_ste=a8_ste)
            q.freeze()
            q.unfreeze(keys=["lora_a", "lora_b"], strict=False)
            repl.append((name, q))
            if is_ple:
                n_ple += 1
            else:
                n_dec += 1
    model.update_modules(tree_unflatten(repl))
    model.unfreeze(keys=["per_layer_projection_norm"], strict=False)
    for layer in model.layers:
        layer.unfreeze(keys=["post_per_layer_input_norm"], strict=False)
    mx.eval(model.parameters())
    return n_dec, n_ple


def module_path_to_pack_key(name: str) -> str:
    """Map Gemma4NeoModel module path to safetensors pack key prefix."""
    # e.g. 'per_layer_model_projection' -> 'language_model.model.per_layer_model_projection'
    # e.g. 'layers.0.gate_proj' -> 'language_model.model.layers.0.mlp.gate_proj'
    # e.g. 'layers.0.self_attn.q_proj' -> 'language_model.model.layers.0.self_attn.q_proj'
    # e.g. 'layers.0.per_layer_input_gate' -> 'language_model.model.layers.0.per_layer_input_gate'
    parts = name.split(".")
    if len(parts) == 3 and parts[0] == "layers" and parts[2] in ("gate_proj", "up_proj", "down_proj"):
        return f"language_model.model.layers.{parts[1]}.mlp.{parts[2]}"
    return f"language_model.model.{name}"


def precompute_teacher_hidden(
    teacher_pack: str,
    gen_seqs: List[List[int]],
    cache_path: str,
    n_seqs: int,
) -> Dict[str, mx.array]:
    """Precompute Clean Official QAT Teacher final hidden states for general.jsonl."""
    if os.path.exists(cache_path):
        print(f"[teacher] Loading cached hidden states from {cache_path}", flush=True)
        return mx.load(cache_path)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    t0 = time.time()
    print(f"[teacher] Loading Clean Official QAT Teacher from {teacher_pack}...", flush=True)
    teacher = Gemma4NeoModel.from_pack(teacher_pack, a8_ste=False)
    mx.eval(teacher.parameters())
    out: Dict[str, mx.array] = {}
    k = min(n_seqs, len(gen_seqs))
    for i in range(k):
        xg = mx.array([gen_seqs[i]], dtype=mx.int32)
        ht, _ = teacher.forward_hidden(xg[:, :-1], None)
        ht = ht.astype(mx.bfloat16)
        mx.eval(ht)
        out[f"ht_{i:04d}"] = ht[0]
        if (i + 1) % 25 == 0 or i + 1 == k:
            print(f"[teacher] precomputed {i + 1}/{k} ({time.time() - t0:.1f}s)", flush=True)
            mx.clear_cache()
    mx.save_safetensors(cache_path, out)
    del teacher
    mx.clear_cache()
    print(f"[teacher] Saved {k} hidden states to {cache_path} in {time.time() - t0:.1f}s", flush=True)
    return out


def export_neo_pack(model: Gemma4NeoModel, init_pack_dir: str, out_pack_dir: str) -> Dict[str, float]:
    """Losslessly merge QATLoRALinear & updated PLE norms into a Q4_0 g32 MLX safetensors pack."""
    os.makedirs(out_pack_dir, exist_ok=True)
    overrides_u32: Dict[str, np.ndarray] = {}
    overrides_bf16: Dict[str, np.ndarray] = {}
    max_err = 0.0
    n_merged = 0
    n_changed_nibbles = 0
    n_total_nibbles = 0

    for name, mod in model.named_modules():
        if isinstance(mod, QATLoRALinear):
            pk = module_path_to_pack_key(name)
            wm = mod.merged_fp32()
            L = levels_fixed(wm, mod.d)
            q_ref = q4_fixed(wm, mod.d)
            mx.eval(L, q_ref, mod.d)
            L_np = np.array(L, dtype=np.int8)
            packed = pack_u4_levels(L_np)
            # Verify exact on-grid roundtrip (mx.dequantize outputs bf16)
            b = (-8.0 * mod.d.astype(mx.float32)).astype(mx.bfloat16)
            deq = mx.dequantize(mx.array(packed), mod.d, b, group_size=32, bits=4).astype(mx.float32)
            q_ref_bf16 = q_ref.astype(mx.bfloat16).astype(mx.float32)
            err = float(mx.max(mx.abs(deq - q_ref_bf16)).item())
            if err > max_err:
                max_err = err
            # Count nibble flips vs base
            L0 = levels_fixed(mod.weight, mod.d)
            mx.eval(L0)
            n_changed_nibbles += int(mx.sum(L != L0).item())
            n_total_nibbles += int(L.size)
            overrides_u32[pk + ".weight"] = packed
            n_merged += 1

    # Updated PLE norms
    def to_bf16_u16(arr: mx.array) -> np.ndarray:
        mx.eval(arr)
        return np.array(arr.astype(mx.bfloat16).view(mx.uint16), dtype=np.uint16)

    overrides_bf16["language_model.model.per_layer_projection_norm.weight"] = to_bf16_u16(
        model.per_layer_projection_norm
    )
    for i, layer in enumerate(model.layers):
        overrides_bf16[f"language_model.model.layers.{i}.post_per_layer_input_norm.weight"] = to_bf16_u16(
            layer.post_per_layer_input_norm
        )

    reader = PackReader(os.path.join(init_pack_dir, "model.safetensors"))
    try:
        specs = [(k, reader.header[k]["dtype"], tuple(reader.header[k]["shape"])) for k in reader.keys()]
        writer = StreamingSafetensorsWriter(os.path.join(out_pack_dir, "model.safetensors"), specs, metadata=reader.metadata)
        for k in reader.keys():
            if k in overrides_u32:
                writer.write_tensor(k, overrides_u32[k])
            elif k in overrides_bf16:
                writer.write_tensor(k, overrides_bf16[k])
            else:
                writer.copy_from_reader(reader, k)
        writer.finalize()
    finally:
        reader.close()

    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        src = os.path.join(init_pack_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_pack_dir, fname))

    assert max_err == 0.0, f"On-grid export error non-zero: {max_err}"
    return {
        "n_merged": n_merged,
        "max_err": max_err,
        "nibble_flip_pct": 100.0 * n_changed_nibbles / max(1, n_total_nibbles),
    }


def collate(exs: List[dict]) -> Tuple[mx.array, mx.array]:
    L = max(len(e["ids"]) for e in exs)
    x = [[0] * L for _ in exs]
    m = [[0.0] * L for _ in exs]
    for b, e in enumerate(exs):
        ids = e["ids"]
        x[b][: len(ids)] = ids
        for t in range(e["n_prompt"] - 1, len(ids) - 1):
            m[b][t] = 1.0
    return mx.array(x, dtype=mx.int32), mx.array(m, dtype=mx.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="M16 Native MLX QAT-v2 Distillation Trainer for Gemma4-Neo")
    ap.add_argument("--student", default="out/neo/neo-a-2.28g-init")
    ap.add_argument("--teacher", default="out/canonical/clean-qat-g32exact")
    ap.add_argument("--data-dir", default="docs/Plan/m9/raw")
    ap.add_argument("--teacher-cache", default="out/neo/m16-teacher-cache/gen_ht_200.safetensors")
    ap.add_argument("--ckpt", default="out/neo/m16-ckpt")
    ap.add_argument("--export-dir", default="out/neo/neo-a-2.28g-qatv2")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--ple-rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--gen-len", type=int, default=256)
    ap.add_argument("--a8-ste", action="store_true", default=True)
    ap.add_argument("--no-a8-ste", dest="a8_ste", action="store_false")
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=30)
    ap.add_argument("--cache-gb", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    os.makedirs(a.ckpt, exist_ok=True)
    mx.set_cache_limit(int(a.cache_gb * (2**30)))

    train_data = [json.loads(l) for l in open(os.path.join(a.data_dir, "sft_train.jsonl"), "r", encoding="utf-8")]
    valid_data = [json.loads(l) for l in open(os.path.join(a.data_dir, "sft_valid.jsonl"), "r", encoding="utf-8")]
    gen_seqs = [json.loads(l)["ids"] for l in open(os.path.join(a.data_dir, "general.jsonl"), "r", encoding="utf-8")]

    n_gen_cache = min(len(gen_seqs), max(a.steps, 200))
    teacher_ht = precompute_teacher_hidden(a.teacher, gen_seqs, a.teacher_cache, n_gen_cache)
    n_gen_cache = len(teacher_ht)

    t0 = time.time()
    print(f"[student] Loading {a.student} (a8_ste={a.a8_ste})...", flush=True)
    model = Gemma4NeoModel.from_pack(a.student, a8_ste=a.a8_ste)
    n_dec, n_ple = apply_neo_qat_lora(model, rank=a.rank, ple_rank=a.ple_rank, scale=a.scale, a8_ste=a.a8_ste)
    n_trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))

    sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-7, a.lr, a.warmup),
            optim.cosine_decay(a.lr, max(1, a.steps - a.warmup), a.lr * 0.1),
        ],
        [a.warmup],
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
    start = 0
    ckpts = sorted(glob.glob(f"{a.ckpt}/step_*.json"))
    if ckpts:
        meta = json.load(open(ckpts[-1]))
        start = int(meta["step"])
        tag = ckpts[-1][:-5]
        model.load_weights(list(mx.load(tag + "_lora.safetensors").items()), strict=False)
        opt.init(model.trainable_parameters())
        opt.state = tree_unflatten(list(mx.load(tag + "_opt.safetensors").items()))
        print(f"[resume] Resumed from step {start} ({tag})", flush=True)

    print(
        f"[setup] {time.time() - t0:.1f}s | dec_lora={n_dec} ple_lora={n_ple} trainable={n_trainable:,} "
        f"| train={len(train_data)} valid={len(valid_data)} gen_cache={len(teacher_ht)} "
        f"| steps={a.steps} batch={a.batch} lr={a.lr} beta={a.beta} a8_ste={a.a8_ste}",
        flush=True,
    )

    spe = math.ceil(len(train_data) / a.batch)

    def batch_at(step: int) -> List[dict]:
        ep, k = divmod(step, spe)
        order = list(range(len(train_data)))
        random.Random(a.seed * 1000 + ep).shuffle(order)
        return [train_data[i] for i in order[k * a.batch : (k + 1) * a.batch]] or [train_data[order[0]]]

    def loss_sft_eval(m_net: Gemma4NeoModel, x: mx.array, m: mx.array, denom: float, C: int = 64):
        h, _ = m_net.forward_hidden(x[:, :-1], None)
        tgt = x[:, 1:]
        mm = m[:, :-1]
        tot = mx.array(0.0, dtype=mx.float32)
        for i in range(0, h.shape[1], C):
            ls = m_net.head_logits(h[:, i : i + C])
            tot = tot + (nn.losses.cross_entropy(ls, tgt[:, i : i + C]) * mm[:, i : i + C]).sum()
        return tot / denom, mm.sum()

    def backbone_vjp(m_net: Gemma4NeoModel, ids: mx.array, dh: mx.array) -> mx.array:
        h, _ = m_net.forward_hidden(ids, None)
        return (h.astype(mx.float32) * mx.stop_gradient(dh.astype(mx.float32))).sum()

    vg_backbone = nn.value_and_grad(model, backbone_vjp)

    def sft_grad_step(x: mx.array, m: mx.array, denom: float, C: int = 64):
        """Micro-batch=1 decoupled chunked lm_head + backbone VJP (bounded <=13GB, zero Metal 0000000e)."""
        h_det, _ = model.forward_hidden(x[:, :-1], None)
        h_det = mx.stop_gradient(h_det)
        mx.eval(h_det)
        tgt = x[:, 1:]
        mm = m[:, :-1]
        dh_chunks = []
        tot_loss = 0.0
        for i in range(0, h_det.shape[1], C):
            hc = h_det[:, i : i + C]
            tc = tgt[:, i : i + C]
            mc = mm[:, i : i + C]

            def chunk_fn(h_in):
                ls = model.head_logits(h_in)
                return (nn.losses.cross_entropy(ls, tc) * mc).sum() / denom

            lv, dhc = mx.value_and_grad(chunk_fn)(hc)
            mx.eval(lv, dhc)
            tot_loss += float(lv.item())
            dh_chunks.append(dhc)
        dh = mx.concatenate(dh_chunks, axis=1)
        _, gg = vg_backbone(model, x[:, :-1], dh)
        mx.eval(gg)
        return tot_loss, gg

    def kl_grad_step(xg: mx.array, ht: mx.array, C: int = 64):
        """Decoupled chunked KL(teacher || student) + backbone VJP (exact gradient, tiny Metal buffers)."""
        h_det, _ = model.forward_hidden(xg[:, :-1], None)
        h_det = mx.stop_gradient(h_det)
        mx.eval(h_det)
        n = h_det.shape[1]
        dh_chunks = []
        tot_kl = 0.0
        for i in range(0, n, C):
            hc = h_det[:, i : i + C]
            htc = ht[:, i : i + C]
            lt = mx.stop_gradient(model.head_logits(htc))
            lpt = lt - mx.logsumexp(lt, axis=-1, keepdims=True)
            pt = mx.exp(lpt)
            mx.eval(lpt, pt)

            def chunk_fn(h_in):
                ls = model.head_logits(h_in)
                lps = ls - mx.logsumexp(ls, axis=-1, keepdims=True)
                kl_c = (pt * (lpt - lps)).sum()
                return a.beta * kl_c / n

            kv, dhc = mx.value_and_grad(chunk_fn)(hc)
            mx.eval(kv, dhc)
            tot_kl += float(kv.item())
            dh_chunks.append(dhc)
        dh = mx.concatenate(dh_chunks, axis=1)
        _, gg = vg_backbone(model, xg[:, :-1], dh)
        mx.eval(gg)
        return tot_kl, 0.0, gg

    def add_grads(g1, g2):
        if g1 is None:
            return g2
        return tree_unflatten([(k, v + w) for (k, v), (_, w) in zip(tree_flatten(g1), tree_flatten(g2))])

    def evaluate() -> float:
        tot = 0.0
        n = 0.0
        for i in range(len(valid_data)):
            x, m = collate(valid_data[i : i + 1])
            l, k = loss_sft_eval(model, x, m, 1.0)
            mx.eval(l, k)
            tot += l.item()
            n += k.item()
            mx.clear_cache()
        return tot / max(1.0, n)

    def save_ckpt(step: int, val_loss: float | None = None) -> None:
        tag = f"{a.ckpt}/step_{step:06d}"
        mx.save_safetensors(tag + "_lora.safetensors", dict(tree_flatten(model.trainable_parameters())))
        mx.save_safetensors(tag + "_opt.safetensors", dict(tree_flatten(opt.state)))
        json.dump(
            dict(
                step=step,
                steps=a.steps,
                rank=a.rank,
                ple_rank=a.ple_rank,
                scale=a.scale,
                lr=a.lr,
                beta=a.beta,
                a8_ste=a.a8_ste,
                val=val_loss,
                time=time.strftime("%F %T"),
            ),
            open(tag + ".json", "w"),
        )

    best_val = 1e9
    best_step = start
    if start == 0:
        v0 = evaluate()
        best_val = v0
        print(f"[eval] step 0 val_sft={v0:.4f}", flush=True)

    acc = dict(sft=0.0, kl=0.0, ce=0.0, n=0)
    tt = time.time()
    ntok = 0

    for step in range(start, a.steps):
        exs = batch_at(step)
        denom = float(sum(e["n_target"] for e in exs))
        g = None
        ls = 0.0
        for j in range(len(exs)):
            x, m = collate(exs[j : j + 1])
            l_val, gg = sft_grad_step(x, m, denom, C=64)
            g = add_grads(g, gg)
            mx.eval(g)
            ls += l_val
            mx.clear_cache()

        gi = step % n_gen_cache
        seq_g = gen_seqs[gi][: a.gen_len]
        xg = mx.array([seq_g], dtype=mx.int32)
        ht = teacher_ht[f"ht_{gi:04d}"][None, : len(seq_g) - 1, :]
        kl_val, ce_val, gg = kl_grad_step(xg, ht, C=64)
        g = add_grads(g, gg)
        mx.eval(g)
        mx.clear_cache()

        opt.update(model, g)
        mx.eval(model.trainable_parameters(), opt.state)
        acc["sft"] += ls
        acc["kl"] += kl_val
        acc["ce"] += ce_val
        acc["n"] += 1
        ntok += int(denom) + int(xg.shape[1])

        gs = step + 1
        if gs % 5 == 0 or gs == start + 1:
            el = time.time() - tt
            n = acc["n"]
            print(
                f"step {gs:3d}/{a.steps} | sft {acc['sft']/n:.4f} | kl {acc['kl']/n:.4f} "
                f"| gen_ce {acc['ce']/n:.3f} | lr {sched(mx.array(step)).item():.2e} "
                f"| tok/s {ntok/el:.0f} | s/step {el/n:.1f} | peak {mx.get_peak_memory()/1e9:.1f}GB",
                flush=True,
            )
            acc = dict(sft=0.0, kl=0.0, ce=0.0, n=0)
            tt = time.time()
            ntok = 0

        val_now = None
        if gs % a.eval_every == 0 or gs == a.steps:
            val_now = evaluate()
            print(f"[eval] step {gs} val_sft={val_now:.4f}", flush=True)
            if val_now < best_val:
                best_val = val_now
                best_step = gs
        if gs % a.save_every == 0 or gs == a.steps:
            save_ckpt(gs, val_now)
        mx.clear_cache()

    print(f"[export] Exporting final model (best_step={best_step}, best_val={best_val:.4f}) to {a.export_dir}...", flush=True)
    rep = export_neo_pack(model, a.student, a.export_dir)
    print(f"[export] DONE: {json.dumps(rep)}", flush=True)


if __name__ == "__main__":
    main()
