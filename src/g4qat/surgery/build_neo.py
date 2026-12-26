"""Gemma4-Neo Architecture Surgery Engine (g4qat v3.0 — Coordinate-Aligned Lossless-Grid Edition).

Transforms the Canonical Clean Official QAT Master (`out/canonical/clean-qat-g32exact`, 2.89GB MLX Pack)
into `Gemma4-Neo-2.16G` (neo_b) or `Gemma4-Neo-2.28G` (neo_a) in streaming low-memory mode:

  1. Coordinate-Axis Structured PLE Pruning (`ple_dim`: 256 -> 192):
     - Because `gelu(x @ W_gate) * pli` is an elementwise nonlinearity (NOT rotation-invariant!),
       we score all 256 PLE coordinates globally across all 35 layers by coupled energy:
       E_c = sum_l ||W_proj_l[:, c]||_2 * sqrt(||W_gate_l[c, :]||_2 * (rms(PLE_l[:, c]) + rms(W_plp_l[c, :])))
     - Keeping the top-192 coordinates keeps `gelu * pli` 100% aligned, keeps `per_layer_projection_norm`
       100% exact, AND keeps `per_layer_input_gate` + `per_layer_model_projection` 100% LOSSLESSLY
       row-sliced on the original official Q4_0 blocks!
     - Streams `embed_tokens_per_layer` in ONE single fast pass (saving scales/biases in ~220MB RAM).
  2. Structured GeGLU MLP Pruning (for `neo_b`: L15..L29 `12288 -> 9216`):
     - Scores each channel j by coupled GeGLU energy:
       I_j = ||W_down[:, j]||_2 * sqrt(||W_gate[j, :]||_2 * ||W_up[j, :]||_2)
     - Row-slices `gate_proj` and `up_proj` LOSSLESSLY on original Q4_0 blocks;
       column-slices + MSE-optimal Q4_0 g32 requantizes `down_proj`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from g4qat.config.model_spec import DEFAULT_CLEAN_MASTER, NeoModelSpec, get_preset
from g4qat.grid import pack_u32_nibbles, requant_sym
from g4qat.io.pack_stream import (
    PackReader,
    StreamingSafetensorsWriter,
)

PFX = "language_model.model."


def quantize_q4_mlx_pack(wf: np.ndarray, group: int = 32) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize float32 [rows, cols] -> MLX affine Q4_0 g32 (u32_weights, bf16_scales_u16, bf16_biases_u16)."""
    t = torch.from_numpy(np.ascontiguousarray(wf, dtype=np.float32))
    q_s8, s_bf16 = requant_sym(t, group)
    L_u8 = (q_s8.to(torch.int16) + 8).to(torch.uint8).numpy()
    wq = pack_u32_nibbles(L_u8)
    s_u16 = s_bf16.view(torch.int16).numpy().view(np.uint16).copy()
    b_bf16 = (-8.0 * s_bf16.float()).to(torch.bfloat16)
    b_u16 = b_bf16.view(torch.int16).numpy().view(np.uint16).copy()
    return wq, s_u16, b_u16


def select_ple_coordinates(
    reader: PackReader,
    target_ple_dim: int,
    orig_ple_dim: int = 256,
    num_layers: int = 35,
    sample_rows: int = 65536,
    chunk_rows: int = 8192,
) -> Tuple[np.ndarray, float]:
    """Select top-`target_ple_dim` global PLE coordinate indices [0..255] preserving gelu*pli alignment."""
    vocab = min(sample_rows, reader.shape(PFX + "embed_tokens_per_layer.weight")[0])
    ple_sq = np.zeros((num_layers, orig_ple_dim), dtype=np.float64)
    for r0 in range(0, vocab, chunk_rows):
        r1 = min(vocab, r0 + chunk_rows)
        blk = reader.dequant_q4_tensor(PFX + "embed_tokens_per_layer", r0, r1)
        blk = blk.reshape(r1 - r0, num_layers, orig_ple_dim)
        ple_sq += (blk.astype(np.float64) ** 2).sum(axis=0)
    ple_rms = np.sqrt(ple_sq / vocab + 1e-12)  # [35, 256]

    plp = reader.dequant_q4_tensor(PFX + "per_layer_model_projection").reshape(num_layers, orig_ple_dim, -1)
    plp_rms = np.sqrt((plp.astype(np.float64) ** 2).mean(axis=-1) + 1e-12)  # [35, 256]
    pnorm = np.abs(reader.get_f32(PFX + "per_layer_projection_norm.weight")).astype(np.float64)  # [256]

    score = np.zeros((orig_ple_dim,), dtype=np.float64)
    for i in range(num_layers):
        wg = reader.dequant_q4_tensor(f"{PFX}layers.{i}.per_layer_input_gate")   # [256, 1536]
        wp = reader.dequant_q4_tensor(f"{PFX}layers.{i}.per_layer_projection")   # [1536, 256]
        gn = np.linalg.norm(wg, axis=1).astype(np.float64)
        pn = np.linalg.norm(wp, axis=0).astype(np.float64)
        # Coupled coordinate importance across gate, projection, PLE table, and plp
        score += pn * np.sqrt(gn * (ple_rms[i] + plp_rms[i] * pnorm) + 1e-12)

    keep = np.sort(np.argsort(score)[::-1][:target_ple_dim])
    retained = float(score[keep].sum() / (score.sum() + 1e-12))
    return keep, retained


def select_mlp_channels(reader: PackReader, layer_idx: int, keep_dim: int) -> Tuple[np.ndarray, float]:
    """Select top-`keep_dim` GeGLU channels for layer `layer_idx` by coupled weight energy."""
    gate = reader.dequant_q4_tensor(f"{PFX}layers.{layer_idx}.mlp.gate_proj")  # [F, 1536]
    up = reader.dequant_q4_tensor(f"{PFX}layers.{layer_idx}.mlp.up_proj")      # [F, 1536]
    down = reader.dequant_q4_tensor(f"{PFX}layers.{layer_idx}.mlp.down_proj")  # [1536, F]
    g_n = np.linalg.norm(gate, axis=1)
    u_n = np.linalg.norm(up, axis=1)
    d_n = np.linalg.norm(down, axis=0)
    score = d_n * np.sqrt(g_n * u_n + 1e-12)
    idx = np.sort(np.argsort(score)[::-1][:keep_dim])
    retained = float(score[idx].sum() / (score.sum() + 1e-12))
    return idx, retained


def run_surgery(src_dir: str, out_dir: str, preset: str = "neo_b") -> dict:
    t0 = time.time()
    spec: NeoModelSpec = get_preset(preset)
    os.makedirs(out_dir, exist_ok=True)
    src_st = os.path.join(src_dir, "model.safetensors")
    out_st = os.path.join(out_dir, "model.safetensors")

    with PackReader(src_st) as reader:
        orig_ple_dim = reader.shape(PFX + "per_layer_projection_norm.weight")[0]
        do_ple = spec.ple_dim != orig_ple_dim
        print(f"[surgery] preset={preset} ({spec.name}) ple_dim {orig_ple_dim}->{spec.ple_dim}", flush=True)

        ple_keep = None
        ple_energy = 1.0
        if do_ple:
            t_p = time.time()
            ple_keep, ple_energy = select_ple_coordinates(reader, spec.ple_dim, orig_ple_dim, spec.num_hidden_layers)
            print(f"[surgery] PLE coord selection done in {time.time() - t_p:.1f}s | energy={ple_energy:.4f}", flush=True)

        mlp_keep: Dict[int, np.ndarray] = {}
        mlp_energy: Dict[int, float] = {}
        for i in range(spec.num_hidden_layers):
            orig_ff = reader.shape(f"{PFX}layers.{i}.mlp.gate_proj.weight")[0]
            tgt_ff = spec.layer_ff_dims[i]
            if tgt_ff < orig_ff:
                idx, ret = select_mlp_channels(reader, i, tgt_ff)
                mlp_keep[i] = idx
                mlp_energy[i] = ret
        if mlp_keep:
            print(f"[surgery] MLP coord selection for {len(mlp_keep)} layers | mean energy={np.mean(list(mlp_energy.values())):.4f}", flush=True)

        # Single-pass streaming transform of embed_tokens_per_layer into temp raw files (3x faster!)
        ple_tmp_files: Dict[str, str] = {}
        tmp_dir = None
        if do_ple:
            t_e = time.time()
            tmp_dir = tempfile.mkdtemp(prefix="neo_ple_")
            for sfx in ("weight", "scales", "biases"):
                ple_tmp_files[sfx] = os.path.join(tmp_dir, sfx + ".bin")
            fw = open(ple_tmp_files["weight"], "wb")
            fs = open(ple_tmp_files["scales"], "wb")
            fb = open(ple_tmp_files["biases"], "wb")
            vocab = reader.shape(PFX + "embed_tokens_per_layer.weight")[0]
            scale_adj = math.sqrt(orig_ple_dim / spec.ple_dim)
            chunk_rows = 8192
            for r0 in range(0, vocab, chunk_rows):
                r1 = min(vocab, r0 + chunk_rows)
                blk = reader.dequant_q4_tensor(PFX + "embed_tokens_per_layer", r0, r1)
                blk = blk.reshape(r1 - r0, spec.num_hidden_layers, orig_ple_dim)[:, :, ple_keep] * scale_adj
                blk = blk.reshape(r1 - r0, spec.num_hidden_layers * spec.ple_dim)
                wq, sc, bi = quantize_q4_mlx_pack(blk, 32)
                fw.write(np.ascontiguousarray(wq).tobytes())
                fs.write(np.ascontiguousarray(sc).tobytes())
                fb.write(np.ascontiguousarray(bi).tobytes())
            fw.close(); fs.close(); fb.close()
            print(f"[surgery] PLE table single-pass requant done in {time.time() - t_e:.1f}s", flush=True)

        # Build output header specs
        out_specs: List[Tuple[str, str, Tuple[int, ...]]] = []
        for k in sorted(reader.keys()):
            dt = reader.dtype(k)
            shp = list(reader.shape(k))
            if do_ple:
                if k == PFX + "embed_tokens_per_layer.weight":
                    shp[1] = (spec.num_hidden_layers * spec.ple_dim) // 8
                elif k in (PFX + "embed_tokens_per_layer.scales", PFX + "embed_tokens_per_layer.biases"):
                    shp[1] = (spec.num_hidden_layers * spec.ple_dim) // 32
                elif k.startswith(PFX + "per_layer_model_projection."):
                    shp[0] = spec.num_hidden_layers * spec.ple_dim
                elif k == PFX + "per_layer_projection_norm.weight":
                    shp[0] = spec.ple_dim
                elif ".per_layer_input_gate." in k:
                    shp[0] = spec.ple_dim
                elif ".per_layer_projection.weight" in k:
                    shp[1] = spec.ple_dim // 8
                elif ".per_layer_projection.scales" in k or ".per_layer_projection.biases" in k:
                    shp[1] = spec.ple_dim // 32
            if ".mlp." in k:
                parts = k.split(".")
                li = int(parts[parts.index("layers") + 1])
                if li in mlp_keep:
                    tgt_ff = spec.layer_ff_dims[li]
                    if ".mlp.gate_proj." in k or ".mlp.up_proj." in k:
                        shp[0] = tgt_ff
                    elif ".mlp.down_proj.weight" in k:
                        shp[1] = tgt_ff // 8
                    elif ".mlp.down_proj.scales" in k or ".mlp.down_proj.biases" in k:
                        shp[1] = tgt_ff // 32
            out_specs.append((k, dt, tuple(shp)))

        writer = StreamingSafetensorsWriter(out_st, out_specs, metadata={"format": "mlx", "neo_preset": preset})
        q4_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        idx_map = {"weight": 0, "scales": 1, "biases": 2}

        # Precompute flat row indices for per_layer_model_projection [35*256 -> 35*192]
        plp_rows = None
        if do_ple:
            plp_rows = np.concatenate([i * orig_ple_dim + ple_keep for i in range(spec.num_hidden_layers)])

        try:
            for k, dt, shp in out_specs:
                if do_ple and k.startswith(PFX + "embed_tokens_per_layer."):
                    sfx = k.split(".")[-1]
                    with open(ple_tmp_files[sfx], "rb") as tf:
                        while buf := tf.read(32 * 1024 * 1024):
                            writer.write_chunk(k, buf)
                    continue

                if do_ple and k.startswith(PFX + "per_layer_model_projection."):
                    # LOSSLESS row slicing directly on official Q4_0 blocks!
                    writer.write_tensor(k, reader.get(k)[plp_rows])
                    continue

                if do_ple and k == PFX + "per_layer_projection_norm.weight":
                    writer.write_tensor(k, reader.get(k)[ple_keep])
                    continue

                if do_ple and ".per_layer_input_gate." in k:
                    # LOSSLESS row slicing directly on official Q4_0 blocks!
                    writer.write_tensor(k, reader.get(k)[ple_keep])
                    continue

                if do_ple and ".per_layer_projection." in k:
                    base = k.rsplit(".", 1)[0]
                    if base not in q4_cache:
                        W = reader.dequant_q4_tensor(base)[:, ple_keep]  # [1536, 192]
                        q4_cache[base] = quantize_q4_mlx_pack(W, 32)
                    writer.write_tensor(k, q4_cache[base][idx_map[k.split(".")[-1]]])
                    if k.endswith(".weight"):
                        del q4_cache[base]
                    continue

                if ".mlp." in k:
                    parts = k.split(".")
                    li = int(parts[parts.index("layers") + 1])
                    if li in mlp_keep:
                        idx = mlp_keep[li]
                        if ".mlp.gate_proj." in k or ".mlp.up_proj." in k:
                            writer.write_tensor(k, reader.get(k)[idx])
                            continue
                        elif ".mlp.down_proj." in k:
                            base = k.rsplit(".", 1)[0]
                            if base not in q4_cache:
                                W = reader.dequant_q4_tensor(base)[:, idx]
                                q4_cache[base] = quantize_q4_mlx_pack(W, 32)
                            writer.write_tensor(k, q4_cache[base][idx_map[k.split(".")[-1]]])
                            if k.endswith(".weight"):
                                del q4_cache[base]
                            continue

                writer.copy_from_reader(reader, k)

            writer.finalize()
        finally:
            if tmp_dir and os.path.isdir(tmp_dir):
                shutil.rmtree(tmp_dir, ignore_errors=True)

    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        sp = os.path.join(src_dir, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(out_dir, fn))

    base_cfg = json.load(open(os.path.join(src_dir, "config.json"), "r", encoding="utf-8"))
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(spec.to_hf_config(base_cfg), f, indent=2, ensure_ascii=False)

    h = hashlib.sha256()
    with open(out_st, "rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    st_bytes = os.path.getsize(out_st)

    report = {
        "preset": preset,
        "method": "coordinate_aligned_structured_pruning",
        "spec": spec.to_dict(),
        "source_master": src_dir,
        "out_safetensors_bytes": st_bytes,
        "out_safetensors_sha256": h.hexdigest(),
        "ple_coord_energy": ple_energy,
        "mlp_pruned_layers": sorted(mlp_keep.keys()),
        "mlp_mean_energy": float(np.mean(list(mlp_energy.values()))) if mlp_energy else 1.0,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(out_dir, "surgery_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[surgery] DONE in {report['elapsed_s']}s | pack={st_bytes:,d} B ({st_bytes/1e9:.3f} GB)", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Gemma4-Neo model pack via coordinate-aligned architecture surgery.")
    ap.add_argument("--src", default=DEFAULT_CLEAN_MASTER)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="neo_b", choices=["neo_b", "neo_a", "e2b"])
    args = ap.parse_args()
    run_surgery(args.src, args.out, args.preset)


if __name__ == "__main__":
    main()
