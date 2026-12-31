// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Lex Chien / XsOin
// Streaming low-memory (<300MB RAM) MLX Exact-Grid Pack -> Gemma4-Neo SBS (BlobStore V2) packager.
// Usage: gemma_neo_pack --mlx DIR --tok-sbs REF.sbs --out OUT.sbs [--preset neo_b|neo_a|e2b]

#include <fcntl.h>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include "gemma/configs.h"
#include "gemma/model_store.h"
#include "gemma/tensor_info.h"
#include "io/blob_store.h"
#include "util/mat.h"
#include "util/threading_context.h"

using json = nlohmann::json;

namespace {

struct SafeFile {
  int fd = -1;
  uint64_t base = 0;
  json hdr;

  explicit SafeFile(const std::string& path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open safetensors: " + path);
    uint64_t n = 0;
    if (::pread(fd, &n, 8, 0) != 8) throw std::runtime_error("Short read header len");
    std::string raw(n, '\0');
    if (::pread(fd, raw.data(), n, 8) != static_cast<ssize_t>(n)) throw std::runtime_error("Short read header");
    hdr = json::parse(raw);
    base = 8 + n;
  }
  ~SafeFile() { if (fd >= 0) ::close(fd); }

  bool Has(const std::string& k) const { return hdr.contains(k); }

  std::vector<uint8_t> ReadBytes(const std::string& k) const {
    const auto& e = hdr.at(k);
    const uint64_t s = e.at("data_offsets")[0].get<uint64_t>();
    const uint64_t t = e.at("data_offsets")[1].get<uint64_t>();
    std::vector<uint8_t> out(t - s);
    uint64_t done = 0;
    while (done < out.size()) {
      ssize_t got = ::pread(fd, out.data() + done, out.size() - done, base + s + done);
      if (got <= 0) throw std::runtime_error("pread failed on " + k);
      done += static_cast<uint64_t>(got);
    }
    return out;
  }

  std::vector<size_t> Shape(const std::string& k) const {
    return hdr.at(k).at("shape").get<std::vector<size_t>>();
  }
};

inline uint16_t F32ToBF16(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float BF16ToF32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float v;
  std::memcpy(&v, &u, 4);
  return v;
}

// Convert MLX Q4 (uint32 [rows, cols/8], bf16 scales [rows, cols/32]) -> gemma.cpp Q4_0Stream [nblk, 18]
void AppendMlxQ4ToStream(const uint32_t* wq, const uint16_t* sc, size_t rows, size_t cols, std::vector<uint8_t>& out) {
  const size_t blks_per_row = cols / 32;
  const size_t nblk = rows * blks_per_row;
  const size_t old_sz = out.size();
  out.resize(old_sz + nblk * 18);
  uint8_t* dst = out.data() + old_sz;
  for (size_t b = 0; b < nblk; ++b) {
    uint8_t* p = dst + b * 18;
    std::memcpy(p, sc + b, 2);
    // 32 4-bit levels = 4 uint32s (low nibble first in MLX)
    uint8_t L[32];
    const uint32_t* w4 = wq + b * 4;
    for (int j = 0; j < 4; ++j) {
      uint32_t v = w4[j];
      for (int k = 0; k < 8; ++k) L[j * 8 + k] = static_cast<uint8_t>((v >> (4 * k)) & 15u);
    }
    for (int i = 0; i < 16; ++i) {
      p[2 + i] = static_cast<uint8_t>(L[i] | (L[i + 16] << 4));
    }
  }
}

void PackQ4Direct(const SafeFile& sf, const std::string& mlx_base, std::vector<uint8_t>& out) {
  auto wb = sf.ReadBytes(mlx_base + ".weight");
  auto sb = sf.ReadBytes(mlx_base + ".scales");
  auto shp = sf.Shape(mlx_base + ".weight");
  AppendMlxQ4ToStream(reinterpret_cast<const uint32_t*>(wb.data()),
                      reinterpret_cast<const uint16_t*>(sb.data()),
                      shp[0], shp[1] * 8, out);
}

void PackAttEin(const SafeFile& sf, const std::string& mlx_base, size_t hd, std::vector<uint8_t>& out) {
  // o_proj [model_dim, H*hd] -> transpose(1, 0, 2) -> [H, model_dim, hd]
  auto wb = sf.ReadBytes(mlx_base + ".weight");
  auto sb = sf.ReadBytes(mlx_base + ".scales");
  auto shp = sf.Shape(mlx_base + ".weight");
  const size_t D = shp[0], cols = shp[1] * 8;
  const size_t H = cols / hd;
  const size_t hd_u32 = hd / 8;
  const size_t hd_blk = hd / 32;
  const uint32_t* wq = reinterpret_cast<const uint32_t*>(wb.data());
  const uint16_t* sc = reinterpret_cast<const uint16_t*>(sb.data());
  std::vector<uint32_t> wt(H * D * hd_u32);
  std::vector<uint16_t> st(H * D * hd_blk);
  for (size_t h = 0; h < H; ++h) {
    for (size_t d = 0; d < D; ++d) {
      std::memcpy(wt.data() + (h * D + d) * hd_u32, wq + d * (H * hd_u32) + h * hd_u32, hd_u32 * 4);
      std::memcpy(st.data() + (h * D + d) * hd_blk, sc + d * (H * hd_blk) + h * hd_blk, hd_blk * 2);
    }
  }
  AppendMlxQ4ToStream(wt.data(), st.data(), H * D, hd, out);
}

std::vector<uint8_t> PackBF16Norm(const SafeFile& sf, const std::string& key, bool minus_one) {
  auto raw = sf.ReadBytes(key);
  const size_t n = raw.size() / 2;
  std::vector<uint8_t> out(n * 2);
  const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
  uint16_t* dst = reinterpret_cast<uint16_t*>(out.data());
  for (size_t i = 0; i < n; ++i) {
    float v = BF16ToF32(src[i]);
    if (minus_one) v -= 1.0f;
    dst[i] = F32ToBF16(v);
  }
  return out;
}

// 2027-01-01 fix: store RMSNorm offsets as F32. The runtime applies (1 + weight)
// (ops-inl.h RMSNorm, kPlainWeight=false). Storing BF16(w - 1) loses precision
// when w is near 0 (catastrophic cancellation, e.g. post_ple_ns_2 rel L2 5.41%)
// and when |w| >= 256 (the -1 falls below one BF16 ULP). F32(bf16(w) - 1) keeps
// the same (1 + weight) convention, so no loader/kernel change is needed, and
// restores w exactly except for a few |w| < 2^-16 elements in e1 (abs err <= 6e-8).
std::vector<uint8_t> PackF32NormOffset(const SafeFile& sf, const std::string& key) {
  auto raw = sf.ReadBytes(key);
  const size_t n = raw.size() / 2;
  std::vector<uint8_t> out(n * 4);
  const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
  for (size_t i = 0; i < n; ++i) {
    const float v = BF16ToF32(src[i]) - 1.0f;
    std::memcpy(out.data() + i * 4, &v, 4);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string mlx_dir, tok_sbs, out_sbs, preset = "neo_b";
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "--mlx" && i + 1 < argc) mlx_dir = argv[++i];
    else if (k == "--tok-sbs" && i + 1 < argc) tok_sbs = argv[++i];
    else if (k == "--out" && i + 1 < argc) out_sbs = argv[++i];
    else if (k == "--preset" && i + 1 < argc) preset = argv[++i];
  }
  if (mlx_dir.empty() || tok_sbs.empty() || out_sbs.empty()) {
    std::cerr << "Usage: gemma_neo_pack --mlx DIR --tok-sbs REF.sbs --out OUT.sbs [--preset neo_b|neo_a|e2b]\n";
    return 2;
  }

  gcpp::InternalInit();
  gcpp::ThreadingArgs ta; ta.max_threads = 2; ta.max_clusters = 1;
  gcpp::ThreadingContext ctx(ta);

  // Build ModelConfig matching preset
  gcpp::Model model_enum = (preset == "e2b") ? gcpp::Model::GEMMA4_2B_LM : gcpp::Model::GEMMA4_NEO_LM;
  gcpp::ModelConfig cfg(model_enum, gcpp::Type::kQ4_0, gcpp::PromptWrapping::GEMMA_IT);
  cfg.tokenizer_kind = gcpp::TokenizerKind::kHfBpe;
  if (preset == "neo_a") {
    for (size_t i = 15; i < cfg.num_layers; ++i) cfg.layer_configs[i].ff_hidden_dim = 12288;
  }

  // Extract raw tokenizer blob from reference official SBS
  std::vector<uint8_t> tok_blob;
  {
    gcpp::BlobReader br{gcpp::Path(tok_sbs)};
    const gcpp::BlobRange* r = br.Find("tokenizer");
    if (!r) throw std::runtime_error("Reference SBS missing tokenizer blob");
    tok_blob.resize(r->bytes);
    if (!br.CallWithSpan<uint8_t>("tokenizer", [&](hwy::Span<const uint8_t> sp) {
          std::memcpy(tok_blob.data(), sp.data(), sp.size());
        })) {
      throw std::runtime_error("Failed to read tokenizer blob");
    }
  }

  SafeFile sf(mlx_dir + "/model.safetensors");
  const std::string PFX = "language_model.model.";
  gcpp::TensorInfoRegistry reg(cfg);
  gcpp::BlobWriter writer{gcpp::Path(out_sbs), ctx};
  std::vector<uint32_t> toc;

  auto emit_mat = [&](const std::string& name, gcpp::Type type, const std::vector<uint8_t>& bytes) {
    const gcpp::TensorInfo* ti = reg.Find(name);
    if (!ti) throw std::runtime_error("Unknown tensor in TensorInfoRegistry: " + name);
    gcpp::MatPtr mat(name.c_str(), type, gcpp::ExtentsFromInfo(ti));
    mat.SetScale(1.0f);
    mat.AppendTo(toc);
    writer.Add(name, bytes.data(), bytes.size());
  };

  // Global tensors
  { std::vector<uint8_t> b; PackQ4Direct(sf, PFX + "embed_tokens", b); emit_mat("c_embedding", gcpp::Type::kQ4_0, b); }
  { std::vector<uint8_t> b; PackQ4Direct(sf, PFX + "embed_tokens_per_layer", b); emit_mat("ple_embeddings", gcpp::Type::kQ4_0, b); }
  { std::vector<uint8_t> b; PackQ4Direct(sf, PFX + "per_layer_model_projection", b); emit_mat("ple_model_proj", gcpp::Type::kQ4_0, b); }
  emit_mat("ple_proj_norm", gcpp::Type::kF32, PackF32NormOffset(sf, PFX + "per_layer_projection_norm.weight"));
  emit_mat("c_final_norm", gcpp::Type::kF32, PackF32NormOffset(sf, PFX + "norm.weight"));

  // Per-layer tensors
  for (size_t i = 0; i < cfg.num_layers; ++i) {
    const std::string sfx = "_" + std::to_string(i);
    const std::string lp = PFX + "layers." + std::to_string(i) + ".";
    const auto& lc = cfg.layer_configs[i];
    const bool is_shared = (lc.kv_share_layer_idx >= 0);

    // qkv_ein: [Q; K; V] on unshared layers; [Q] only on Neo shared layers!
    {
      std::vector<uint8_t> b;
      PackQ4Direct(sf, lp + "self_attn.q_proj", b);
      if (!is_shared) {
        PackQ4Direct(sf, lp + "self_attn.k_proj", b);
        PackQ4Direct(sf, lp + "self_attn.v_proj", b);
      } else if (preset == "e2b") {
        // Legacy E2B requires trailing zero K/V blocks
        size_t z_blks = (2 * lc.kv_heads * lc.qkv_dim * cfg.model_dim) / 32;
        size_t old = b.size();
        b.resize(old + z_blks * 18, 0);
        for (size_t zb = 0; zb < z_blks; ++zb) std::memset(b.data() + old + zb * 18 + 2, 0x88, 16);
      }
      emit_mat("qkv_ein" + sfx, gcpp::Type::kQ4_0, b);
    }

    { std::vector<uint8_t> b; PackAttEin(sf, lp + "self_attn.o_proj", lc.qkv_dim, b); emit_mat("att_ein" + sfx, gcpp::Type::kQ4_0, b); }
    {
      std::vector<uint8_t> b;
      PackQ4Direct(sf, lp + "mlp.gate_proj", b);
      PackQ4Direct(sf, lp + "mlp.up_proj", b);
      emit_mat("gating_ein" + sfx, gcpp::Type::kQ4_0, b);
    }
    { std::vector<uint8_t> b; PackQ4Direct(sf, lp + "mlp.down_proj", b); emit_mat("linear_w" + sfx, gcpp::Type::kQ4_0, b); }
    { std::vector<uint8_t> b; PackQ4Direct(sf, lp + "per_layer_input_gate", b); emit_mat("ple_gate" + sfx, gcpp::Type::kQ4_0, b); }
    { std::vector<uint8_t> b; PackQ4Direct(sf, lp + "per_layer_projection", b); emit_mat("ple_proj" + sfx, gcpp::Type::kQ4_0, b); }

    emit_mat("pre_att_ns" + sfx, gcpp::Type::kF32, PackF32NormOffset(sf, lp + "input_layernorm.weight"));
    emit_mat("post_att_ns" + sfx, gcpp::Type::kF32, PackF32NormOffset(sf, lp + "post_attention_layernorm.weight"));
    emit_mat("pre_ff_ns" + sfx, gcpp::Type::kF32, PackF32NormOffset(sf, lp + "pre_feedforward_layernorm.weight"));
    emit_mat("post_ff_ns" + sfx, gcpp::Type::kF32, PackF32NormOffset(sf, lp + "post_feedforward_layernorm.weight"));
    emit_mat("post_ple_ns" + sfx, gcpp::Type::kF32, PackF32NormOffset(sf, lp + "post_per_layer_input_norm.weight"));
    emit_mat("query_norm" + sfx, gcpp::Type::kF32, PackF32NormOffset(sf, lp + "self_attn.q_norm.weight"));
    if (!is_shared || preset == "e2b") {
      if (sf.Has(lp + "self_attn.k_norm.weight")) {
        emit_mat("key_norm" + sfx, gcpp::Type::kF32, PackF32NormOffset(sf, lp + "self_attn.k_norm.weight"));
      } else {
        std::vector<uint8_t> zeros(lc.qkv_dim * 4, 0);
        emit_mat("key_norm" + sfx, gcpp::Type::kF32, zeros);
      }
    }
    emit_mat("skip_scale" + sfx, gcpp::Type::kBF16, PackBF16Norm(sf, lp + "layer_scalar", false));
  }

  // Write config, tokenizer, toc, and finalize BlobStore V2
  const std::vector<uint32_t> scfg = cfg.Write();
  writer.Add("config", scfg.data(), scfg.size() * sizeof(uint32_t));
  writer.Add("tokenizer", tok_blob.data(), tok_blob.size());
  writer.Add("toc", toc.data(), toc.size() * sizeof(uint32_t));
  writer.Finalize();

  std::cout << "PACK_SBS_DONE " << out_sbs << " preset=" << preset << "\n";
  return 0;
}
