"""M14 option D: board-native low-memory on-grid LoRA-QAT (PyTorch, Jetson Orin Nano, CUDA 12.6).
Design: docs/Plan/m14/00_board_lowmem_design.md (option D, approved by Lex 2026-12-02 03:24 Asia/Taipei).
Port of M13 (docs/Plan/m13/tools/m13_train.py + docs/Plan/m8/tools/m8_qat_lora.py) with the memory plan:
  * frozen base = M8 g32 exact pack (MLX affine 4-bit, group 32, U32 little-nibble packing), never loaded whole:
    each decoder layer's tensors are pread() from the safetensors file and dequantized on the GPU only while that
    layer runs (forward) or is recomputed (backward, torch.utils.checkpoint non-reentrant, all 35 layers)
  * embed_tokens / embed_tokens_per_layer: only the rows of the current tokens are read (row gather)
  * tied lm_head: packed embed kept on GPU (U32+scales+biases, ~252MB), dequantized in vocab chunks of --vc rows;
    CE / KL and their gradients w.r.t. the final hidden are computed by hand per token chunk C (no autograd graph
    over [C, 262144] logits), then the layer stack is back-propagated with that gradient
  * teacher = precomputed last hidden from the Mac (MLX, M13 teacher path) streamed from disk
  * LoRA rank 8, scale 2.0 on the 205 M8 TARGETS (q/k/v/o/gate/up/down); STE on the official fixed grid d
  * optimizer = MLX-style AdamW (bias_correction False, wd 0), M13 schedule (warmup 15 linear 1e-7->lr, then cosine)
  * memory guard thread: abort (exit 3) if MemAvailable < --guard-mb
Author: Gemma4-QAT (GrokBot executor), 2026-12-02. No llama.cpp, no AI CLI."""
import argparse, json, math, os, struct, sys, threading, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--pack", default="models/m8-g32exact/model.safetensors")
ap.add_argument("--teacher", default="results/m14/teacher_microbench")
ap.add_argument("--mode", choices=["parity", "train"], default="train")
ap.add_argument("--steps", type=int, default=1); ap.add_argument("--rank", type=int, default=8); ap.add_argument("--scale", type=float, default=2.0)
ap.add_argument("--lr", type=float, default=4e-5); ap.add_argument("--warmup", type=int, default=15); ap.add_argument("--total", type=int, default=185)
ap.add_argument("--beta", type=float, default=1.0); ap.add_argument("--C", type=int, default=128); ap.add_argument("--vc", type=int, default=16384)
ap.add_argument("--guard-mb", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results/m14/run"); ap.add_argument("--save-lora", default="")
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
T0 = time.time(); DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H, NL, V, PLD, EPS, SOFTCAP = 1536, 35, 262144, 256, 1e-6, 30.0
LAYER_TYPES = ["full_attention" if (i % 5 == 4) else "sliding_attention" for i in range(NL)]
FIRST_SHARED = 15; PREV_KV = {j: (14 if LAYER_TYPES[j] == "full_attention" else 13) for j in range(FIRST_SHARED, NL)}
TARGETS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
PFX = "language_model.model."

# ---------------- memory guard / metrics ----------------
def meminfo():
    d = {}
    for l in open("/proc/meminfo"):
        k, v = l.split(":"); d[k] = int(v.split()[0]) // 1024
    return d
def proc_status():
    d = {}
    for l in open("/proc/self/status"):
        if l.startswith(("VmRSS", "VmHWM")): k, v = l.split(":"); d[k] = int(v.split()[0]) // 1024
    return d
M0 = meminfo(); MET = dict(avail_mb_start=M0["MemAvailable"], avail_mb_min=M0["MemAvailable"], swapfree_mb_start=M0["SwapFree"], swapfree_mb_min=M0["SwapFree"])
STOP = threading.Event()
def guard():
    while not STOP.is_set():
        m = meminfo(); MET["avail_mb_min"] = min(MET["avail_mb_min"], m["MemAvailable"]); MET["swapfree_mb_min"] = min(MET["swapfree_mb_min"], m["SwapFree"])
        if m["MemAvailable"] < a.guard_mb:
            print(f"GUARD ABORT MemAvailable {m['MemAvailable']}MB < {a.guard_mb}MB", flush=True); os._exit(3)
        time.sleep(0.2)
threading.Thread(target=guard, daemon=True).start()
def snap(tag):
    s = proc_status(); d = dict(tag=tag, t=round(time.time() - T0, 1), rss_mb=s["VmRSS"], hwm_mb=s["VmHWM"], avail_mb=meminfo()["MemAvailable"],
                                avail_min_mb=MET["avail_mb_min"])
    if DEV.type == "cuda":
        d.update(cuda_alloc_mb=torch.cuda.memory_allocated() // 2**20, cuda_maxalloc_mb=torch.cuda.max_memory_allocated() // 2**20,
                 cuda_maxres_mb=torch.cuda.max_memory_reserved() // 2**20)
    print("MEM " + json.dumps(d), flush=True); return d

# ---------------- packed safetensors reader (pread, no mmap of the whole file) ----------------
class Pack:
    def __init__(self, path):
        self.fd = os.open(path, os.O_RDONLY)
        n = struct.unpack("<Q", os.pread(self.fd, 8, 0))[0]
        self.h = json.loads(os.pread(self.fd, n, 8)); self.h.pop("__metadata__", None); self.base = 8 + n
    def _np(self, name, dt):
        return {"U32": np.int32, "BF16": np.int16, "F32": np.float32}[dt]
    def get(self, name):
        e = self.h[name]; s, t = e["data_offsets"]; buf = os.pread(self.fd, t - s, self.base + s)
        arr = np.frombuffer(buf, dtype=self._np(name, e["dtype"])).reshape(e["shape"]).copy()
        x = torch.from_numpy(arr)
        if e["dtype"] == "BF16": x = x.view(torch.bfloat16)
        return x.to(DEV)
    def rows(self, name, idx):
        e = self.h[name]; s, _ = e["data_offsets"]; shp = e["shape"]; dt = self._np(name, e["dtype"]); rb = int(np.prod(shp[1:])) * (2 if e["dtype"] == "BF16" else 4)
        out = np.empty((len(idx),) + tuple(shp[1:]), dtype=dt)
        for j, r in enumerate(idx):
            out[j] = np.frombuffer(os.pread(self.fd, rb, self.base + s + int(r) * rb), dtype=dt).reshape(shp[1:])
        x = torch.from_numpy(out)
        if e["dtype"] == "BF16": x = x.view(torch.bfloat16)
        return x.to(DEV)
P = Pack(a.pack)
SHIFTS = torch.arange(0, 32, 4, dtype=torch.int32, device=DEV)
def deq(wq, sc, bi):
    """MLX affine dequant: w = scale * q + bias per 32-group; q = nibble j of uint32 at bits 4j. fp32 math, bf16 out."""
    o = wq.shape[0]; q = ((wq.unsqueeze(-1) >> SHIFTS) & 15).reshape(o, -1, 32).float()
    return (q * sc.float().unsqueeze(-1) + bi.float().unsqueeze(-1)).reshape(o, -1).to(torch.bfloat16)
def load_q(name):  # name without .weight
    return deq(P.get(name + ".weight"), P.get(name + ".scales"), P.get(name + ".biases"))

# ---------------- LoRA params ----------------
torch.manual_seed(a.seed); LORA = {}
for i in range(NL):
    for t in TARGETS:
        k = f"{PFX}layers.{i}.{t}"
        if k + ".weight" not in P.h: continue
        o, i8 = P.h[k + ".weight"]["shape"]; ind = i8 * 8
        A = torch.empty(ind, a.rank, device=DEV).uniform_(-1 / math.sqrt(ind), 1 / math.sqrt(ind)).requires_grad_()
        B = torch.zeros(a.rank, o, device=DEV, requires_grad=True); LORA[f"model.layers.{i}.{t}"] = (A, B)
PARAMS = [p for ab in LORA.values() for p in ab]
NTRAIN = sum(p.numel() for p in PARAMS)
print(f"setup lora modules {len(LORA)} trainable {NTRAIN} device {DEV} torch {torch.__version__}", flush=True)

# ---------------- model pieces ----------------
def rms(x, w=None):
    xf = x.float(); y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    if w is not None: y = y * w.float()
    return y.to(x.dtype)
def rope_inv(lt):
    if lt == "sliding_attention":
        d = 256; return 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float32, device=DEV) / d))
    d = 512; rot = 128; inv = torch.zeros(d // 2, device=DEV)
    inv[: rot // 2] = 1.0 / (1e6 ** (torch.arange(0, rot, 2, dtype=torch.float32, device=DEV) / d)); return inv
ROPE = {}
def rope(x, lt):  # x [B, nh, L, D]
    L = x.shape[2]; key = (lt, L)
    if key not in ROPE:
        ang = torch.arange(L, dtype=torch.float32, device=DEV)[:, None] * rope_inv(lt)[None]; ROPE[key] = (ang.cos(), ang.sin())
    c, s = ROPE[key]; half = x.shape[-1] // 2; xf = x.float(); x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1).to(x.dtype)
TEACH = [False]
def qlinear(x, W, d, AB):
    """M8 QATLoRALinear: w = STE(q4_fixed(W + s(AB)^T, d)); teacher path = x @ W^T."""
    if TEACH[0] or AB is None: return x @ W.t()
    A, Bm = AB; wm = W.float() + a.scale * (A @ Bm).t()
    o, i = wm.shape; d32 = d.float().unsqueeze(-1); b = wm.reshape(o, i // 32, 32)
    q = (torch.clamp(torch.round(b / torch.where(d32 == 0, torch.ones_like(d32), d32)), -8, 7) * d32).reshape(o, i)
    w = (wm + (q - wm).detach()).to(torch.bfloat16).to(x.dtype)
    return x @ w.t()
def layer_fwd(i, h, pli, kv=None):
    """One Gemma4 decoder layer (mlx_lm gemma4_text.DecoderLayer). Loads + dequantizes its weights from the pack on every call."""
    p = f"{PFX}layers.{i}."; lt = LAYER_TYPES[i]; hd = 512 if lt == "full_attention" else 256
    g = lambda n: P.get(p + n)
    def lin(name, x):
        W = load_q(p + name); key = f"model.layers.{i}.{name}"
        return qlinear(x, W, P.get(p + name + ".scales"), LORA.get(key)) if key in LORA else x @ W.t()
    B_, L, _ = h.shape; res = h; x = rms(h, g("input_layernorm.weight"))
    q = rms(lin("self_attn.q_proj", x).view(B_, L, 8, hd), g("self_attn.q_norm.weight")).transpose(1, 2); q = rope(q, lt)
    if kv is None:
        k = rms(lin("self_attn.k_proj", x).view(B_, L, 1, hd), g("self_attn.k_norm.weight")).transpose(1, 2); k = rope(k, lt)
        v = rms(lin("self_attn.v_proj", x).view(B_, L, 1, hd)).transpose(1, 2)
    else: k, v = kv
    o = F.scaled_dot_product_attention(q, k.expand(-1, 8, -1, -1), v.expand(-1, 8, -1, -1), is_causal=True, scale=1.0)
    o = lin("self_attn.o_proj", o.transpose(1, 2).reshape(B_, L, -1))
    h = res + rms(o, g("post_attention_layernorm.weight")); res = h
    x = rms(h, g("pre_feedforward_layernorm.weight"))
    x = lin("mlp.down_proj", F.gelu(lin("mlp.gate_proj", x), approximate="tanh") * lin("mlp.up_proj", x))
    h = res + rms(x, g("post_feedforward_layernorm.weight")); res = h
    gt = F.gelu(h @ load_q(p + "per_layer_input_gate").t(), approximate="tanh") * pli
    gt = gt @ load_q(p + "per_layer_projection").t(); h = res + rms(gt, g("post_per_layer_input_norm.weight"))
    h = h * g("layer_scalar")
    return (h, k, v) if i in (13, 14) else (h,)
def embed(ids):  # ids: 1-D LongTensor (cpu) -> h0 [1,L,H] bf16, pli [1,L,35,256] bf16 (no grad)
    with torch.no_grad():
        idn = ids.tolist(); e = deq(P.rows(PFX + "embed_tokens.weight", idn), P.rows(PFX + "embed_tokens.scales", idn), P.rows(PFX + "embed_tokens.biases", idn))
        h0 = (e * (H ** 0.5)).unsqueeze(0)
        ple = deq(P.rows(PFX + "embed_tokens_per_layer.weight", idn), P.rows(PFX + "embed_tokens_per_layer.scales", idn), P.rows(PFX + "embed_tokens_per_layer.biases", idn))
        ple = (ple * (PLD ** 0.5)).view(1, -1, NL, PLD)
        pr = (h0 @ load_q(PFX + "per_layer_model_projection").t()) * (H ** -0.5)
        pr = rms(pr.view(1, -1, NL, PLD), P.get(PFX + "per_layer_projection_norm.weight"))
        pli = (pr + ple) * (2.0 ** -0.5)
    return h0, pli
def stack(h0, pli, ckpt=True, keep=()):
    h = h0; kvs = {}; dbg = {}
    for i in range(NL):
        kv = kvs.get(PREV_KV[i]) if i >= FIRST_SHARED else None
        fn = (lambda hh, pp, kk=None, vv=None, i=i: layer_fwd(i, hh, pp, None if kk is None else (kk, vv)))
        args = (h, pli[:, :, i, :]) + (kv if kv is not None else ())
        out = checkpoint(fn, *args, use_reentrant=False) if ckpt else fn(*args)
        h = out[0]
        if i in (13, 14): kvs[i] = (out[1], out[2])
        if i in keep: dbg[i] = h.detach()
    return rms(h, P.get(PFX + "norm.weight")), dbg

# ---------------- tied head, chunked, hand-written CE / KL gradients ----------------
EQ = (P.get(PFX + "embed_tokens.weight"), P.get(PFX + "embed_tokens.scales"), P.get(PFX + "embed_tokens.biases"))
def Wc(v0, v1): return deq(EQ[0][v0:v1], EQ[1][v0:v1], EQ[2][v0:v1])
def softcap_logits(hc):  # hc [C,H] bf16 -> fp32 [C,V] (bf16 matmul + bf16 softcap, as MLX head())
    out = torch.empty(hc.shape[0], V, device=DEV, dtype=torch.float32)
    for v0 in range(0, V, a.vc):
        lo = hc @ Wc(v0, v0 + a.vc).t(); out[:, v0:v0 + a.vc] = (torch.tanh(lo / SOFTCAP) * SOFTCAP).float()
    return out
def back_head(hc, g):  # g = dL/d(softcapped logits) fp32 [C,V] -> dL/dhc fp32 [C,H]
    gh = torch.zeros(hc.shape[0], H, device=DEV, dtype=torch.float32)
    for v0 in range(0, V, a.vc):
        W = Wc(v0, v0 + a.vc); ls = (torch.tanh((hc @ W.t()) / SOFTCAP) * SOFTCAP).float()
        gl = g[:, v0:v0 + a.vc] * (1 - (ls / SOFTCAP) ** 2); gh += (gl.to(torch.bfloat16) @ W).float()
    return gh
@torch.no_grad()
def sft_grad(hn, tgt, mask, denom):
    G = torch.zeros_like(hn, dtype=torch.float32); tot = 0.0; L = hn.shape[1]
    for i in range(0, L, a.C):
        hc = hn[0, i:i + a.C]; t = tgt[i:i + a.C]; m = mask[i:i + a.C]
        if m.sum() == 0: continue
        lg = softcap_logits(hc); lse = torch.logsumexp(lg, -1); tot += float(((lse - lg.gather(1, t[:, None])[:, 0]) * m).sum())
        lg.sub_(lse[:, None]).exp_(); lg[torch.arange(len(t), device=DEV), t] -= 1; lg.mul_((m / denom)[:, None])
        G[0, i:i + a.C] = back_head(hc, lg); del lg
    return tot / denom, G
@torch.no_grad()
def kl_grad(hn, ht, tgt):
    G = torch.zeros_like(hn, dtype=torch.float32); kl = 0.0; ce = 0.0; n = hn.shape[1]
    for i in range(0, n, a.C):
        hc = hn[0, i:i + a.C]; t = tgt[i:i + a.C]
        ls = softcap_logits(hc); ls.sub_(torch.logsumexp(ls, -1, keepdim=True))  # lps
        lt = softcap_logits(ht[i:i + a.C]); lt.sub_(torch.logsumexp(lt, -1, keepdim=True))  # lpt
        for v0 in range(0, V, a.vc):
            s, u = ls[:, v0:v0 + a.vc], lt[:, v0:v0 + a.vc]; kl += float((u.exp() * (u - s)).sum())
        ce += float(-ls.gather(1, t[:, None]).sum())
        ls.exp_(); lt.exp_(); ls.sub_(lt); ls.mul_(a.beta / n); del lt  # d(beta*KL/n)/d ls = beta/n * (ps - pt)
        G[0, i:i + a.C] = back_head(hc, ls); del ls
    return a.beta * kl / n, ce / n, G

# ---------------- data ----------------
from safetensors.torch import load_file
TD = load_file(a.teacher + ".safetensors"); TMETA = json.load(open(a.teacher + ".json"))
def lr_at(step):
    if step < a.warmup: return 1e-7 + (a.lr - 1e-7) * step / a.warmup
    s = min(step - a.warmup, a.total - a.warmup); return a.lr * 0.1 + 0.5 * (a.lr - a.lr * 0.1) * (1 + math.cos(math.pi * s / (a.total - a.warmup)))
snap("setup")

if a.mode == "parity":
    with torch.no_grad():
        ids = TD["gen0_ids"].long(); x = ids[:-1]; h0, pli = embed(x); res = dict(teacher={}, student={})
        def cmp(u, ref):
            u = u.float().cpu().reshape(-1); r = ref.float().reshape(-1)
            return dict(max_abs=float((u - r).abs().max()), rel_l2=float((u - r).norm() / r.norm()), cos=float(F.cosine_similarity(u, r, 0)))
        res["h0"] = cmp(h0[0], TD["dbg_h0"]); res["pli"] = cmp(pli[0], TD["dbg_pli"])
        for mode in ("teacher", "student"):
            TEACH[0] = mode == "teacher"; t1 = time.time(); hn, dbg = stack(h0, pli, ckpt=False, keep=(0, 4, 14, 15, 34))
            for li, hv in dbg.items(): res[mode][f"h_after{li}"] = cmp(hv[0], TD[f"dbg_h_after{li}"])
            res[mode]["final_vs_mac_ht"] = cmp(hn[0], TD["gen0_ht"]); n = hn.shape[1]; tgt = ids[1:].to(DEV); ce = 0.0
            for i in range(0, n, a.C):
                lg = softcap_logits(hn[0, i:i + a.C]); ce += float((torch.logsumexp(lg, -1) - lg.gather(1, tgt[i:i + a.C, None])[:, 0]).sum()); del lg
            res[mode]["gen0_ce"] = ce / n; res[mode]["mac_gen0_ce"] = TMETA["gen"][0]["ce_mean"]; res[mode]["fwd_s"] = round(time.time() - t1, 1)
            snap(f"parity_{mode}")
        TEACH[0] = False
    STOP.set(); res["mem"] = snap("end"); res["met"] = MET; print("PARITY " + json.dumps(res, indent=1)); json.dump(res, open(a.out + ".json", "w"), indent=1); sys.exit(0)

# ---------------- train (microbench) ----------------
STATE = {id(p): (torch.zeros_like(p), torch.zeros_like(p)) for p in PARAMS}
def adam_step(lr, b1=0.9, b2=0.999, eps=1e-8):  # mlx.optimizers.AdamW defaults: bias_correction=False, weight_decay here 0.0
    with torch.no_grad():
        for p in PARAMS:
            if p.grad is None: continue
            m, v = STATE[id(p)]; m.mul_(b1).add_(p.grad, alpha=1 - b1); v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
            p.sub_(lr * m / (v.sqrt() + eps)); p.grad = None
log = []
for step in range(a.steps):
    ts = time.time(); k = step % TMETA["n"]; rec = dict(step=step + 1)
    if DEV.type == "cuda": torch.cuda.reset_peak_memory_stats()
    # SFT (batch 1)
    ids = TD[f"sft{k}_ids"].long(); m = TD[f"sft{k}_mask"].to(DEV)[:-1]; x = ids[:-1]; tgt = ids[1:].to(DEV); denom = float(m.sum())
    t1 = time.time(); h0, pli = embed(x); hn, _ = stack(h0, pli); rec["sft_fwd_s"] = round(time.time() - t1, 2)
    t1 = time.time(); l_sft, G = sft_grad(hn.detach(), tgt, m, denom); rec["sft_head_s"] = round(time.time() - t1, 2)
    t1 = time.time(); hn.backward(G.to(hn.dtype)); rec["sft_bwd_s"] = round(time.time() - t1, 2); del hn, G, h0, pli
    rec["mem_after_sft"] = snap(f"step{step + 1}_sft")
    # KL on general text vs precomputed Mac teacher hidden
    ids = TD[f"gen{k}_ids"].long(); x = ids[:-1]; tgt = ids[1:].to(DEV); ht = TD[f"gen{k}_ht"].to(DEV)
    t1 = time.time(); h0, pli = embed(x); hn, _ = stack(h0, pli); rec["kl_fwd_s"] = round(time.time() - t1, 2)
    t1 = time.time(); l_kl, gce, G = kl_grad(hn.detach(), ht, tgt); rec["kl_head_s"] = round(time.time() - t1, 2)
    t1 = time.time(); hn.backward(G.to(hn.dtype)); rec["kl_bwd_s"] = round(time.time() - t1, 2); del hn, G, h0, pli
    gn = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in PARAMS if p.grad is not None))
    lr = lr_at(step); adam_step(lr)
    if DEV.type == "cuda": torch.cuda.synchronize()
    rec.update(sft=l_sft, sft_ntok=int(denom), sft_len=len(ids), kl=l_kl, gen_ce=gce, grad_norm=gn, lr=lr, s_step=round(time.time() - ts, 2),
               mac_ref_sft_ce=TMETA["sft"][k]["ce_mean"], mac_ref_gen_ce=TMETA["gen"][k]["ce_mean"])
    rec["mem"] = snap(f"step{step + 1}_end"); log.append(rec)
    print("STEP " + json.dumps({kk: vv for kk, vv in rec.items() if not kk.startswith("mem")}), flush=True)
if a.save_lora:
    from safetensors.torch import save_file
    os.makedirs(os.path.dirname(a.save_lora), exist_ok=True)
    save_file({f"{n}.{s}": t.detach().cpu().contiguous() for n, (A, B) in LORA.items() for s, t in (("lora_a", A), ("lora_b", B))}, a.save_lora)
STOP.set(); summ = dict(args=vars(a), trainable=NTRAIN, steps=log, met=MET, final=snap("end"), wall_s=round(time.time() - T0, 1))
json.dump(summ, open(a.out + ".json", "w"), indent=1); print("DONE " + json.dumps(dict(wall_s=summ["wall_s"], met=MET)), flush=True)
