"""M14 option D v2 (M13-style 4 SFT + 1 KL per step, full-length SFT, resumable). Derived from m14_optd_train.py (v1, microbench).
M14 option D: board-native low-memory on-grid LoRA-QAT (PyTorch, Jetson Orin Nano, CUDA 12.6).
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
ap.add_argument("--teacher", default="results/m14/teacher_gen185")
ap.add_argument("--data", default="results/m14/data"); ap.add_argument("--sft-batch", type=int, default=4); ap.add_argument("--sft-seq", type=int, default=0, help="0 = no truncation (M13)")
ap.add_argument("--gen-len", type=int, default=384); ap.add_argument("--ckpt", default="ckpt/m14_run"); ap.add_argument("--save-every", type=int, default=25)
ap.add_argument("--eval-every", type=int, default=0); ap.add_argument("--status", default=""); ap.add_argument("--probe-longest", type=int, default=0)
ap.add_argument("--steps", type=int, default=185); ap.add_argument("--rank", type=int, default=8); ap.add_argument("--scale", type=float, default=2.0)
ap.add_argument("--lr", type=float, default=4e-5); ap.add_argument("--warmup", type=int, default=15); ap.add_argument("--total", type=int, default=185)
ap.add_argument("--beta", type=float, default=1.0); ap.add_argument("--C", type=int, default=128); ap.add_argument("--vc", type=int, default=16384)
ap.add_argument("--guard-mb", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results/m14/run")
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
T0 = time.time(); DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H, NL, V, PLD, EPS, SOFTCAP = 1536, 35, 262144, 256, 1e-6, 30.0
SLIDING = 512  # config sliding_window; v1 used plain causal (exact only for L <= 512, true for the 384-token microbench)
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
        e = self.h[name]; s, t = e["data_offsets"]; arr = np.empty(e["shape"], dtype=self._np(name, e["dtype"]))
        assert os.preadv(self.fd, [memoryview(arr).cast("B")], self.base + s) == t - s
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
ROPE = {}; ROPE_MAX = 1024  # one table per layer type for positions 0..1023, sliced per call (v2a cached one table per (type, L): grew every step)
def rope(x, lt):  # x [B, nh, L, D]
    L = x.shape[2]; assert L <= ROPE_MAX, L
    if lt not in ROPE:
        ang = torch.arange(ROPE_MAX, dtype=torch.float32, device=DEV)[:, None] * rope_inv(lt)[None]; ROPE[lt] = (ang.cos(), ang.sin())
    c, s = ROPE[lt][0][:L], ROPE[lt][1][:L]; half = x.shape[-1] // 2; xf = x.float(); x1, x2 = xf[..., :half], xf[..., half:]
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
    if lt == "sliding_attention" and L > SLIDING:  # mlx_lm create_causal_mask(N, window_size=512): allow 0 <= i - j < 512
        ii = torch.arange(L, device=DEV); dd = ii[:, None] - ii[None, :]
        o = F.scaled_dot_product_attention(q, k.expand(-1, 8, -1, -1), v.expand(-1, 8, -1, -1), attn_mask=(dd >= 0) & (dd < SLIDING), scale=1.0)
    else:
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

# ---------------- data (M13 m13_train.py batch_at / collate semantics) ----------------
import glob, random
from safetensors import safe_open
from safetensors.torch import save_file, load_file
TRAIN = [json.loads(l) for l in open(a.data + "/train.jsonl")]; VALID = [json.loads(l) for l in open(a.data + "/valid.jsonl")]
TF = safe_open(a.teacher + ".safetensors", framework="pt", device="cpu"); TMETA = json.load(open(a.teacher + ".json")); NGEN = len(TMETA["gen"])
SPE = math.ceil(len(TRAIN) / a.sft_batch)
def batch_at(step):
    ep, k = divmod(step, SPE); order = list(range(len(TRAIN))); random.Random(a.seed * 1000 + ep).shuffle(order)
    return [TRAIN[i] for i in order[k * a.sft_batch:(k + 1) * a.sft_batch]] or [TRAIN[order[0]]]
def ex_tensors(e):
    ids = e["ids"][:a.sft_seq] if a.sft_seq else e["ids"]; m = [0.0] * len(ids)
    for t in range(e["n_prompt"] - 1, len(ids) - 1): m[t] = 1.0
    return torch.tensor(ids, dtype=torch.long), torch.tensor(m, dtype=torch.float32)
def lr_at(step):
    if step < a.warmup: return 1e-7 + (a.lr - 1e-7) * step / a.warmup
    s = min(step - a.warmup, a.total - a.warmup); return a.lr * 0.1 + 0.5 * (a.lr - a.lr * 0.1) * (1 + math.cos(math.pi * s / (a.total - a.warmup)))
def mark(msg): print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)
def sft_one(e, denom):
    ids, m = ex_tensors(e); m = m.to(DEV)[:-1]
    if float(m.sum()) == 0: return 0.0, 0.0
    t1 = time.time(); h0, pli = embed(ids[:-1]); hn, _ = stack(h0, pli)
    l, G = sft_grad(hn.detach(), ids[1:].to(DEV), m, denom); hn.backward(G.to(hn.dtype)); del hn, G, h0, pli
    return l, time.time() - t1
@torch.no_grad()
def evaluate():
    tot = n = 0.0
    for e in VALID:
        ids, m = ex_tensors(e); m = m.to(DEV)[:-1]; h0, pli = embed(ids[:-1]); hn, _ = stack(h0, pli, ckpt=False); tgt = ids[1:].to(DEV)
        for i in range(0, hn.shape[1], a.C):
            mm = m[i:i + a.C]
            if mm.sum() == 0: continue
            lg = softcap_logits(hn[0, i:i + a.C]); tot += float(((torch.logsumexp(lg, -1) - lg.gather(1, tgt[i:i + a.C, None])[:, 0]) * mm).sum()); n += float(mm.sum()); del lg
    return tot / n
snap("setup")

# ---------------- optimizer (MLX AdamW defaults) + checkpoints ----------------
STATE = {n: [torch.zeros_like(p) for p in ab for _ in (0, 1)] for n, ab in LORA.items()}  # [mA, vA, mB, vB]
def adam_step(lr, b1=0.9, b2=0.999, eps=1e-8):
    with torch.no_grad():
        for n, (A, B) in LORA.items():
            for j, p in enumerate((A, B)):
                if p.grad is None: continue
                m, v = STATE[n][2 * j], STATE[n][2 * j + 1]; m.mul_(b1).add_(p.grad, alpha=1 - b1); v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                p.sub_(lr * m / (v.sqrt() + eps)); p.grad = None
def save(step):
    os.makedirs(a.ckpt, exist_ok=True); tag = f"{a.ckpt}/step_{step:06d}"
    save_file({f"{n}.{s}": t.detach().cpu().contiguous() for n, (A, B) in LORA.items() for s, t in (("lora_a", A), ("lora_b", B))}, tag + "_lora.safetensors")
    save_file({f"{n}.{s}": t.cpu().contiguous() for n, st in STATE.items() for s, t in zip(("lora_a.m", "lora_a.v", "lora_b.m", "lora_b.v"), st)}, tag + "_opt.safetensors")
    json.dump(dict(step=step, total=a.steps, rank=a.rank, scale=a.scale, lr=a.lr, beta=a.beta, time=time.strftime("%F %T")), open(tag + ".json", "w"))
    mark(f"saved {tag}")
start = 0; ck = sorted(glob.glob(f"{a.ckpt}/step_*.json"))
if ck:
    meta = json.load(open(ck[-1])); start = meta["step"]; tag = ck[-1][:-5]; L = load_file(tag + "_lora.safetensors"); O = load_file(tag + "_opt.safetensors")
    with torch.no_grad():
        for n, (A, B) in LORA.items():
            A.copy_(L[n + ".lora_a"]); B.copy_(L[n + ".lora_b"])
            for j, s in enumerate(("lora_a.m", "lora_a.v", "lora_b.m", "lora_b.v")): STATE[n][j].copy_(O[f"{n}.{s}"])
    print(f"RESUME from step {start} ({tag})", flush=True)
print(f"setup train {len(TRAIN)} valid {len(VALID)} gen {NGEN} steps/epoch {SPE} steps {a.steps} sft_batch {a.sft_batch} sft_seq {a.sft_seq or 'full'} gen_len {a.gen_len}", flush=True)
LOGF = open(a.out + ".steps.jsonl", "a"); hist = []
def status(step, rec):
    if not a.status: return
    done = step; pct = 100 * done / a.steps; bar = "#" * int(pct // 5) + "-" * (20 - int(pct // 5))
    sp = [r["s_step"] for r in hist[-10:]]; avg = sum(sp) / len(sp) if sp else 0; eta = time.time() + avg * (a.steps - done)
    open(a.status, "w").write(f"# M14 option D run STATUS\n\n- updated: {time.strftime('%F %H:%M:%S')} Asia/Taipei\n- author: Gemma4-QAT (GrokBot executor)\n"
        f"- run: {a.out}\n\nprogress `[{bar}] {pct:.1f}%` step {done}/{a.steps}\n\n- avg s/step (last 10): {avg:.1f}\n- ETA: {time.strftime('%F %H:%M', time.localtime(eta))} Asia/Taipei\n"
        f"- last: sft {rec.get('sft', 0):.4f} kl {rec.get('kl', 0):.4f} gen_ce {rec.get('gen_ce', 0):.3f} lr {rec.get('lr', 0):.2e}\n"
        f"- mem: rss {rec['rss_mb']}MB hwm {rec['hwm_mb']}MB cuda_res {rec['cuda_res_mb']}MB avail_min {MET['avail_mb_min']}MB swapfree_min {MET['swapfree_mb_min']}MB\n")
if a.probe_longest:
    e = max(TRAIN, key=lambda e: len(e["ids"])); mark(f"probe longest len {len(e['ids'])}"); t1 = time.time()
    if DEV.type == "cuda": torch.cuda.reset_peak_memory_stats()
    l, _ = sft_one(e, float(e["n_target"]))
    for p in PARAMS: p.grad = None
    s = snap("probe_longest"); print("PROBE " + json.dumps(dict(len=len(e["ids"]), n_target=e["n_target"], sft=l, s=round(time.time() - t1, 1), **s)), flush=True)
if a.eval_every and start == 0:
    t1 = time.time(); v = evaluate(); print(f"step 0 val {v:.4f} ({time.time() - t1:.0f}s)", flush=True); LOGF.write(json.dumps(dict(step=0, val=v)) + "\n"); LOGF.flush()
for step in range(start, a.steps):
    ts = time.time(); rec = dict(step=step + 1); mark(f"step {step + 1} begin")
    if DEV.type == "cuda": torch.cuda.reset_peak_memory_stats()
    exs = batch_at(step); denom = float(sum(float(ex_tensors(e)[1][:-1].sum()) for e in exs)); l_sft = 0.0; sft_s = []
    for e in exs:
        if denom == 0: break
        l, s = sft_one(e, denom); l_sft += l; sft_s.append(round(s, 1))
    k = step % NGEN; ids = TF.get_tensor(f"gen{k}_ids").long()[:a.gen_len]; ht = TF.get_tensor(f"gen{k}_ht").to(DEV)
    t1 = time.time(); h0, pli = embed(ids[:-1]); hn, _ = stack(h0, pli); l_kl, gce, G = kl_grad(hn.detach(), ht, ids[1:].to(DEV)); hn.backward(G.to(hn.dtype)); del hn, G, h0, pli, ht
    kl_s = time.time() - t1
    gn = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in PARAMS if p.grad is not None))
    lr = lr_at(step); adam_step(lr)
    if DEV.type == "cuda": torch.cuda.synchronize()
    ps = proc_status(); mi = meminfo()
    rec.update(sft=l_sft, kl=l_kl, gen_ce=gce, grad_norm=gn, lr=lr, s_step=round(time.time() - ts, 2), sft_s=sft_s, kl_s=round(kl_s, 1),
               sft_lens=[len(e["ids"]) for e in exs], sft_ntok=int(denom), rss_mb=ps["VmRSS"], hwm_mb=ps["VmHWM"], avail_mb=mi["MemAvailable"],
               swapfree_mb=mi["SwapFree"], avail_min_mb=MET["avail_mb_min"],
               cuda_res_mb=torch.cuda.memory_reserved() // 2**20 if DEV.type == "cuda" else 0,
               cuda_maxalloc_step_mb=torch.cuda.max_memory_allocated() // 2**20 if DEV.type == "cuda" else 0,
               cuda_alloc_end_mb=torch.cuda.memory_allocated() // 2**20 if DEV.type == "cuda" else 0,
               alloc_retries=torch.cuda.memory_stats().get("num_alloc_retries", 0) if DEV.type == "cuda" else 0,
               cuda_ooms=torch.cuda.memory_stats().get("num_ooms", 0) if DEV.type == "cuda" else 0)
    hist.append(rec); LOGF.write(json.dumps(rec) + "\n"); LOGF.flush(); print("STEP " + json.dumps(rec), flush=True); status(step + 1, rec)
    gs = step + 1
    if gs % a.save_every == 0 or gs == a.steps: save(gs)
    if a.eval_every and (gs % a.eval_every == 0 or gs == a.steps):
        t1 = time.time(); v = evaluate(); print(f"step {gs} val {v:.4f} ({time.time() - t1:.0f}s)", flush=True); LOGF.write(json.dumps(dict(step=gs, val=v)) + "\n"); LOGF.flush()
STOP.set(); summ = dict(args=vars(a), trainable=NTRAIN, start=start, met=MET, final=snap("end"), wall_s=round(time.time() - T0, 1))
json.dump(summ, open(a.out + ".json", "w"), indent=1); print("DONE " + json.dumps(dict(wall_s=summ["wall_s"], met=MET)), flush=True)
