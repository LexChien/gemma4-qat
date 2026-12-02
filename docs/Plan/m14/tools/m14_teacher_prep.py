"""M14 option D, Mac side (MLX, read-only use of M8/M13 code and weights).
Precompute, for the board microbench only, exactly what M13 m13_train.py computes on the Mac:
  * teacher last hidden ht = TM.model(xg[:, :-1]) with the deployed-dense base (LoRA bypassed == no LoRA), GEN[step % 800], gen_len 384
  * reference SFT CE (sum over masked targets / n_mask) and general CE for the base model, for parity checks on the board
  * intermediates for GEN[0] (embed*scale, per-layer inputs, h after layers 0/14/34) to validate the PyTorch port layer by layer
Sample choice mirrors m13_train.batch_at with --batch 1 --seed 0 (epoch 0 order = random.Random(0).shuffle), SFT ids truncated to --seq.
Usage (from ~/Documents/AI/gemma4-qat): .venv-m0/bin/python board-lab/tools/m14/m14_teacher_prep.py --n 5 --seq 384
Author: Gemma4-QAT (GrokBot executor), 2026-12-02."""
import argparse, json, random, sys, time
import mlx.core as mx, mlx.nn as nn
sys.path.insert(0, "docs/Plan/m8/tools")
from m8_qat_lora import load_pack, load_deployed_dense
from mlx_lm import load
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=5); ap.add_argument("--seq", type=int, default=384)
ap.add_argument("--out", default="board-lab/results/m14/teacher_microbench")
ap.add_argument("--gen-only", type=int, default=0, help="if >0: only teacher hidden for GEN[0..N-1] (no SFT refs, no debug tensors)")
a = ap.parse_args()
t0 = time.time()
train = [json.loads(l) for l in open("out/m13/work/ft/train.jsonl")]
GEN = [json.loads(l)["ids"][:a.seq] for l in open("docs/Plan/m9/raw/general.jsonl")]
order = list(range(len(train))); random.Random(0).shuffle(order)
sft = []
for i in order:
    e = train[i]; ids = e["ids"][:a.seq]; m = [0.0] * len(ids)
    for t in range(e["n_prompt"] - 1, len(ids) - 1): m[t] = 1.0
    if sum(m) == 0: continue
    sft.append(dict(idx=i, ids=ids, mask=m, n_prompt=e["n_prompt"], n_target_full=e["n_target"], n_mask=int(sum(m)), len_full=len(e["ids"])))
    if len(sft) == a.n: break
model, tok = load("out/m5/qat-text-hf"); P = load_pack("out/m8/mlx-m8-g32exact"); nd = load_deployed_dense(model, P); del P
TM = getattr(model, "language_model", model); M = TM.model
def head(h):
    lo = M.embed_tokens.as_linear(h)
    lo = mx.tanh(lo / TM.final_logit_softcapping) * TM.final_logit_softcapping
    return lo.astype(mx.float32)
def ce_sum(h, tgt, mm, C=128):
    tot = mx.array(0.0, mx.float32)
    for i in range(0, h.shape[1], C):
        tot = tot + (nn.losses.cross_entropy(head(h[:, i:i + C]), tgt[:, i:i + C]) * mm[:, i:i + C]).sum()
    return tot
out = {}; meta = dict(n=a.n, seq=a.seq, deployed_dense=nd, sft=[], gen=[], time=time.strftime("%F %T"))
for k in range(a.gen_only or a.n):
    xg = mx.array([GEN[k]]); ht = M(xg[:, :-1]); mx.eval(ht)
    out[f"gen{k}_ht"] = ht[0].astype(mx.bfloat16); out[f"gen{k}_ids"] = xg[0].astype(mx.int32)
    n = xg.shape[1] - 1; ce = ce_sum(ht, xg[:, 1:], mx.ones((1, n))); mx.eval(ce)
    meta["gen"].append(dict(k=k, len=int(xg.shape[1]), ce_mean=float(ce.item()) / n))
for k, s in enumerate([] if a.gen_only else sft):
    x = mx.array([s["ids"]]); m = mx.array([s["mask"]]); h = M(x[:, :-1]); ce = ce_sum(h, x[:, 1:], m[:, :-1]); mx.eval(ce)
    out[f"sft{k}_ids"] = x[0].astype(mx.int32); out[f"sft{k}_mask"] = m[0].astype(mx.float32)
    meta["sft"].append(dict(k=k, train_idx=s["idx"], len=len(s["ids"]), len_full=s["len_full"], n_prompt=s["n_prompt"],
                            n_mask=s["n_mask"], n_target_full=s["n_target_full"], ce_sum=float(ce.item()), ce_mean=float(ce.item()) / s["n_mask"]))
if a.gen_only:
    mx.eval(out); mx.save_safetensors(a.out + ".safetensors", out); meta["gen_only"] = a.gen_only
    meta["elapsed_s"] = round(time.time() - t0, 1); meta["peak_gb"] = mx.get_peak_memory() / 1e9
    json.dump(meta, open(a.out + ".json", "w"), indent=1); print(json.dumps(dict(gen_only=a.gen_only, elapsed=meta["elapsed_s"], peak=meta["peak_gb"], ce0=meta["gen"][0]))); sys.exit(0)
# layer intermediates for GEN[0] (replicates Gemma4TextModel.__call__)
x = mx.array([GEN[0]])[:, :-1]; emb = M.embed_tokens(x); h = emb * M.embed_scale
pli = M._project_per_layer_inputs(h, M._get_per_layer_inputs(x, emb))
out["dbg_h0"] = h[0].astype(mx.bfloat16); out["dbg_pli"] = pli[0].astype(mx.bfloat16)
masks = M._make_masks(h, [None] * len(M.layers)); inter = [(None, None)] * len(M.layers)
for idx, layer in enumerate(M.layers):
    kvs, off = inter[M.previous_kvs[idx]]
    h, kvs, off = layer(h, masks[idx], None, per_layer_input=pli[:, :, idx, :], shared_kv=kvs, offset=off); inter[idx] = (kvs, off)
    if idx in (0, 4, 14, 15, 34): out[f"dbg_h_after{idx}"] = h[0].astype(mx.bfloat16)
out["dbg_final"] = M.norm(h)[0].astype(mx.bfloat16)
mx.eval(out); mx.save_safetensors(a.out + ".safetensors", out)
meta["elapsed_s"] = round(time.time() - t0, 1); meta["peak_gb"] = mx.get_peak_memory() / 1e9
json.dump(meta, open(a.out + ".json", "w"), indent=1); print(json.dumps(meta, indent=1))
