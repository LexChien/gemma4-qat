
import json, math, time, subprocess, sys
import mlx.core as mx, mlx.nn as nn
from g4qat.engines.mlx_native.model import Gemma4NeoModel

if subprocess.run(["pgrep", "-f", "bin/mac/gemma_neo|g4qat.engines"], capture_output=True).returncode == 0:
    sys.exit("other job running")

d = json.load(open("docs/Plan/m0/raw/eval_tokens.json"))
bos = d["bos_id"]
W = {k: [[bos] + d[k][i*511:(i+1)*511] for i in range(12)] for k in ("wikitext", "zh_tw")}
res = {"bos": bos, "windows": 12, "ctx": 512, "a8_ste": False,
       "method": "out/neo/verify-m16-20261226/ppl_bos.py"}
for label, p in [("clean", "out/canonical/clean-qat-g32exact"),
                 ("neo_a_m16_1_e1", "out/neo/neo-a-2.28g-qatv2-e1")]:
    t0 = time.time()
    m = Gemma4NeoModel.from_pack(p, a8_ste=False)
    res[label] = {}
    for k, seqs in W.items():
        tot = 0.0
        n = 0
        for s in seqs:
            x = mx.array([s], dtype=mx.int32)
            h, _ = m.forward_hidden(x[:, :-1], None)
            tgt = x[:, 1:]
            for i in range(0, h.shape[1], 128):
                v = nn.losses.cross_entropy(m.head_logits(h[:, i:i+128]), tgt[:, i:i+128]).sum()
                mx.eval(v)
                tot += v.item()
            n += h.shape[1]
            mx.clear_cache()
        res[label][k] = [round(math.exp(tot / n), 3), n]
    print(label, res[label], round(time.time() - t0, 1), flush=True)
    del m
    mx.clear_cache()
json.dump(res, open("out/neo/reverify-20261229/ppl_bos.json", "w"), indent=1)
print(json.dumps(res, ensure_ascii=False))
