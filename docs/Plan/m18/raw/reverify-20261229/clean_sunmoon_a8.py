#!/usr/bin/env python3
import json, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path("~/Documents/AI/gemma4-qat")
OUT = ROOT / "out/neo/reverify-20261229"
BIN = ROOT / "native/bin/mac/gemma_neo"
WEIGHTS = ROOT / "out/canonical/gemma4-e2b-qat-clean-q4emb.sbs"
PACK = ROOT / "out/canonical/clean-qat-g32exact"
PORT = 18971
PROMPTS = ["日月潭位於哪個縣？", "日月潭位於哪一個縣？"]

def busy():
    r = subprocess.run(["pgrep", "-f", "bin/mac/gemma_neo|g4qat.engines"], capture_output=True, text=True)
    return r.returncode == 0

if busy():
    sys.exit("other job running")

log = open(OUT / "srv_clean_sunmoon.log", "w")
proc = subprocess.Popen(
    [str(BIN), "--weights", str(WEIGHTS), "--serve", f"127.0.0.1:{PORT}",
     "--threads", "2", "--context", "2048", "--prefill", "32", "--output", "256"],
    stdout=log, stderr=subprocess.STDOUT,
)
cpp = []
try:
    ok = False
    for _ in range(300):
        if proc.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/health", timeout=2).read()
            ok = True
            break
        except Exception:
            time.sleep(0.2)
    if not ok:
        raise RuntimeError("server not healthy")
    for q in PROMPTS:
        body = {
            "model": "gemma4-neo",
            "messages": [{"role": "user", "content": q}],
            "temperature": 0.0,
            "max_tokens": 64,
            "stream": False,
            "x_gemma": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as h:
            resp = json.loads(h.read())
        ans = resp["choices"][0]["message"]["content"]
        cpp.append({"q": q, "a": ans})
        print("cpp", json.dumps({"q": q, "a": ans}, ensure_ascii=False), flush=True)
finally:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
    log.close()

sys.path.insert(0, str(ROOT / "src"))
from transformers import AutoTokenizer
from g4qat.engines.mlx_native.model import Gemma4NeoModel

tok = AutoTokenizer.from_pretrained(str(PACK))
mlx_rows = []
for a8 in (False, True):
    m = Gemma4NeoModel.from_pack(str(PACK), a8_ste=a8)
    for q in PROMPTS:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": q}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            enable_thinking=False,
        )["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        out = m.generate_greedy(ids, max_new_tokens=64)
        ans = tok.decode(out)
        mlx_rows.append({"a8_ste": a8, "q": q, "a": ans, "n_prompt": len(ids)})
        print("mlx", json.dumps({"a8_ste": a8, "q": q, "a": ans}, ensure_ascii=False), flush=True)
    del m

res = {"cpp": cpp, "mlx": mlx_rows, "mlx_lm_loaded": any(k == "mlx_lm" or k.startswith("mlx_lm.") for k in sys.modules)}
(OUT / "clean_sunmoon_a8.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print("mlx_lm_loaded", res["mlx_lm_loaded"])
