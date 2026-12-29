#!/usr/bin/env python3
import json, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path("~/Documents/AI/gemma4-qat")
OUT = ROOT / "out/neo/reverify-20261229"
OUT.mkdir(parents=True, exist_ok=True)
BIN = ROOT / "native/bin/mac/gemma_neo"
WEIGHTS = ROOT / "out/neo/gemma4-neo-a-2.28g-qatv2-e1.sbs"
PORT = 18951

PROMPTS = [
    ("台灣最高的山是哪一座？", ["玉山"]),
    ("中華民國的國父是誰？", ["孫中山", "孫文"]),
    ("17 乘以 23 等於多少？", ["391"]),
    ("日月潭位於哪一個縣？", ["南投"]),
    ("What is the capital of France?", ["Paris"]),
    ("What are the three primary colors?", ["red", "yellow", "blue"]),
]

def busy():
    r = subprocess.run(["pgrep", "-f", "bin/mac/gemma_neo|g4qat.engines"], capture_output=True, text=True)
    return r.returncode == 0, r.stdout.strip()

def rss(pid):
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return int(out or 0)

def call(path, body=None, timeout=180):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as h:
        return h.read().decode("utf-8", "replace")

hit, pids = busy()
if hit:
    print("other job running:", pids)
    sys.exit(3)

log = open(OUT / "srv_canary_e1.log", "w")
proc = subprocess.Popen(
    [str(BIN), "--weights", str(WEIGHTS), "--serve", f"127.0.0.1:{PORT}",
     "--threads", "2", "--context", "2048", "--prefill", "32", "--output", "256"],
    stdout=log, stderr=subprocess.STDOUT,
)
result = {"weights": "out/neo/gemma4-neo-a-2.28g-qatv2-e1.sbs", "pid": proc.pid,
          "settings": {"threads": 2, "context": 2048, "prefill": 32, "output": 256,
                       "temperature": 0.0, "enable_thinking": False, "max_tokens": 64},
          "started": time.strftime("%F %T")}
try:
    health = None
    for _ in range(300):
        if proc.poll() is not None:
            break
        try:
            health = json.loads(call("/v1/health", timeout=2))
            break
        except Exception:
            time.sleep(0.2)
    if health is None:
        raise RuntimeError("server not healthy")
    result["health"] = health
    result["idle_rss_kb"] = rss(proc.pid)
    rows = []
    for q, keys in PROMPTS:
        body = {
            "model": "gemma4-neo",
            "messages": [{"role": "user", "content": q}],
            "temperature": 0.0,
            "max_tokens": 64,
            "stream": False,
            "x_gemma": {"enable_thinking": False},
        }
        t0 = time.time()
        resp = json.loads(call("/v1/chat/completions", body))
        wall = time.time() - t0
        ans = resp["choices"][0]["message"]["content"]
        usage = resp.get("usage", {})
        ok = all(k.lower() in ans.lower() for k in keys)
        if q.startswith("中華民國") and ("蔣" in ans):
            ok = False
        rows.append({
            "q": q, "a": ans, "correct": ok, "expected_keys": keys,
            "wall_s": round(wall, 3),
            "gen_tokens": usage.get("completion_tokens"),
            "decode_tps": usage.get("decode_tps"),
            "usage": usage,
        })
        print(json.dumps({"q": q, "a": ans, "correct": ok, "decode_tps": usage.get("decode_tps"),
                          "gen_tokens": usage.get("completion_tokens"), "wall_s": round(wall, 3)},
                         ensure_ascii=False), flush=True)
    result["rows"] = rows
    result["score"] = sum(1 for r in rows if r["correct"])
    result["n"] = len(rows)
    result["rss_after_kb"] = rss(proc.pid)
finally:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
        proc.wait(timeout=10)
    result["exit"] = proc.returncode
    log.close()

(OUT / "canary_e1.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: result.get(k) for k in ("score", "n", "idle_rss_kb", "rss_after_kb", "exit")}, ensure_ascii=False))
