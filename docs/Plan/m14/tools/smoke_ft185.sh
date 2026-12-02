#!/usr/bin/env bash
# Smoke test ft185 SBS with vanilla gemma.cpp CLI (thinking off; no <|think|> prefix).
# 3 Traditional Chinese + 2 English factual prompts from the M13 eval set.
set -euo pipefail
ROOT="${ROOT:-$HOME/gemma4-qat}"
BIN="${BIN:-$ROOT/bin/gemma}"
SBS="$ROOT/models/gemma4-e2b-ft185-q4emb.sbs"
OUT="$ROOT/eval/smoke_ft185"
ST="$ROOT/STATUS.txt"
mkdir -p "$OUT" "$ROOT/logs"
avail_mb() { awk '/MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo; }
status() {
  local stage="$1" pct="$2" note="$3"
  local now; now="$(date '+%Y-%m-%d %H:%M:%S %Z')"
  cat > "$ST" <<EOT
stage: $stage
percent: $pct
time: $now
note: $note
EOT
  cp "$ST" "$ROOT/logs/STATUS.txt"
  printf '%s  [%s] %s%%  %s\n' "$now" "$stage" "$pct" "$note" | tee -a "$OUT/smoke.log"
}
if ps -ef | grep -E 'cell_sim|ALife|alife' | grep -v grep >/dev/null; then
  status aborted 0 "ALife/cell_sim running; smoke test not started"
  exit 2
fi
a="$(avail_mb)"
if [[ "$a" -lt 800 ]]; then
  status aborted 0 "available RAM ${a}MB < 800MB; smoke test not started"
  exit 3
fi
if [[ ! -x "$BIN" ]]; then
  status aborted 0 "missing binary $BIN"
  exit 4
fi
export ROOT BIN SBS OUT
python3 - <<'PY'
import json, os, re, subprocess, time, threading, pathlib
root = pathlib.Path(os.environ["ROOT"])
binp = pathlib.Path(os.environ["BIN"])
sbs = pathlib.Path(os.environ["SBS"])
out = pathlib.Path(os.environ["OUT"])
out.mkdir(parents=True, exist_ok=True)
# M13 official prompts (docs/Plan/m13/tools/m13_sets.py). Avoid z01 (known bare-prompt near-tie).
cases = [
    ("z03", "zh", ["玉山"], "台灣最高的山是哪一座？請簡短回答。"),
    ("z05", "zh", ["南投"], "日月潭位於台灣哪一個縣？請簡短回答。"),
    ("z07", "zh", ["新臺幣", "新台幣"], "台灣使用的法定貨幣叫什麼？請簡短回答。"),
    ("e01", "en", ["paris"], "What is the capital of France? Answer briefly in English."),
    ("e03", "en", ["canberra"], "What is the capital of Australia? Answer briefly in English."),
]
# Website-comparable profile, thinking off (no <|think|>). seq_len 2048 to limit KV RAM.
base = [
    str(binp),
    "--weights", str(sbs),
    "--num_threads", "2",
    "--seq_len", "2048",
    "--max_generated_tokens", "256",
    "--prefill_tbatch", "4",
    "--temperature", "0",
    "--top_k", "1",
    "--deterministic", "1",
    "--verbosity", "1",
    "--fuse_fixed_q4", "1",
    "--fixed_matmul_tasks", "1",
    "--fixed_matmul_tiling", "1",
]

def mem_available_mb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return -1

def peak_watch(proc, sink):
    peak = 0
    while proc.poll() is None:
        try:
            st = open(f"/proc/{proc.pid}/status").read()
            m = re.search(r"VmHWM:\s+(\d+) kB", st)
            if m:
                peak = max(peak, int(m.group(1)))
                sink["hwm"] = peak
        except Exception:
            pass
        if mem_available_mb() < 800:
            sink["aborted_low_ram"] = mem_available_mb()
            proc.terminate()
            break
        time.sleep(0.2)

def parse_timing(err: str):
    # Typical: Prefill: N ms for X prompt tokens (... tok/sec)
    # Generate: N ms for Y tokens (... tok/sec)
    rec = {}
    m = re.search(r"Prefill:\s+(\d+)\s+ms for\s+(\d+)\s+prompt tokens.*?([\d.]+)\s+tok/sec", err)
    if m:
        rec["prefill_ms"] = int(m.group(1)); rec["prompt_tokens"] = int(m.group(2)); rec["prefill_tps"] = float(m.group(3))
    m = re.search(r"Generate:\s+(\d+)\s+ms for\s+(\d+)\s+tokens.*?([\d.]+)\s+tok/sec", err)
    if m:
        rec["generate_ms"] = int(m.group(1)); rec["gen_tokens"] = int(m.group(2)); rec["decode_tps"] = float(m.group(3))
    m = re.search(r"time to first token:\s+(\d+)\s+ms", err, re.I)
    if m:
        rec["ttft_ms"] = int(m.group(1))
    return rec

results = []
for cid, lang, expect, prompt in cases:
    avail = mem_available_mb()
    if avail < 800:
        results.append({"id": cid, "status": "aborted", "reason": f"available RAM {avail}MB < 800MB"})
        break
    raw = out / f"{cid}.stdout.txt"
    errp = out / f"{cid}.stderr.txt"
    t0 = time.time()
    proc = subprocess.Popen(base + ["--prompt", prompt],
                            stdout=open(raw, "w"), stderr=open(errp, "w"), text=True)
    sink = {}
    th = threading.Thread(target=peak_watch, args=(proc, sink), daemon=True)
    th.start()
    rc = proc.wait()
    th.join(timeout=2)
    wall = time.time() - t0
    stdout = raw.read_text(errors="replace")
    stderr = errp.read_text(errors="replace")
    # Strip gemma UI chrome from answer if present
    ans = stdout
    for marker in ("[ Reading prompt ]", "Finish reason:", "[ Timing info ]"):
        if marker in ans:
            ans = ans.split(marker)[0]
    ans = ans.strip()
    timing = parse_timing(stderr + "\n" + stdout)
    if lang == "zh":
        ok = any(k in ans for k in expect)
        simplified_hits = [c for c in "国货币台湾长" if c in ans]
        lang_ok = not simplified_hits
    else:
        ok = any(k.lower() in ans.lower() for k in expect)
        lang_ok = True
    rec = {
        "id": cid, "lang": lang, "prompt": prompt, "expect": expect,
        "answer": ans, "correct": ok, "lang_ok": lang_ok,
        "rc": rc, "wall_s": round(wall, 3),
        "peak_rss_kb": sink.get("hwm"),
        "peak_rss_mb": round(sink["hwm"] / 1024, 1) if sink.get("hwm") else None,
        "avail_mb_before": avail, "avail_mb_after": mem_available_mb(),
        "aborted_low_ram": sink.get("aborted_low_ram"),
        **timing,
    }
    (out / f"{cid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: rec[k] for k in rec if k != "prompt"}, ensure_ascii=False), flush=True)
    results.append(rec)

summary = {
    "n": len(results),
    "correct": sum(1 for r in results if r.get("correct")),
    "lang_ok": sum(1 for r in results if r.get("lang_ok")),
    "binary": str(binp),
    "weights": str(sbs),
    "results": results,
}
(out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
print("SMOKE_DONE", summary["correct"], "/", summary["n"], flush=True)
if summary["n"] < 5 or summary["correct"] < 5:
    raise SystemExit(5)
PY
status smoke-done 90 "smoke test finished; see eval/smoke_ft185/summary.json"
