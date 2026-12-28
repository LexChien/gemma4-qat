"""M18-A: 120-question (zh60 + en60) Plain & Envelope benchmark runner for C++ gemma_neo."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, "docs/Plan/m13/tools")
import m13_sets as S13


def wait_health(port: int, timeout_s: float = 30.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health", timeout=2) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"gemma_neo did not become healthy on port {port} within {timeout_s}s")


def get_rss_kb(pid: int) -> int:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out)
    except Exception:
        return 0


def query_one(port: int, prompt: str, max_tokens: int = 256, timeout_s: float = 90.0) -> dict:
    payload = {
        "model": "gemma4-neo",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "x_gemma": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        resp = json.loads(r.read())
    wall = time.time() - t0
    txt = resp["choices"][0]["message"]["content"]
    u = resp.get("usage", {})
    return {
        "answer": txt,
        "prompt_tokens": u.get("prompt_tokens", 0),
        "gen_tokens": u.get("completion_tokens", 0),
        "decode_tps": round(float(u.get("decode_tps", 0.0)), 2),
        "first_text_ms": round(float(u.get("first_text_ms", 0.0)), 1),
        "wall_s": round(wall, 3),
    }


def summarize(records: list[dict], label: str, idle_kb: int, peak_kb: int) -> dict:
    def cnt(prefix: str, lo: int, hi: int) -> tuple[int, int]:
        sub = [r for r in records if r["id"].startswith(prefix) and lo <= int(r["id"][1:]) <= hi]
        return sum(1 for r in sub if r["correct"]), len(sub)

    zb, zbn = cnt("z", 1, 40)
    zh, zhn = cnt("z", 41, 60)
    eb, ebn = cnt("e", 1, 40)
    eh, ehn = cnt("e", 41, 60)
    zt, ztn = zb + zh, zbn + zhn
    et, etn = eb + eh, ebn + ehn
    tps_vals = [r["decode_tps"] for r in records if r.get("decode_tps", 0) > 0]
    avg_tps = sum(tps_vals) / max(1, len(tps_vals))
    wrong_ids = [r["id"] for r in records if not r["correct"]]
    line = (
        f"{label:22s} | base zh {zb:2d}/{zbn} en {eb:2d}/{ebn} "
        f"| hard zh {zh:2d}/{zhn} en {eh:2d}/{ehn} "
        f"| total zh {zt:2d}/{ztn} en {et:2d}/{etn} ({zt+et}/{ztn+etn}) "
        f"| avg_tps {avg_tps:.1f} | idle {idle_kb/1024:.0f}MiB post {peak_kb/1024:.0f}MiB"
    )
    print(line, flush=True)
    return {
        "label": label,
        "base_zh": f"{zb}/{zbn}",
        "base_en": f"{eb}/{ebn}",
        "hard_zh": f"{zh}/{zhn}",
        "hard_en": f"{eh}/{ehn}",
        "total_zh": f"{zt}/{ztn}",
        "total_en": f"{et}/{etn}",
        "total": f"{zt+et}/{ztn+etn}",
        "avg_tps": round(avg_tps, 2),
        "idle_rss_kb": idle_kb,
        "post_rss_kb": peak_kb,
        "wrong_ids": wrong_ids,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="native/bin/mac/gemma_neo")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=["plain", "env", "both"], default="both")
    ap.add_argument("--out-dir", default="out/neo/m18_eval")
    ap.add_argument("--port", type=int, default=18940)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=256)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    log_path = os.path.join(a.out_dir, f"srv_{a.tag}.log")
    srv_log = open(log_path, "w")
    proc = subprocess.Popen(
        [
            a.bin,
            "--weights",
            a.weights,
            "--serve",
            f"127.0.0.1:{a.port}",
            "--threads",
            str(a.threads),
            "--context",
            "2048",
            "--prefill",
            "32",
            "--output",
            str(a.max_tokens),
        ],
        stdout=srv_log,
        stderr=subprocess.STDOUT,
    )
    try:
        health = wait_health(a.port)
        idle_kb = get_rss_kb(proc.pid)
        print(
            f"[start] tag={a.tag} model={health.get('model_display')} bytes={health.get('model_bytes')} "
            f"ple_dim={health.get('ple_dim')} idle_rss={idle_kb}KB",
            flush=True,
        )

        modes = ["plain", "env"] if a.mode == "both" else [a.mode]
        summaries = {}
        it_map = {it[0]: it for it in S13.ALL}
        env_data = json.load(open("docs/Plan/m13/raw/envelopes.json"))["sets"] if "env" in modes else []

        for m in modes:
            out_jsonl = os.path.join(a.out_dir, f"{m}_{a.tag}.jsonl")
            done_map = {}
            if os.path.exists(out_jsonl):
                for line in open(out_jsonl):
                    rec = json.loads(line)
                    done_map[rec["id"]] = rec
            items = (
                [(it[0], it[1], it) for it in S13.ALL]
                if m == "plain"
                else [(e["id"], e["prompt"], it_map[e["id"]]) for e in env_data]
            )
            t0 = time.time()
            with open(out_jsonl, "a", encoding="utf-8") as f:
                for idx, (pid, prompt, item) in enumerate(items, 1):
                    if pid in done_map:
                        continue
                    r = query_one(a.port, prompt, max_tokens=a.max_tokens)
                    ok, lang_ok, wrong_kw = S13.grade(item, r["answer"])
                    rec = {"id": pid, "correct": ok, "lang_ok": lang_ok, "wrong_kw": wrong_kw, **r}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    done_map[pid] = rec
                    if idx % 20 == 0 or idx == len(items):
                        n_ok = sum(1 for v in done_map.values() if v["correct"])
                        print(
                            f"[{a.tag}:{m}] {idx:3d}/{len(items)} acc={n_ok}/{len(done_map)} "
                            f"elapsed={time.time()-t0:.1f}s rss={get_rss_kb(proc.pid)//1024}MiB",
                            flush=True,
                        )
            ordered = [done_map[pid] for pid, _, _ in items]
            post_kb = get_rss_kb(proc.pid)
            summaries[m] = summarize(ordered, f"{a.tag}:{m}", idle_kb, post_kb)

        with open(os.path.join(a.out_dir, f"summary_{a.tag}.json"), "w", encoding="utf-8") as sf:
            json.dump(summaries, sf, indent=2, ensure_ascii=False)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv_log.close()


if __name__ == "__main__":
    main()
