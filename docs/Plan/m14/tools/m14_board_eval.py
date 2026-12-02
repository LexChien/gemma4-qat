"""M14 stage 4: M13 zh60+en60 eval (m13_sets.ALL, graded by m13_sets.grade) on the board with the VANILLA gemma.cpp CLI (bin/gemma),
same CLI profile as tools/smoke_ft185.sh (thinking off, greedy, seq_len 2048, max 256 tokens, 2 threads, fixed Q4 paths).
Jobs run strictly one process at a time; resumable (skips ids already in the jsonl). Author: Gemma4-QAT (GrokBot executor).
usage: python3 tools/m14/m14_board_eval.py TAG:SBS:MODE [...]   MODE = sets | envsets (envelope prompts from eval/m14/inputs/envelopes.json)"""
import json, os, re, subprocess, sys, threading, time
ROOT = os.path.expanduser('~/gemma4-qat'); os.chdir(ROOT); sys.path.insert(0, 'tools/m14')
import m13_sets as S
BIN = 'bin/gemma'; OUT = 'eval/m14'; STATUS = 'logs/m14/STATUS_stage4.md'; GUARD_MB = 1000
BASE = ['--num_threads', '2', '--seq_len', '2048', '--max_generated_tokens', '256', '--prefill_tbatch', '4', '--temperature', '0', '--top_k', '1',
        '--deterministic', '1', '--verbosity', '1', '--fuse_fixed_q4', '1', '--fixed_matmul_tasks', '1', '--fixed_matmul_tiling', '1']
IT = {i[0]: i for i in S.ALL}; ENV = {e['id']: e['prompt'] for e in json.load(open(f'{OUT}/inputs/envelopes.json'))['sets']}
def avail():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable:'): return int(l.split()[1]) // 1024
def alife(): return subprocess.run("ps -eo args | grep -E 'cell_sim|ALife|alife' | grep -v grep", shell=True, capture_output=True).stdout.strip() != b''
def watch(p, sink):
    while p.poll() is None:
        try:
            m = re.search(r'VmHWM:\s+(\d+) kB', open(f'/proc/{p.pid}/status').read())
            if m: sink['hwm'] = max(sink.get('hwm', 0), int(m.group(1)))
        except Exception: pass
        a = avail(); sink['amin'] = min(sink.get('amin', 99999), a)
        if a < GUARD_MB: sink['guard'] = a; p.terminate(); return
        time.sleep(0.2)
def timing(t):
    r = {}
    m = re.search(r'Prefill:\s+(\d+)\s+ms for\s+(\d+)\s+prompt tokens.*?([\d.]+)\s+tokens? / sec', t)
    if m: r.update(prefill_ms=int(m.group(1)), prompt_tokens=int(m.group(2)), prefill_tps=float(m.group(3)))
    m = re.search(r'Generate:\s+(\d+)\s+ms for\s+(\d+)\s+tokens.*?([\d.]+)\s+tokens? / sec', t)
    if m: r.update(generate_ms=int(m.group(1)), gen_tokens=int(m.group(2)), decode_tps=float(m.group(3)))
    m = re.search(r'Time to first token:\s+(\d+)\s+ms', t, re.I)
    if m: r['ttft_ms'] = int(m.group(1))
    m = re.search(r'Finish reason:\s*(\w+)', t)
    if m: r['finish'] = m.group(1)
    return r
jobs = [a.split(':') for a in sys.argv[1:]]; T0 = time.time(); total = 120 * len(jobs); rates = {}
def path(tag, mode): return f"{OUT}/{'set' if mode == 'sets' else 'setenv'}_{tag}.jsonl"
def load(tag, mode): return [json.loads(l) for l in open(path(tag, mode))] if os.path.exists(path(tag, mode)) else []
def status(cur):
    done = sum(len(load(t, m)) for t, _, m in jobs); pct = 100 * done / total; bar = '#' * int(pct / 5) + '-' * (20 - int(pct / 5))
    rem = 0.0; unk = False
    for t, _, m in jobs:
        n = 120 - len(load(t, m)); r = rates.get(m)
        if n and r is None: unk = True
        rem += n * (r or 0)
    eta = time.strftime('%Y-%m-%d %H:%M', time.localtime(time.time() + rem))
    L = [f'# M14 stage 4 board eval STATUS', '', f"- updated: {time.strftime('%Y-%m-%d %H:%M:%S')} Asia/Taipei", '- author: Gemma4-QAT (GrokBot executor)',
         f'- binary: {BIN} (vanilla gemma.cpp CLI)', '', f'progress `[{bar}] {pct:.1f}%` {done}/{total}', '', f'- current: {cur}',
         f"- ETA: {eta} Asia/Taipei" + (' (lower bound: a mode not yet measured)' if unk else ''),
         f"- s/prompt by mode: {json.dumps({k: round(v, 1) for k, v in rates.items()})}", '', '| tag | mode | done | zh correct | en correct |', '|---|---|---|---|---|']
    for t, _, m in jobs:
        R = load(t, m); L.append(f"| {t} | {m} | {len(R)}/120 | {sum(1 for r in R if r['id'][0]=='z' and r.get('correct'))} | {sum(1 for r in R if r['id'][0]=='e' and r.get('correct'))} |")
    open(STATUS, 'w').write('\n'.join(L) + '\n')
print(time.strftime('%F %T'), 'start', jobs, flush=True)
for tag, sbs, mode in jobs:
    done = {r['id'] for r in load(tag, mode)}; walls = []
    with open(path(tag, mode), 'a') as f:
        for it in S.ALL:
            pid = it[0]
            if pid in done: continue
            while alife(): status(f'waiting: ALife sim running'); time.sleep(30)
            a0 = avail()
            if a0 < GUARD_MB: print('ABORT low RAM', a0, flush=True); status(f'ABORTED low RAM {a0}MB'); sys.exit(3)
            prompt = it[1] if mode == 'sets' else ENV[pid]
            t = time.time(); p = subprocess.Popen([BIN, '--weights', sbs, *BASE, '--prompt', prompt], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            sink = {}; th = threading.Thread(target=watch, args=(p, sink), daemon=True); th.start(); so, se = p.communicate(); th.join(2); wall = time.time() - t
            so = so.decode('utf-8', 'replace'); se = se.decode('utf-8', 'replace'); ans = so
            for mk in ('[ Reading prompt ]', 'Finish reason:', '[ Timing info ]'):
                ans = ans.split(mk)[0]
            ans = re.sub(r'^[.\s]+', '', ans).strip()
            c, lang_ok, bad = S.grade(it, ans)
            r = dict(id=pid, mode=mode, tag=tag, rc=p.returncode, answer=ans, correct=c, lang_ok=lang_ok, wrong_kw=bad, wall_s=round(wall, 3),
                     peak_rss_mb=round(sink['hwm'] / 1024, 1) if 'hwm' in sink else None, avail_mb_before=a0, avail_mb_min=sink.get('amin'),
                     guard_abort=sink.get('guard'), **timing(se + '\n' + so))
            if p.returncode != 0: r['stderr_tail'] = se[-400:]
            f.write(json.dumps(r, ensure_ascii=False) + '\n'); f.flush()
            walls.append(wall); rates[mode] = sum(walls) / len(walls)
            print(time.strftime('%T'), tag, mode, pid, p.returncode, round(wall, 1), c, ans[:60].replace('\n', ' '), flush=True)
            status(f'{tag} {mode} {pid}')
            if sink.get('guard'): print('ABORT guard', sink['guard'], flush=True); sys.exit(3)
status('done'); print(time.strftime('%F %T'), 'EVAL_DONE', flush=True)
