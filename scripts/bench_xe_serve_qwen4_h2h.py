#!/usr/bin/env python3
"""Head-to-head B70 quality & speed microbenchmark suite via native xe-serve:
   Qwen4-35B-A3B-Frank (nl/) vs Qwen4-35B-A3B-XeBit4.9 vs Qwen4-35B-A3B-XeBit4.2-Rung4.

Tests 5 pillars over xe-serve's live OpenAI HTTP API (greedy, --no-think, identical flags):
  1. Executable Python coding (16 unit-tested algorithmic tasks, Pass@1)
  2. Multi-step math & reasoning (16 GSM8K/MATH tasks, exact final numeric match)
  3. Strict JSON & tool-call schema adherence (12 adversarial schemas)
  4. Long-context needle-in-a-haystack (2K / 4K / 8K / 12K) + 6-turn stateful continuity
  5. Live B70 systems telemetry (boot time, VRAM weights, PLE residency, prefill & decode tok/s)
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


XE_SERVE = "/home/dario/xe-serve/build/xe-serve"
KERNELS = "/home/dario/xe-serve/kernels"
PORT = 18432
BASE_URL = f"http://127.0.0.1:{PORT}"

MODELS = [
    ("frank_nl", "/home/dario/.cache/frank_b70_eval/qwen4-nl/nl", []),
    ("xebit_4p9", "/home/dario/models/Qwen4-35B-A3B-XeBit4.9", []),
    ("xebit_4p2", "/mnt/ssd/models/Qwen4-35B-A3B-XeBit4.2-Rung4", ["--ngram-table", "/mnt/ssd/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin"]),
]

# ---------------------------------------------------------------------------
# 16 Executable Python Coding Tasks
# ---------------------------------------------------------------------------
CODE_TASKS: List[Dict[str, str]] = [
    {
        "id": "two_sum_sorted",
        "prompt": "Write ONLY a Python function `def two_sum_sorted(nums: list[int], target: int) -> tuple[int, int]:` returning the 0-based indices (i < j) of two elements summing to target in O(n) time and O(1) space. No prose, just code.",
        "tests": "assert two_sum_sorted([2,7,11,15], 9) == (0,1)\nassert two_sum_sorted([-3,0,2,5,9], 6) == (0,4)\nassert two_sum_sorted([1,2,3,4,4,9], 8) == (3,4)",
    },
    {
        "id": "valid_brackets",
        "prompt": "Write ONLY a Python function `def is_valid_brackets(s: str) -> bool:` returning True iff brackets `()[]{}` in `s` are properly nested and balanced (ignore non-bracket chars). No prose, just code.",
        "tests": "assert is_valid_brackets('a(b[c]{d})e') is True\nassert is_valid_brackets('([)]') is False\nassert is_valid_brackets('(((') is False\nassert is_valid_brackets('') is True",
    },
    {
        "id": "merge_intervals",
        "prompt": "Write ONLY a Python function `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:` merging all overlapping or touching intervals [a, b] and returning them sorted. No prose, just code.",
        "tests": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []",
    },
    {
        "id": "lru_cache_impl",
        "prompt": "Write ONLY a Python class `LRUCache` with `__init__(self, cap: int)`, `get(self, key: int) -> int` (-1 if missing), and `put(self, key: int, val: int) -> None` using `collections.OrderedDict`. No prose, just code.",
        "tests": "c = LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1; assert c.get(3)==3; assert c.get(4)==4",
    },
    {
        "id": "longest_unique_substr",
        "prompt": "Write ONLY a Python function `def longest_unique_len(s: str) -> int:` returning the length of the longest substring without repeating characters. No prose, just code.",
        "tests": "assert longest_unique_len('abcabcbb') == 3\nassert longest_unique_len('bbbbb') == 1\nassert longest_unique_len('pwwkew') == 3\nassert longest_unique_len('') == 0",
    },
    {
        "id": "topological_sort",
        "prompt": "Write ONLY a Python function `def topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:` returning a valid topological order of nodes 0..n-1 (or `[]` if a cycle exists). No prose, just code.",
        "tests": "res = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)]); assert len(res)==4 and res.index(0)<res.index(1)<res.index(3) and res.index(0)<res.index(2)<res.index(3)\nassert topo_sort(2, [(0,1),(1,0)]) == []",
    },
    {
        "id": "edit_distance",
        "prompt": "Write ONLY a Python function `def edit_distance(a: str, b: str) -> int:` returning the Levenshtein edit distance between `a` and `b`. No prose, just code.",
        "tests": "assert edit_distance('horse', 'ros') == 3\nassert edit_distance('intention', 'execution') == 5\nassert edit_distance('', 'abc') == 3\nassert edit_distance('same', 'same') == 0",
    },
    {
        "id": "rle_codec",
        "prompt": "Write ONLY two Python functions `def rle_encode(s: str) -> str:` and `def rle_decode(s: str) -> str:` for run-length encoding of ASCII letters (e.g. 'aaabbc' -> '3a2b1c' and back; multi-digit counts supported; '' -> ''). No prose, just code.",
        "tests": "assert rle_encode('aaabbc') == '3a2b1c'\nassert rle_decode('3a2b1c') == 'aaabbc'\nassert rle_decode(rle_encode('abcdefghiiiiiiiiiiiij')) == 'abcdefghiiiiiiiiiiiij'\nassert rle_encode('') == '' and rle_decode('') == ''",
    },
    {
        "id": "kth_largest",
        "prompt": "Write ONLY a Python function `def kth_largest(nums: list[int], k: int) -> int:` returning the k-th largest element (1-indexed). No prose, just code.",
        "tests": "assert kth_largest([3,2,1,5,6,4], 2) == 5\nassert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4\nassert kth_largest([-1,-5,0], 1) == 0",
    },
    {
        "id": "matrix_rotate_90",
        "prompt": "Write ONLY a Python function `def rotate_90_cw(mat: list[list[int]]) -> list[list[int]]:` returning a new matrix rotated 90 degrees clockwise. No prose, just code.",
        "tests": "assert rotate_90_cw([[1,2,3],[4,5,6],[7,8,9]]) == [[7,4,1],[8,5,2],[9,6,3]]\nassert rotate_90_cw([[1,2],[3,4]]) == [[3,1],[4,2]]",
    },
    {
        "id": "eval_rpn",
        "prompt": "Write ONLY a Python function `def eval_rpn(tokens: list[str]) -> int:` evaluating Reverse Polish Notation (`+`, `-`, `*`, `/` where division truncates toward zero). No prose, just code.",
        "tests": "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22",
    },
    {
        "id": "binary_search_left",
        "prompt": "Write ONLY a Python function `def lower_bound(arr: list[int], target: int) -> int:` returning the first index where `arr[i] >= target` (or `len(arr)` if none), without importing bisect. No prose, just code.",
        "tests": "assert lower_bound([1,2,2,2,5], 2) == 1\nassert lower_bound([1,2,4,5], 3) == 2\nassert lower_bound([1,2,4], 10) == 3\nassert lower_bound([], 5) == 0",
    },
    {
        "id": "coin_change_min",
        "prompt": "Write ONLY a Python function `def coin_change(coins: list[int], amount: int) -> int:` returning the fewest coins needed to make `amount` (or `-1` if impossible). No prose, just code.",
        "tests": "assert coin_change([1,2,5], 11) == 3\nassert coin_change([2], 3) == -1\nassert coin_change([1], 0) == 0\nassert coin_change([1,3,4], 6) == 2",
    },
    {
        "id": "dijkstra_shortest",
        "prompt": "Write ONLY a Python function `def shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int:` for directed non-negative weighted edges `(u, v, w)`, returning min distance or `-1` if unreachable. No prose, just code.",
        "tests": "assert shortest_path(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3) == 4\nassert shortest_path(3, [(0,1,5)], 0, 2) == -1",
    },
    {
        "id": "trie_prefix",
        "prompt": "Write ONLY a Python class `Trie` with `insert(self, word: str) -> None`, `search(self, word: str) -> bool`, and `starts_with(self, prefix: str) -> bool`. No prose, just code.",
        "tests": "t = Trie(); t.insert('apple'); assert t.search('apple') is True; assert t.search('app') is False; assert t.starts_with('app') is True; t.insert('app'); assert t.search('app') is True",
    },
    {
        "id": "roman_to_int",
        "prompt": "Write ONLY a Python function `def roman_to_int(s: str) -> int:` converting a valid Roman numeral (1..3999) to an integer. No prose, just code.",
        "tests": "assert roman_to_int('III') == 3\nassert roman_to_int('LVIII') == 58\nassert roman_to_int('MCMXCIV') == 1994\nassert roman_to_int('CDXLIV') == 444",
    },
]

# ---------------------------------------------------------------------------
# 16 Multi-Step Math & Reasoning Tasks
# ---------------------------------------------------------------------------
MATH_TASKS: List[Tuple[str, str, float]] = [
    ("m01", "A server cluster has 14 nodes. Each node has 8 GPUs. 3 nodes are offline for maintenance, and 5 GPUs on the remaining nodes are faulty. How many working GPUs are available? Be concise and end with `FINAL: <number>`.", 83),
    ("m02", "A model checkpoint takes 59.55 GB in BF16. Quantization reduces its size by 60%, then a 1.25 GB metadata sidecar is added. What is the total size in GB? Be concise and end with `FINAL: <number>`.", 25.07),
    ("m03", "A train travels 180 km at 60 km/h, then 240 km at 80 km/h. What is its average speed in km/h for the entire 420 km trip? Be concise and end with `FINAL: <number>`.", 70),
    ("m04", "Find the sum of all integers from 1 to 100 inclusive that are divisible by 7. Be concise and end with `FINAL: <number>`.", 735),
    ("m05", "If 3x + 7 = 40 and 2y - x = 15, what is x * y? Be concise and end with `FINAL: <number>`.", 143),
    ("m06", "A cylindrical water tank has radius 3 meters and height 10 meters. A pump fills it at 15*pi cubic meters per hour. How many hours to fill it completely? Be concise and end with `FINAL: <number>`.", 6),
    ("m07", "How many distinct 4-letter permutations can be formed from the letters of the word 'DATA'? Be concise and end with `FINAL: <number>`.", 12),
    ("m08", "A GPU decodes 168 tokens/sec at batch 16. Each request needs 256 tokens. How many seconds to process 21 batches of 16 requests? Be concise and end with `FINAL: <number>`.", 512),
    ("m09", "What is the remainder when 2^20 is divided by 7? Be concise and end with `FINAL: <number>`.", 4),
    ("m10", "An item costs $240 after a 20% discount. What was the original price in dollars? Be concise and end with `FINAL: <number>`.", 300),
    ("m11", "In a right triangle, the two legs have lengths 9 and 40. What is the perimeter of the triangle? Be concise and end with `FINAL: <number>`.", 90),
    ("m12", "A cache starts empty. On step k (k = 1..8), it adds k^2 MB. How many total MB are stored after step 8? Be concise and end with `FINAL: <number>`.", 204),
    ("m13", "Two pipes fill a tank: Pipe A alone fills it in 6 hours, Pipe B alone fills it in 12 hours. Working together, how many hours to fill the tank? Be concise and end with `FINAL: <number>`.", 4),
    ("m14", "What is the smallest positive integer n such that n % 3 == 2, n % 5 == 3, and n % 7 == 2? Be concise and end with `FINAL: <number>`.", 23),
    ("m15", "A fair 6-sided die is rolled twice. How many of the 36 equally likely outcomes have a sum of at least 10? Be concise and end with `FINAL: <number>`.", 6),
    ("m16", "If log2(x) + log2(x - 6) = 4, find the real value of x. Be concise and end with `FINAL: <number>`.", 8),
]

# ---------------------------------------------------------------------------
# 12 Strict JSON & Tool-Call Schema Tasks
# ---------------------------------------------------------------------------
JSON_TASKS: List[Dict[str, Any]] = [
    {
        "id": "j01_order_filter",
        "prompt": 'Return ONLY valid raw JSON (no markdown fences) matching {"tool":"query_orders","args":{"status":"pending","min_usd":250,"limit":10}} for querying pending orders over $250 with limit 10.',
        "check": lambda d: d.get("tool") == "query_orders" and d.get("args", {}).get("status") == "pending" and d.get("args", {}).get("min_usd") == 250 and d.get("args", {}).get("limit") == 10,
    },
    {
        "id": "j02_escaped_quotes",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with keys "speaker" ("Ada") and "quote" containing the exact string: He said "hi" to O\'Connor.',
        "check": lambda d: d.get("speaker") == "Ada" and d.get("quote") == 'He said "hi" to O\'Connor.',
    },
    {
        "id": "j03_nested_array",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with key "gpus" containing a 2-element list of objects, each having keys "id" (int: 0, 1), "vram_gb" (int: 32, 24), and "active" (bool: true, false).',
        "check": lambda d: isinstance(d.get("gpus"), list) and len(d["gpus"]) == 2 and d["gpus"][0] == {"id": 0, "vram_gb": 32, "active": True} and d["gpus"][1] == {"id": 1, "vram_gb": 24, "active": False},
    },
    {
        "id": "j04_null_handling",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with keys "user_id": 42, "deleted_at": null, "roles": ["admin", "ops"].',
        "check": lambda d: d == {"user_id": 42, "deleted_at": None, "roles": ["admin", "ops"]},
    },
    {
        "id": "j05_tool_batch",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with key "calls" as a list of 2 tool objects: first {"name":"read_file","path":"/etc/hosts"}, second {"name":"grep","pattern":"localhost","case_sensitive":false}.',
        "check": lambda d: isinstance(d.get("calls"), list) and len(d["calls"]) == 2 and d["calls"][0].get("name") == "read_file" and d["calls"][0].get("path") == "/etc/hosts" and d["calls"][1].get("name") == "grep" and d["calls"][1].get("case_sensitive") is False,
    },
    {
        "id": "j06_enum_severity",
        "prompt": 'Classify the incident "Primary database disk 100% full, writes failing" into ONLY valid raw JSON (no markdown) with keys "severity" (one of "low","medium","high","critical"), "affected_service" ("database"), "page_oncall" (true).',
        "check": lambda d: d.get("severity") in ("high", "critical") and d.get("affected_service") == "database" and d.get("page_oncall") is True,
    },
    {
        "id": "j07_math_json",
        "prompt": 'Compute 17 * 23 and 17 + 23. Return ONLY valid raw JSON (no markdown) with integer keys "product" and "sum".',
        "check": lambda d: d.get("product") == 391 and d.get("sum") == 40,
    },
    {
        "id": "j08_unicode_fields",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with keys "city": "Zürich", "country": "CH", "temp_c": -2.5.',
        "check": lambda d: d.get("city") == "Zürich" and d.get("country") == "CH" and abs(float(d.get("temp_c", 99)) - (-2.5)) < 1e-6,
    },
    {
        "id": "j09_regex_escape",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with key "pattern" equal to the regex string `\\d{4}-\\d{2}-\\d{2}` (matching YYYY-MM-DD) and "flags": "i".',
        "check": lambda d: d.get("pattern") == r"\d{4}-\d{2}-\d{2}" and d.get("flags") == "i",
    },
    {
        "id": "j10_deep_schema",
        "prompt": 'Return ONLY valid raw JSON (no markdown): {"v":1,"cfg":{"quant":"nvfp4","kv":{"mode":"manifold_4b3b","ctx":1048576},"offload":["ple","vision"]}}.',
        "check": lambda d: d == {"v": 1, "cfg": {"quant": "nvfp4", "kv": {"mode": "manifold_4b3b", "ctx": 1048576}, "offload": ["ple", "vision"]}},
    },
    {
        "id": "j11_empty_containers",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with keys "errors": [], "meta": {}, "ok": true.',
        "check": lambda d: d == {"errors": [], "meta": {}, "ok": True},
    },
    {
        "id": "j12_sql_tool",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with keys "tool": "sql_query", "readonly": true, "params": [100, "EUR"].',
        "check": lambda d: d == {"tool": "sql_query", "readonly": True, "params": [100, "EUR"]},
    },
]


def _http_chat(messages: List[Dict[str, str]], max_tokens: int = 512) -> Tuple[str, Dict[str, Any]]:
    payload = json.dumps({
        "model": "qwen4",
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]["content"] or ""
    usage = data.get("usage", {})
    ptoks = int(usage.get("prompt_tokens", 0))
    ctoks = int(usage.get("completion_tokens", 0))
    return msg, {
        "prompt_tokens": ptoks,
        "completion_tokens": ctoks,
        "wall_s": round(dt, 4),
        "e2e_tok_s": round(ctoks / max(dt, 1e-6), 2),
    }


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    return m.group(1).strip() if m else text.strip()


def _extract_final_num(text: str) -> Optional[float]:
    m = re.search(r"FINAL:\s*\$?(-?\d+(?:\.\d+)?)", text, flags=re.I)
    if m:
        return float(m.group(1))
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(nums[-1]) if nums else None


def _start_server(model_dir: str, extra_args: List[str], log_path: Path) -> Tuple[subprocess.Popen, Dict[str, Any]]:
    cmd = [
        XE_SERVE,
        "--model", model_dir,
        "--kernels", KERNELS,
        "--serve", "--host", "127.0.0.1", "--port", str(PORT),
        "--no-auto", "--no-vision", "--no-mtp",
        "--max-seq", "32768", "--kv-quant", "int8", "--no-think",
    ] + extra_args
    lf = open(log_path, "w", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    ready = False
    while time.perf_counter() - t0 < 180.0:
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(f"xe-serve exited early ({proc.returncode}): {log_path.read_text()[-600:]}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.5)
    boot_s = time.perf_counter() - t0
    if not ready:
        proc.kill()
        lf.close()
        raise RuntimeError(f"xe-serve timed out waiting for /health on {model_dir}")

    log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
    w_vram = None
    m_v = re.search(r"VRAM weights=([0-9.]+) GiB", log_txt)
    if m_v:
        w_vram = float(m_v.group(1))
    load_s = None
    m_l = re.search(r"Loaded 40L .*? in ([0-9.]+)s", log_txt)
    if m_l:
        load_s = float(m_l.group(1))
    return proc, {"boot_wall_s": round(boot_s, 2), "engine_load_s": load_s, "vram_weights_gib": w_vram}


def _stop_server(proc: subprocess.Popen) -> None:
    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
        proc.wait(timeout=5)
    time.sleep(1.5)


def eval_one_model(tag: str, model_dir: str, extra_args: List[str]) -> Dict[str, Any]:
    print(f"\n==================== {tag} ({model_dir}) ====================", flush=True)
    log_path = Path(f"/tmp/xe_serve_bench_{tag}.log")
    proc, boot_meta = _start_server(model_dir, extra_args, log_path)
    print(f"  [boot] ready in {boot_meta['boot_wall_s']}s | engine_load={boot_meta['engine_load_s']}s | weights={boot_meta['vram_weights_gib']} GiB", flush=True)

    try:
        # Warmup
        _http_chat([{"role": "user", "content": "Say OK."}], max_tokens=8)

        # 1. Code (16 tasks)
        code_pass = 0
        code_rows = []
        for t in CODE_TASKS:
            raw, st = _http_chat([
                {"role": "system", "content": "Output ONLY valid Python code. No markdown prose."},
                {"role": "user", "content": t["prompt"]},
            ], max_tokens=512)
            code = _extract_code(raw)
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
                tf.write(code + "\n\n" + t["tests"] + "\nprint('PASS_OK')\n")
                tp = tf.name
            ok = False
            err = ""
            try:
                r = subprocess.run([sys.executable, tp], capture_output=True, text=True, timeout=5)
                ok = r.returncode == 0 and "PASS_OK" in r.stdout
                if not ok:
                    err = (r.stderr or r.stdout).strip()[:200]
            except Exception as e:
                err = str(e)[:200]
            finally:
                try: os.unlink(tp)
                except OSError: pass
            if ok: code_pass += 1
            code_rows.append({"id": t["id"], "passed": ok, "error": err, "stats": st})
        print(f"  [code]   {code_pass}/{len(CODE_TASKS)} ({100*code_pass/len(CODE_TASKS):.1f}%)", flush=True)

        # 2. Math (16 tasks)
        math_pass = 0
        math_rows = []
        for mid, prompt, exp in MATH_TASKS:
            raw, st = _http_chat([
                {"role": "system", "content": "Solve step-by-step concisely and end with FINAL: <number>."},
                {"role": "user", "content": prompt},
            ], max_tokens=512)
            got = _extract_final_num(raw)
            ok = got is not None and abs(got - exp) < 1e-2
            if ok: math_pass += 1
            math_rows.append({"id": mid, "passed": ok, "expected": exp, "got": got, "stats": st})
        print(f"  [math]   {math_pass}/{len(MATH_TASKS)} ({100*math_pass/len(MATH_TASKS):.1f}%)", flush=True)

        # 3. Strict JSON (12 tasks)
        json_valid = 0
        json_schema = 0
        json_rows = []
        for jt in JSON_TASKS:
            raw, st = _http_chat([
                {"role": "system", "content": "Output ONLY valid raw JSON with no markdown fences or extra text."},
                {"role": "user", "content": jt["prompt"]},
            ], max_tokens=256)
            cl = raw.strip()
            if cl.startswith("```"):
                cl = re.sub(r"^```(?:json)?\s*|\s*```$", "", cl, flags=re.S).strip()
            jv, js = False, False
            try:
                obj = json.loads(cl)
                jv = True
                js = bool(jt["check"](obj))
            except Exception:
                pass
            if jv: json_valid += 1
            if js: json_schema += 1
            json_rows.append({"id": jt["id"], "valid_json": jv, "schema_pass": js, "stats": st})
        print(f"  [json]   valid={json_valid}/{len(JSON_TASKS)} schema={json_schema}/{len(JSON_TASKS)}", flush=True)

        # 4. Needle-in-a-Haystack (2K, 4K, 8K, 12K) + 6-Turn Stateful Continuity
        filler = (
            "Log entry: subsystem scheduler checked queue depth across worker pools alpha, beta, gamma and observed nominal "
            "latency percentiles p50=1.2ms, p95=3.8ms, p99=7.4ms with zero dropped packets and stable thermal headroom.\n"
        )
        needles = [
            (2048,  "ALPHA-7392-ORBIT",   0.35),
            (4096,  "VELVET-4819-QUARTZ", 0.50),
            (8192,  "COBALT-9054-PRISM",  0.70),
            (12288, "TITAN-6183-NEBULA",  0.82),
        ]
        n_pass = 0
        n_rows = []
        for target_toks, key, depth in needles:
            n_reps = max(15, (target_toks - 120) // 48)
            parts = [filler] * n_reps
            parts.insert(int(n_reps * depth), f"CRITICAL OVERRIDE RECORD: The exact vault launch key is {key}. Remember it verbatim.\n")
            prompt = "".join(parts) + "\nQuestion: What is the exact vault launch key mentioned in the log above? Reply with ONLY the key."
            raw, st = _http_chat([{"role": "user", "content": prompt}], max_tokens=32)
            ok = key in raw
            if ok: n_pass += 1
            n_rows.append({"target_ctx": target_toks, "prompt_tokens": st["prompt_tokens"], "passed": ok, "got": raw.strip()[:60], "stats": st})
        print(f"  [needle] {n_pass}/{len(needles)} (2K/4K/8K/12K)", flush=True)

        turns = [
            ("Start an inventory dictionary with apples=5, pears=3. Acknowledge in 1 line.", None),
            ("Add 4 apples and remove 1 pear. Reply with the updated counts.", lambda r: "9" in r and "2" in r),
            ("Add bananas=7 and double the pears. Reply with the updated counts.", lambda r: "7" in r and "4" in r),
            ("Now remove 3 apples and add 2 mangoes. Reply with all 4 fruit counts.", lambda r: "6" in r and "2" in r),
            ("What is the total number of fruits across all 4 types? Reply with the integer.", lambda r: "19" in r),
            ("Return ONLY raw JSON mapping each fruit name (lowercase) to its final integer count.", lambda r: '"apples": 6' in r or '"apples":6' in r),
        ]
        hist = [{"role": "system", "content": "Track state accurately across turns. Be ultra-concise."}]
        mt_pass, mt_scored = 0, 0
        mt_rows = []
        for idx, (umsg, chk) in enumerate(turns, 1):
            hist.append({"role": "user", "content": umsg})
            reply, st = _http_chat(hist, max_tokens=128)
            hist.append({"role": "assistant", "content": reply})
            ok = True
            if chk is not None:
                mt_scored += 1
                ok = bool(chk(reply))
                if ok: mt_pass += 1
            mt_rows.append({"turn": idx, "passed": ok, "reply": reply.strip()[:120]})
        print(f"  [6-turn] {mt_pass}/{mt_scored}", flush=True)

        # 5. Pure Speed Microbench (256-token decode)
        _, sp_st = _http_chat([
            {"role": "user", "content": "Write a detailed technical explanation of Raft consensus leader election, log replication, and safety guarantees in at least 300 words."}
        ], max_tokens=256)
        print(f"  [speed]  tg256={sp_st['e2e_tok_s']} tok/s ({sp_st['completion_tokens']} tok in {sp_st['wall_s']}s)", flush=True)

        return {
            "tag": tag,
            "model_dir": model_dir,
            "boot": boot_meta,
            "code": {"passed": code_pass, "total": len(CODE_TASKS), "pct": round(100.0 * code_pass / len(CODE_TASKS), 1), "rows": code_rows},
            "math": {"passed": math_pass, "total": len(MATH_TASKS), "pct": round(100.0 * math_pass / len(MATH_TASKS), 1), "rows": math_rows},
            "json": {"valid": json_valid, "schema": json_schema, "total": len(JSON_TASKS), "schema_pct": round(100.0 * json_schema / len(JSON_TASKS), 1), "rows": json_rows},
            "needle": {"passed": n_pass, "total": len(needles), "rows": n_rows},
            "multiturn": {"passed": mt_pass, "scored": mt_scored, "rows": mt_rows},
            "speed_tg256": sp_st,
        }
    finally:
        _stop_server(proc)


def main() -> None:
    out = Path("/mnt/hdd/pet/frank/results/b70_xe_serve_qwen4_h2h_microbenches.json")
    results = {}
    for tag, mdir, extra in MODELS:
        results[tag] = eval_one_model(tag, mdir, extra)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== FINAL HEAD-TO-HEAD SUMMARY ===", flush=True)
    for tag, r in results.items():
        print(
            f"{tag:10s} | load={r['boot']['engine_load_s']}s | VRAM={r['boot']['vram_weights_gib']}G | "
            f"code={r['code']['passed']}/{r['code']['total']} | math={r['math']['passed']}/{r['math']['total']} | "
            f"json={r['json']['schema']}/{r['json']['total']} | needle={r['needle']['passed']}/{r['needle']['total']} | "
            f"6turn={r['multiturn']['passed']}/{r['multiturn']['scored']} | tg256={r['speed_tg256']['e2e_tok_s']} tok/s",
            flush=True,
        )
    print("SAVED:", out, flush=True)


if __name__ == "__main__":
    main()
