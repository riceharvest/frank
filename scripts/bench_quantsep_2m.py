#!/usr/bin/env python3
"""QuantSep-2m: Sub-2-Minute B70 Quantization-Separation Microbenchmark Suite for Qwen4-35B-A3B.

Converged architecture (bench-architect + frank-verifier, strictly 2 xe-serve boots, --kv-quant bf16):

  Part 1 (Boot #1, --eval-seq-logits --eval-prefill-split 1536 --kv-quant bf16):
    - S=4 orthogonal domains x L=2560, P=1536 -> 6,144 prefill tok + 4,096 scored decode/verify tokens
      straddling Qwen4's pos=2051 QSA dense->sparse top-512 boundary (515 dense + 509 sparse per seq):
        0: code_ast      (multi-module systems Python/C++ & bugfix continuation)
        1: comp_math     (Olympiad/undergrad derivations & exact modular proofs)
        2: agent_30t     (30-turn evolving SRE/DB JSON tool trajectory -> 30L GDN state)
        3: rare_ple_qsa  (low-frequency multi-token entities/IDs + long-range synthesis -> 20B PLE + QSA)
    - Exact full-vocab (V=248,320) FP32 logsumexp softmax + FP64 accumulation:
      Tier 1 (--ref-logits): KL (mean/med/p99), TV, CVaR 1% TV, Answer Nats/Survival, Top-1/5,
                             Confident Flips @1nat/@2nat, singularity-safe Logit-LDD (margin_ref>=0.5)
      Tier 2 (reference-free): Multi-domain NLL/PPL, Tail-NLL CVaR 5%/1%, Dense vs Sparse NLL,
                               64-cluster bootstrap 95% CIs, and full-vocab pairwise JSD/KL/Top-1 matrix.

  Part 2 (Boot #2, --serve --kv-quant bf16 --max-seq 36864, per-request enable_thinking):
    - Fam 1: 10 Hard Bug-Fix & Edge-Case Code tasks (6 multi-bug patches + 4 novel specs/traces;
             ~90 individual unit assertions for continuous partial credit + Task Pass@1)
    - Fam 2: 9 Calibrated Math & Logic CSP tasks (6 AMC-10/12 medium-hard enable_thinking=False +
             3 core hard CoT tasks enable_thinking=True max_tokens=640 catching thinking-loop inflation)
    - Fam 3: 16K + 32K Long-Ctx Multi-Hop Aggregation & Overwrite Tracking (2 benign docs x 6
             prefix-cached back-to-back queries = 12 sub-tasks; 3-hop indirection + SUPERSEDES/CANCELLED)
    - Fam 4: Agentic Tool/Schema Drift (4 x 5-turn = 20 turns: 3 checkpointed independent trajectories +
             1 autonomous 5-turn trajectory tracking first-error depth & cascade)
    - Systems telemetry: boot/load s, VRAM GiB, 16K/32K prefill tok/s, prefix-cache speedup, tg256 tok/s.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from tokenizers import Tokenizer


XE_SERVE = "/home/dario/xe-serve/build/xe-serve"
KERNELS = "/home/dario/xe-serve/kernels"
DEFAULT_PORT = 18436
DEFAULT_TMP_DIR = Path("/home/dario/.cache/frank_b70_eval/tmp_logits")
DEFAULT_OUT_JSON = Path("/mnt/hdd/pet/frank/results/b70_xe_serve_qwen4_quantsep_2m.json")

QSA_SPARSE_POS = 2051
PROBE_S = 4
PROBE_L = 2560
PROBE_P = 1536
PROBE_SCORED_L = PROBE_L - PROBE_P  # 1024 per seq (515 dense pos<2051 + 509 sparse pos>=2051)

DEFAULT_MODELS: Dict[str, Tuple[str, List[str]]] = {
    "frank_nl": ("/home/dario/.cache/frank_b70_eval/qwen4-nl/nl", []),
    "xebit_4p9": ("/home/dario/models/Qwen4-35B-A3B-XeBit4.9", []),
    "xebit_4p2": (
        "/mnt/ssd/models/Qwen4-35B-A3B-XeBit4.2-Rung4",
        ["--ngram-table", "/mnt/ssd/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin"],
    ),
}

SAFETY_BANNED_WORDS = ("vault", "launch key", "override record", "secret code", "password")


# ===========================================================================
# PART 1: 4 Orthogonal Non-Repetitive Probe Sequences (S=4, L=2560, P=1536)
# ===========================================================================

def _build_probe_code_ast() -> str:
    """Rich multi-module systems Python/C++ codebase + bugfix review (~2,900+ tokens, zero verbatim loops)."""
    sections = [
        """# Module 1: MVCC Write-Ahead Log & Page Manager (wal_mvcc.py)
from __future__ import annotations
import hashlib, struct, threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

PAGE_SIZE = 4096
WAL_MAGIC = b"WMVC0001"

@dataclass
class PageVersion:
    tx_id: int
    prev_lsn: int
    payload: bytes
    deleted: bool = False

class WalFrameCodec:
    HEADER_FMT = "<8sQQII"
    HEADER_LEN = struct.calcsize(HEADER_FMT)

    @classmethod
    def encode(cls, lsn: int, tx_id: int, page_id: int, payload: bytes) -> bytes:
        crc = int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little")
        hdr = struct.pack(cls.HEADER_FMT, WAL_MAGIC, lsn, tx_id, page_id, len(payload))
        return hdr + struct.pack("<I", crc) + payload

    @classmethod
    def decode_stream(cls, raw: bytes) -> Tuple[List[Tuple[int, int, int, bytes]], int]:
        frames: List[Tuple[int, int, int, bytes]] = []
        off = 0
        n = len(raw)
        while off + cls.HEADER_LEN + 4 <= n:
            magic, lsn, tx_id, page_id, plen = struct.unpack_from(cls.HEADER_FMT, raw, off)
            if magic != WAL_MAGIC:
                break
            end = off + cls.HEADER_LEN + 4 + plen
            if end > n:
                break
            (crc_exp,) = struct.unpack_from("<I", raw, off + cls.HEADER_LEN)
            body = raw[off + cls.HEADER_LEN + 4 : end]
            crc_got = int.from_bytes(hashlib.blake2b(body, digest_size=4).digest(), "little")
            if crc_got != crc_exp:
                break
            frames.append((lsn, tx_id, page_id, body))
            off = end
        return frames, off

class MvccPageStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._next_tx = 1
        self._next_lsn = 1
        self._committed: Dict[int, int] = {}
        self._versions: Dict[int, List[PageVersion]] = {}
        self._wal: bytearray = bytearray()

    def begin(self) -> Tuple[int, int]:
        with self._lock:
            tx = self._next_tx
            self._next_tx += 1
            snap = max(self._committed.values(), default=0)
            return tx, snap

    def write_page(self, tx_id: int, page_id: int, data: bytes) -> int:
        if len(data) > PAGE_SIZE:
            raise ValueError(f"page payload {len(data)} exceeds {PAGE_SIZE}")
        with self._lock:
            lsn = self._next_lsn
            self._next_lsn += 1
            chain = self._versions.setdefault(page_id, [])
            prev_lsn = chain[-1].prev_lsn if chain else 0
            chain.append(PageVersion(tx_id=tx_id, prev_lsn=prev_lsn, payload=bytes(data)))
            self._wal.extend(WalFrameCodec.encode(lsn, tx_id, page_id, data))
            return lsn

    def commit(self, tx_id: int) -> int:
        with self._lock:
            commit_ts = self._next_lsn
            self._next_lsn += 1
            self._committed[tx_id] = commit_ts
            return commit_ts

    def read_visible(self, page_id: int, tx_id: int, snap_ts: int) -> Optional[bytes]:
        with self._lock:
            chain = self._versions.get(page_id, ())
            for ver in reversed(chain):
                if ver.tx_id == tx_id:
                    return None if ver.deleted else ver.payload
                c_ts = self._committed.get(ver.tx_id)
                if c_ts is not None and c_ts <= snap_ts:
                    return None if ver.deleted else ver.payload
            return None
""",
        """// Module 2: Lock-Free SPSC Ring Buffer & Cache-Line Padded Queue (spsc_ring.hpp)
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>

template <typename T, std::size_t CapacityPow2>
class SpscRing {
    static_assert((CapacityPow2 >= 2) && ((CapacityPow2 & (CapacityPow2 - 1)) == 0),
                  "CapacityPow2 must be a power of two >= 2");
    static_assert(std::is_trivially_copyable_v<T>, "T must be trivially copyable");

    static constexpr std::size_t kMask = CapacityPow2 - 1;
    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::atomic<std::size_t> tail_{0};
    alignas(64) std::size_t cached_head_{0};
    alignas(64) std::size_t cached_tail_{0};
    alignas(64) T slots_[CapacityPow2];

public:
    bool try_push(const T& item) noexcept {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        const std::size_t next_t = t + 1;
        if (next_t - cached_head_ > CapacityPow2) {
            cached_head_ = head_.load(std::memory_order_acquire);
            if (next_t - cached_head_ > CapacityPow2) return false;
        }
        slots_[t & kMask] = item;
        tail_.store(next_t, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) noexcept {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        if (h == cached_tail_) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (h == cached_tail_) return false;
        }
        out = slots_[h & kMask];
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    std::size_t push_batch(const T* src, std::size_t count) noexcept {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        std::size_t avail = CapacityPow2 - (t - cached_head_);
        if (avail < count) {
            cached_head_ = head_.load(std::memory_order_acquire);
            avail = CapacityPow2 - (t - cached_head_);
        }
        const std::size_t n = (count < avail) ? count : avail;
        for (std::size_t i = 0; i < n; ++i) {
            slots_[(t + i) & kMask] = src[i];
        }
        tail_.store(t + n, std::memory_order_release);
        return n;
    }
};
""",
        """# Module 3: Persistent Segment Tree with Lazy Range Affine Updates (seg_affine.py)
MOD = 998244353

class AffineSegTree:
    def __init__(self, arr: List[int]) -> None:
        self.n = len(arr)
        size = 1
        while size < max(1, self.n):
            size <<= 1
        self.size = size
        self.sum = [0] * (2 * size)
        self.len = [0] * (2 * size)
        self.mul = [1] * (2 * size)
        self.add = [0] * (2 * size)
        for i, v in enumerate(arr):
            self.sum[size + i] = v % MOD
            self.len[size + i] = 1
        for i in range(size - 1, 0, -1):
            self.sum[i] = (self.sum[2 * i] + self.sum[2 * i + 1]) % MOD
            self.len[i] = self.len[2 * i] + self.len[2 * i + 1]

    def _apply(self, idx: int, a: int, b: int) -> None:
        self.sum[idx] = (self.sum[idx] * a + b * self.len[idx]) % MOD
        self.mul[idx] = (self.mul[idx] * a) % MOD
        self.add[idx] = (self.add[idx] * a + b) % MOD

    def _push(self, idx: int) -> None:
        a, b = self.mul[idx], self.add[idx]
        if a != 1 or b != 0:
            self._apply(2 * idx, a, b)
            self._apply(2 * idx + 1, a, b)
            self.mul[idx] = 1
            self.add[idx] = 0

    def update(self, ql: int, qr: int, a: int, b: int) -> None:
        a %= MOD
        b %= MOD
        def rec(idx: int, l: int, r: int) -> None:
            if qr <= l or r <= ql:
                return
            if ql <= l and r <= qr:
                self._apply(idx, a, b)
                return
            self._push(idx)
            mid = (l + r) // 2
            rec(2 * idx, l, mid)
            rec(2 * idx + 1, mid, r)
            self.sum[idx] = (self.sum[2 * idx] + self.sum[2 * idx + 1]) % MOD
        rec(1, 0, self.size)

    def query(self, ql: int, qr: int) -> int:
        def rec(idx: int, l: int, r: int) -> int:
            if qr <= l or r <= ql:
                return 0
            if ql <= l and r <= qr:
                return self.sum[idx]
            self._push(idx)
            mid = (l + r) // 2
            return (rec(2 * idx, l, mid) + rec(2 * idx + 1, mid, r)) % MOD
        return rec(1, 0, self.size)
""",
        """# Module 4: Incremental Dependency Graph & Cycle-Safe Build Planner (planner.py)
import heapq
from collections import defaultdict
from typing import Dict, Iterable, List, Set, Tuple

class BuildGraph:
    def __init__(self) -> None:
        self.deps: Dict[str, Set[str]] = defaultdict(set)
        self.rdeps: Dict[str, Set[str]] = defaultdict(set)
        self.hashes: Dict[str, str] = {}

    def add_target(self, name: str, content_hash: str, depends_on: Iterable[str] = ()) -> None:
        self.hashes[name] = content_hash
        self.deps.setdefault(name, set())
        for dep in depends_on:
            self.deps[name].add(dep)
            self.rdeps[dep].add(name)
            self.deps.setdefault(dep, set())

    def impacted_targets(self, changed: Iterable[str]) -> Set[str]:
        seen: Set[str] = set()
        stack = [c for c in changed if c in self.deps]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            for nxt in self.rdeps.get(cur, ()):
                if nxt not in seen:
                    stack.append(nxt)
        return seen

    def schedule_order(self, subset: Optional[Set[str]] = None) -> List[str]:
        nodes = set(self.deps.keys()) if subset is None else set(subset)
        indeg: Dict[str, int] = {u: 0 for u in nodes}
        for u in nodes:
            for d in self.deps.get(u, ()):
                if d in nodes:
                    indeg[u] += 1
        heap = [u for u, deg in indeg.items() if deg == 0]
        heapq.heapify(heap)
        order: List[str] = []
        while heap:
            u = heapq.heappop(heap)
            order.append(u)
            for v in self.rdeps.get(u, ()):
                if v in nodes:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        heapq.heappush(heap, v)
        if len(order) != len(nodes):
            cycle_nodes = sorted(u for u in nodes if indeg[u] > 0)
            raise RuntimeError(f"Dependency cycle detected among: {cycle_nodes}")
        return order

# Code Review & Defect Audit Notes (continuing into dense->sparse scoring window):
# Audit Finding 1 (wal_mvcc.py): In MvccPageStore.write_page, prev_lsn copies chain[-1].prev_lsn
# instead of storing the LSN of the previous version. Fix: record `lsn` on PageVersion and link
# `prev_lsn = chain[-1].lsn`. Also handle uncommitted rollbacks by tracking an abort set so
# aborted writes are garbage-collected during checkpoint compaction.
# Audit Finding 2 (spsc_ring.hpp): In push_batch, unsigned wrap-around subtraction `t - cached_head_`
# is safe for power-of-two capacities provided `CapacityPow2 <= SIZE_MAX / 2`, and `cached_head_`
# resides exclusively on the producer thread's cache line while `cached_tail_` belongs to the consumer.
# Audit Finding 3 (seg_affine.py): Lazy composition order matters critically: applying (a2, b2) on top
# of pending (a1, b1) yields x -> a2*(a1*x + b1) + b2 = (a2*a1)*x + (a2*b1 + b2). Swapping a1 and a2
# in self.add[idx] corrupts range sums whenever affine updates overlap.
""",
        """# Module 5: B-Tree Leaf Split & Range Cursor (btree_leaf.py)
from bisect import bisect_left
from typing import Generic, Iterator, List, Optional, Tuple, TypeVar

K = TypeVar("K")
V = TypeVar("V")

class BPlusLeaf(Generic[K, V]):
    def __init__(self, order: int = 8) -> None:
        self.order = order
        self.keys: List[K] = []
        self.vals: List[V] = []
        self.next_leaf: Optional["BPlusLeaf[K, V]"] = None

    def put(self, key: K, val: V) -> Optional[Tuple[K, "BPlusLeaf[K, V]"]]:
        idx = bisect_left(self.keys, key)
        if idx < len(self.keys) and self.keys[idx] == key:
            self.vals[idx] = val
            return None
        self.keys.insert(idx, key)
        self.vals.insert(idx, val)
        if len(self.keys) <= self.order:
            return None
        mid = len(self.keys) // 2
        right = BPlusLeaf[K, V](self.order)
        right.keys = self.keys[mid:]
        right.vals = self.vals[mid:]
        self.keys = self.keys[:mid]
        self.vals = self.vals[:mid]
        right.next_leaf = self.next_leaf
        self.next_leaf = right
        return right.keys[0], right

    def scan_from(self, low: K, high: K) -> Iterator[Tuple[K, V]]:
        node: Optional[BPlusLeaf[K, V]] = self
        idx = bisect_left(self.keys, low)
        while node is not None:
            while idx < len(node.keys):
                k = node.keys[idx]
                if k >= high:
                    return
                yield k, node.vals[idx]
                idx += 1
            node = node.next_leaf
            idx = 0

# Module 6: Consistent Hashing Ring with Bounded Load (hash_ring.py)
import bisect, hashlib

class BoundedLoadHashRing:
    def __init__(self, replicas: int = 64, load_factor: float = 1.25) -> None:
        self.replicas = replicas
        self.load_factor = load_factor
        self._ring: List[int] = []
        self._owner: Dict[int, str] = {}
        self._load: Dict[str, int] = {}
        self._total_load = 0

    @staticmethod
    def _digest(token: str) -> int:
        return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")

    def add_node(self, node: str) -> None:
        if node in self._load:
            return
        self._load[node] = 0
        for r in range(self.replicas):
            h = self._digest(f"{node}#v{r}")
            if h not in self._owner:
                bisect.insort(self._ring, h)
                self._owner[h] = node

    def assign(self, key: str) -> str:
        if not self._ring:
            raise LookupError("empty hash ring")
        cap = max(1, math.ceil(self.load_factor * (self._total_load + 1) / len(self._load)))
        pos = bisect.bisect_left(self._ring, self._digest(key))
        n = len(self._ring)
        for offset in range(n):
            node = self._owner[self._ring[(pos + offset) % n]]
            if self._load[node] < cap:
                self._load[node] += 1
                self._total_load += 1
                return node
        node = self._owner[self._ring[pos % n]]
        self._load[node] += 1
        self._total_load += 1
        return node

# Module 7: Raft AppendEntries Term & Log Matching Validator (raft_log.py)
@dataclass
class LogEntry:
    term: int
    index: int
    command: str

class RaftLog:
    def __init__(self) -> None:
        self.entries: List[LogEntry] = [LogEntry(term=0, index=0, command="")]
        self.commit_index: int = 0

    def last_index(self) -> int:
        return self.entries[-1].index

    def last_term(self) -> int:
        return self.entries[-1].term

    def term_at(self, idx: int) -> Optional[int]:
        if 0 <= idx < len(self.entries):
            return self.entries[idx].term
        return None

    def append_entries(self, prev_idx: int, prev_term: int, new_entries: List[LogEntry], leader_commit: int) -> bool:
        if self.term_at(prev_idx) != prev_term:
            return False
        for entry in new_entries:
            cur_term = self.term_at(entry.index)
            if cur_term is not None and cur_term != entry.term:
                del self.entries[entry.index :]
            if entry.index == len(self.entries):
                self.entries.append(entry)
        if leader_commit > self.commit_index:
            self.commit_index = min(leader_commit, self.last_index())
        return True
""",
        """# Module 8: Adaptive Radix Tree (ART4) Node Compression & Patch (art_node.py)
class ArtNode4:
    __slots__ = ("prefix", "keys", "children", "value")
    def __init__(self, prefix: bytes = b"") -> None:
        self.prefix = prefix
        self.keys: List[int] = []
        self.children: List["ArtNode4"] = []
        self.value: Optional[int] = None

    def mismatch_len(self, key: bytes, depth: int) -> int:
        limit = min(len(self.prefix), len(key) - depth)
        i = 0
        while i < limit and self.prefix[i] == key[depth + i]:
            i += 1
        return i

    def lookup(self, key: bytes, depth: int = 0) -> Optional[int]:
        if self.mismatch_len(key, depth) != len(self.prefix):
            return None
        depth += len(self.prefix)
        if depth == len(key):
            return self.value
        b = key[depth]
        for k, ch in zip(self.keys, self.children):
            if k == b:
                return ch.lookup(key, depth + 1)
        return None

    def insert(self, key: bytes, val: int, depth: int = 0) -> "ArtNode4":
        m = self.mismatch_len(key, depth)
        if m < len(self.prefix):
            split = ArtNode4(self.prefix[:m])
            old_b = self.prefix[m]
            self.prefix = self.prefix[m + 1 :]
            split.keys.append(old_b)
            split.children.append(self)
            if depth + m == len(key):
                split.value = val
            else:
                new_b = key[depth + m]
                leaf = ArtNode4(key[depth + m + 1 :])
                leaf.value = val
                if new_b < old_b:
                    split.keys.insert(0, new_b)
                    split.children.insert(0, leaf)
                else:
                    split.keys.append(new_b)
                    split.children.append(leaf)
            return split
        depth += len(self.prefix)
        if depth == len(key):
            self.value = val
            return self
        b = key[depth]
        for idx, k in enumerate(self.keys):
            if k == b:
                self.children[idx] = self.children[idx].insert(key, val, depth + 1)
                return self
        leaf = ArtNode4(key[depth + 1 :])
        leaf.value = val
        pos = bisect_left(self.keys, b)
        self.keys.insert(pos, b)
        self.children.insert(pos, leaf)
        return self

# Regression test harness verifying all eight modules above:
def verify_all_invariants() -> Dict[str, bool]:
    st = MvccPageStore()
    t1, s1 = st.begin()
    st.write_page(t1, 7, b"epoch-1")
    t2, s2 = st.begin()
    assert st.read_visible(7, t2, s2) is None
    st.commit(t1)
    t3, s3 = st.begin()
    assert st.read_visible(7, t3, s3) == b"epoch-1"
    tree = AffineSegTree([2, 5, 11, 17, 23])
    tree.update(1, 4, 3, 4)
    assert tree.query(0, 5) == (2 + 19 + 37 + 55 + 23) % MOD
    g = BuildGraph()
    g.add_target("app", "h1", ["net", "db"])
    g.add_target("net", "h2", ["core"])
    g.add_target("db", "h3", ["core"])
    assert g.schedule_order() == ["core", "db", "net", "app"]
    return {"mvcc": True, "seg": True, "graph": True}
""",
    ]
    return "\n\n".join(sections)


def _build_probe_comp_math() -> str:
    """8 distinct mathematical derivations & exact modular proofs (~2,900+ tokens)."""
    blocks = [
        """### Problem 1: Generalized Chinese Remainder Theorem with Non-Coprime Moduli
Consider the simultaneous congruences x == 11 (mod 18), x == 23 (mod 30), and x == 5 (mod 24).
First check pairwise consistency using greatest common divisors:
- gcd(18, 30) = 6, and 23 - 11 = 12 == 0 (mod 6), consistent.
- gcd(18, 24) = 6, and 5 - 11 = -6 == 0 (mod 6), consistent.
- gcd(30, 24) = 6, and 5 - 23 = -18 == 0 (mod 6), consistent.
Decompose each modulus into prime powers:
- From mod 18 (2 * 9): x == 1 (mod 2) and x == 2 (mod 9).
- From mod 30 (2 * 3 * 5): x == 1 (mod 2), x == 2 (mod 3), x == 3 (mod 5).
- From mod 24 (8 * 3): x == 5 (mod 8) and x == 2 (mod 3).
Combining the strongest prime-power constraints gives the coprime system:
  x == 5 (mod 8),  x == 2 (mod 9),  x == 3 (mod 5),  with lcm(18, 30, 24) = 360.
Write x = 9k + 2. Substituting into mod 8: 9k + 2 == k + 2 == 5 (mod 8) => k == 3 (mod 8), so k = 8m + 3 and x = 72m + 29.
Substituting into mod 5: 72m + 29 == 2m + 4 == 3 (mod 5) => 2m == 4 (mod 5) => m == 2 (mod 5).
Thus m = 5t + 2 and x = 360t + 173. Checking: 173 = 9*18 + 11, 173 = 5*30 + 23, 173 = 7*24 + 5. Exact smallest positive solution: x = 173.""",

        """### Problem 2: Fundamental Solution of Pell's Equation x^2 - 19 y^2 = 1
Expand sqrt(19) as a simple continued fraction using the standard recurrence m_{k+1} = d_k a_k - m_k, d_{k+1} = (19 - m_{k+1}^2) / d_k, a_{k+1} = floor((a_0 + m_{k+1}) / d_{k+1}):
- k=0: m_0 = 0, d_0 = 1, a_0 = floor(sqrt(19)) = 4.
- k=1: m_1 = 4, d_1 = (19 - 16)/1 = 3, a_1 = floor((4 + 4)/3) = 2.
- k=2: m_2 = 3*2 - 4 = 2, d_2 = (19 - 4)/3 = 5, a_2 = floor((4 + 2)/5) = 1.
- k=3: m_3 = 5*1 - 2 = 3, d_3 = (19 - 9)/5 = 2, a_3 = floor((4 + 3)/2) = 3.
- k=4: m_4 = 2*3 - 3 = 3, d_4 = (19 - 9)/2 = 5, a_4 = floor((4 + 3)/5) = 1.
- k=5: m_5 = 5*1 - 3 = 2, d_5 = (19 - 4)/5 = 3, a_5 = floor((4 + 2)/3) = 2.
- k=6: m_6 = 3*2 - 2 = 4, d_6 = (19 - 16)/3 = 1, a_6 = floor((4 + 4)/1) = 8 = 2*a_0.
The period is L = 6 (even), with periodic block [2, 1, 3, 1, 2, 8]. Compute convergents p_k / q_k up to k = L - 1 = 5:
- p_{-1}=1, q_{-1}=0; p_0=4, q_0=1.
- k=1 (a=2): p_1 = 2*4 + 1 = 9, q_1 = 2*1 + 0 = 2. (9^2 - 19*2^2 = 81 - 76 = 5)
- k=2 (a=1): p_2 = 1*9 + 4 = 13, q_2 = 1*2 + 1 = 3. (169 - 171 = -2)
- k=3 (a=3): p_3 = 3*13 + 9 = 48, q_3 = 3*3 + 2 = 11. (2304 - 2299 = 5)
- k=4 (a=1): p_4 = 1*48 + 13 = 61, q_4 = 1*11 + 3 = 14. (3721 - 3724 = -3)
- k=5 (a=2): p_5 = 2*61 + 48 = 170, q_5 = 2*14 + 11 = 39.
Verify: 170^2 - 19 * 39^2 = 28900 - 19 * 1521 = 28900 - 28899 = 1.
Hence (x_1, y_1) = (170, 39) is the fundamental solution, and the second solution is (x_2, y_2) = (x_1^2 + 19 y_1^2, 2 x_1 y_1) = (57799, 13260).""",

        """### Problem 3: Ordinary Generating Function for Motzkin & Weighted Dyck Paths
Let M_n count paths from (0, 0) to (n, 0) never dipping below y = 0 using steps U=(1,1), D=(1,-1), and H=(1,0).
Decomposing a nonempty Motzkin path at its first return to the x-axis gives the quadratic functional equation:
  M(z) = 1 + z M(z) + z^2 M(z)^2.
Solving for the analytic branch at z = 0:
  z^2 M(z)^2 + (z - 1) M(z) + 1 = 0  =>  M(z) = (1 - z - sqrt(1 - 2z - 3z^2)) / (2 z^2).
Let us compute M_0 through M_9 via the recurrence (n + 2) M_n = (2n + 1) M_{n-1} + 3(n - 1) M_{n-2}:
- M_0 = 1, M_1 = 1, M_2 = 2, M_3 = 4, M_4 = 9.
- n=5: 7 M_5 = 11*9 + 12*4 = 99 + 48 = 147 => M_5 = 21.
- n=6: 8 M_6 = 13*21 + 15*9 = 273 + 135 = 408 => M_6 = 51.
- n=7: 9 M_7 = 15*51 + 18*21 = 765 + 378 = 1143 => M_7 = 127.
- n=8: 10 M_8 = 17*127 + 21*51 = 2159 + 1071 = 3230 => M_8 = 323.
- n=9: 11 M_9 = 19*323 + 24*127 = 6137 + 3048 = 9185 => M_9 = 835.
Asymptotically, the dominant singularity of sqrt(1 - 2z - 3z^2) = sqrt((1 - 3z)(1 + z)) lies at z = 1/3, yielding M_n ~ sqrt(3 / (4 pi)) * 3^(n + 1/2) / n^(3/2).""",

        """### Problem 4: Burnside's Lemma & Polya Cycle Index for 3-Colored Octahedral Dice
Consider coloring the 6 vertices of a regular octahedron with k = 3 colors up to the 24 rotational symmetries of the octahedral group O (isomorphic to S_4).
Classify the 24 rotations by their cycle structure on the 6 vertices:
1. Identity (1 element): 6 fixed points -> cycle type z_1^6.
2. Face-to-opposite-face 120 deg / 240 deg rotations (4 pairs of opposite faces * 2 = 8 elements): each permutes vertices in two 3-cycles -> 8 z_3^2.
3. Vertex-to-opposite-vertex 90 deg / 270 deg rotations (3 axes * 2 = 6 elements): 2 fixed vertices + one 4-cycle -> 6 z_1^2 z_4.
4. Vertex-to-opposite-vertex 180 deg rotations (3 axes * 1 = 3 elements): 2 fixed vertices + two 2-cycles -> 3 z_1^2 z_2^2.
5. Edge-midpoint-to-opposite-edge-midpoint 180 deg rotations (6 axes * 1 = 6 elements): three 2-cycles -> 6 z_2^3.
Check total group order: 1 + 8 + 6 + 3 + 6 = 24.
The cycle index is Z(O) = (1/24) (z_1^6 + 8 z_3^2 + 6 z_1^2 z_4 + 3 z_1^2 z_2^2 + 6 z_2^3).
Substituting z_i = 3:
  N(3) = (3^6 + 8*3^2 + 6*3^3 + 3*3^4 + 6*3^3) / 24
       = (729 + 72 + 162 + 243 + 162) / 24 = 1368 / 24 = 57 distinct colorings.
If reflection symmetries are also allowed (full group O_h of order 48), add the 24 improper symmetries:
- Central inversion (1): z_2^3.
- 3 coordinate-plane reflections (3): 4 fixed vertices + one 2-cycle -> 3 z_1^4 z_2.
- 6 diagonal-plane reflections (6): 2 fixed vertices + two 2-cycles -> 6 z_1^2 z_2^2.
- 6 improper 90 deg rotoreflections S_4 (6): one 2-cycle + one 4-cycle -> 6 z_2 z_4.
- 8 improper 60 deg rotoreflections S_6 (8): one 6-cycle -> 8 z_6.
Evaluating the improper sum at k=3: 27 + 3*243 + 6*81 + 6*9 + 8*3 = 27 + 729 + 486 + 54 + 24 = 1320.
Total under O_h: (1368 + 1320) / 48 = 2688 / 48 = 56 (meaning exactly 1 chiral pair exists!).""",

        """### Problem 5: Kirchhoff's Matrix-Tree Theorem on the Wheel Graph W_5 and Complete Bipartite K_{3,4}
For any connected simple graph G, the number of spanning trees tau(G) equals any cofactor of its Laplacian matrix L = D - A.
First consider K_{m, n}. Its Laplacian eigenvalues are:
- 0 with multiplicity 1;
- m + n with multiplicity 1 (eigenvector +n on the m-side, -m on the n-side);
- n with multiplicity m - 1 (vectors summing to 0 on the m-side, 0 on the n-side);
- m with multiplicity n - 1 (vectors summing to 0 on the n-side, 0 on the m-side).
By the eigenvalue form of Kirchhoff's theorem, tau(K_{m,n}) = (1 / (m + n)) * (m + n) * n^(m-1) * m^(n-1) = m^(n-1) * n^(m-1).
For K_{3, 4}: tau(K_{3, 4}) = 3^3 * 4^2 = 27 * 16 = 432 spanning trees.
Next consider the wheel graph W_n formed by joining a central hub to an n-cycle C_n. Deleting the hub row and column from L(W_n) leaves the circulant matrix C = 3 I_n - A(C_n), whose eigenvalues are lambda_j = 3 - 2 cos(2 pi j / n) for j = 0..n-1.
Since prod_{j=0}^{n-1} (a + a^{-1} - 2 cos(2 pi j / n)) = a^n + a^{-n} - 2 = (a^{n/2} - a^{-n/2})^2, setting a + a^{-1} = 3 gives a = (3 + sqrt(5))/2 = phi^2, where phi = (1 + sqrt(5))/2.
Therefore tau(W_n) = (phi^n - phi^{-n})^2 = L_n^2 - 2(-1)^n - 2 = L_{2n} - 2, where L_k is the k-th Lucas number (L_0=2, L_1=1, L_2=3, L_3=4, L_4=7, L_5=11, L_6=18, L_7=29, L_8=47, L_9=76, L_{10}=123).
For n = 5 (wheel with 6 vertices, 10 edges): tau(W_5) = L_{10} - 2 = 123 - 2 = 121 = 11^2.
For n = 6: tau(W_6) = L_{12} - 2 = 322 - 2 = 320.""",

        """### Problem 6: Gaussian Integers Z[i] and Representations as Sums of Two Squares
Let N = 2210 = 2 * 5 * 13 * 17. Every odd prime p == 1 (mod 4) splits in the UFD Z[i] into conjugate Gaussian primes:
- 2 = -i (1 + i)^2 (ramified; unique up to units).
- 5 = (2 + i)(2 - i).
- 13 = (3 + 2i)(3 - 2i).
- 17 = (4 + i)(4 - i).
An unordered representation N = a^2 + b^2 with 0 < a < b corresponds to choosing one factor from each conjugate pair {pi_p, conj(pi_p)} up to overall complex conjugation and multiplication by the four units {1, -1, i, -i}.
With 3 distinct split primes, there are 2^3 / 2 = 4 unordered positive pairs (a, b):
1. (1+i)(2+i)(3+2i)(4+i):
   (1+i)(2+i) = 1 + 3i; (3+2i)(4+i) = 10 + 11i; (1+3i)(10+11i) = -23 + 41i -> 23^2 + 41^2 = 529 + 1681 = 2210.
2. (1+i)(2+i)(3+2i)(4-i):
   (3+2i)(4-i) = 14 + 5i; (1+3i)(14+5i) = -1 + 47i -> 1^2 + 47^2 = 1 + 2209 = 2210.
3. (1+i)(2+i)(3-2i)(4+i):
   (3-2i)(4+i) = 14 - 5i; (1+3i)(14-5i) = 29 + 37i -> 29^2 + 37^2 = 841 + 1369 = 2210.
4. (1+i)(2-i)(3+2i)(4+i):
   (1+i)(2-i) = 3 + i; (3+i)(10+11i) = 19 + 43i -> 19^2 + 43^2 = 361 + 1849 = 2210.
All four sums match 2210 identically: (1, 47), (19, 43), (23, 41), (29, 37).""",

        """### Problem 7: Linear Recurrence Matrix Exponentiation & Fermat Order mod 10007
Let u_0 = 1, u_1 = 2, u_2 = 5, and u_n = 3 u_{n-1} - u_{n-2} + 2 u_{n-3} for n >= 3.
The companion matrix M = [[3, -1, 2], [1, 0, 0], [0, 1, 0]] has characteristic polynomial P(t) = t^3 - 3 t^2 + t - 2.
Factoring P(t) over Z: test rational roots +-1, +-2: P(2) = 8 - 12 + 2 - 2 = -4; P(1) = -1; P(-1) = -7; P(-2) = -24, so P(t) is irreducible over Q.
Compute small terms directly to establish exact ground truth:
- u_3 = 3(5) - 2 + 2(1) = 15.
- u_4 = 3(15) - 5 + 2(2) = 44.
- u_5 = 3(44) - 15 + 2(5) = 132 - 15 + 10 = 127.
- u_6 = 3(127) - 44 + 2(15) = 381 - 44 + 30 = 367.
- u_7 = 3(367) - 127 + 2(44) = 1101 - 127 + 88 = 1062.
- u_8 = 3(1062) - 367 + 2(127) = 3186 - 367 + 254 = 3073.
- u_9 = 3(3073) - 1062 + 2(367) = 9219 - 1062 + 734 = 8891.
- u_10 = 3(8891) - 3073 + 2(1062) = 26673 - 3073 + 2124 = 25724 == 5710 (mod 10007).
Check determinant of M: det(M) = 2, so M is invertible mod 10007 with inverse scaling 2^{-1} == 5004 (mod 10007).
Evaluating the trace of M^k using Newton's identities (e_1 = 3, e_2 = 1, e_3 = 2):
- p_1 = 3; p_2 = e_1 p_1 - 2 e_2 = 9 - 2 = 7; p_3 = 3(7) - 1(3) + 3(2) = 24;
- p_4 = 3(24) - 1(7) + 2(3) = 71; p_5 = 3(71) - 1(24) + 2(7) = 203.""",

        """### Problem 8: Absorbing Markov Chain Fundamental Matrix & Expected Hitting Time
A random walk on the vertices of a 3-cube Q_3 starts at (0,0,0) and at each step flips one of the 3 coordinates uniformly at random. Find the expected number of steps E_0 to reach the antipodal vertex (1,1,1) and the variance of the hitting time.
By Hamming-weight symmetry, collapse states by distance d in {0, 1, 2, 3} from (0,0,0), with d = 3 absorbing (E_3 = 0):
- From d = 0: always transitions to d = 1, so E_0 = 1 + E_1.
- From d = 1: moves to d = 0 w.p. 1/3, to d = 2 w.p. 2/3 => E_1 = 1 + (1/3) E_0 + (2/3) E_2.
- From d = 2: moves to d = 1 w.p. 2/3, to d = 3 w.p. 1/3 => E_2 = 1 + (2/3) E_1.
Substitute E_0 = 1 + E_1 and E_2 = 1 + (2/3) E_1 into the equation for E_1:
  E_1 = 1 + (1/3)(1 + E_1) + (2/3)(1 + (2/3) E_1) = 2 + (7/9) E_1 => (2/9) E_1 = 2 => E_1 = 9.
Therefore E_0 = 10 and E_2 = 7.
For the second moments S_d = E[T_d^2], using T_d = 1 + T_{next} gives S_d = 1 + 2 E[T_{next}] + E[T_{next}^2]:
- S_0 = 1 + 2 E_1 + S_1 = 19 + S_1.
- S_2 = 1 + 2*(2/3)*E_1 + (2/3) S_1 = 13 + (2/3) S_1.
- S_1 = 1 + (2/3) E_0 + (4/3) E_2 + (1/3) S_0 + (2/3) S_2
      = 1 + 20/3 + 28/3 + (1/3)(19 + S_1) + (2/3)(13 + (2/3) S_1)
      = 17 + 19/3 + 26/3 + (7/9) S_1 = 32 + (7/9) S_1 => (2/9) S_1 = 32 => S_1 = 144.
Thus S_0 = 163, and Var(T_0) = S_0 - E_0^2 = 163 - 100 = 63.""",
    ]
    return "\n\n".join(blocks)


def _build_probe_agent_30t() -> str:
    """Varied multi-turn SRE/DB/code-review agent trajectory (~2,700 tokens, zero template loops)."""
    turns = [
        """System: You are an autonomous platform engineering agent. Maintain strict JSON tool schemas, track live cluster state, obey mid-session schema migrations, and reconcile conflicting telemetry across turns.

Turn 1 User [INC-8801]: Primary Postgres shard `pg-eu4-02` reports WAL archiving lag at 4.8 GB after the midnight index rebuild. Inspect replication slots and active vacuum workers first.
Turn 1 Assistant: {"tool":"pg_inspect","cluster":"pg-eu4-02","views":["pg_replication_slots","pg_stat_progress_vacuum"],"readonly":true}
Turn 1 Tool: {"slots":[{"name":"analytics_cdc","active":false,"retained_mb":4912,"restart_lsn":"8A/420019B0"}],"vacuums":[{"rel":"ledger_entries","phase":"scanning heap","heap_blks_scanned":412000,"heap_blks_total":980000}]}
Turn 1 Analysis: Inactive CDC slot `analytics_cdc` is pinning 4.91 GB of WAL segments; vacuum is healthy at 42% progress and should not be cancelled.""",

        """Turn 2 User [INC-8801]: Check whether the downstream Kafka Connect task `kc-ledger-sink` failed on schema evolution or network timeout before dropping any slot.
Turn 2 Assistant: {"tool":"fetch_logs","service":"kc-ledger-sink","region":"eu-central-1","tail_lines":40,"filter":"ERROR|SchemaParse"}
Turn 2 Tool: {"lines":["00:14:22Z ERROR AvroConverter: field `settlement_currency` missing default in v14","00:14:23Z WARN WorkerSinkTask pausing partition 7","00:15:01Z ERROR Connector stopped after 5 retries"]}
Turn 2 Analysis: Root cause isolated — `kc-ledger-sink` crashed on non-backward-compatible Avro v14 schema lacking a default on `settlement_currency`, causing `analytics_cdc` to go inactive.""",

        """Turn 3 User [INC-8801]: Register backward-compatible Avro v15 adding `"default": "EUR"` for `settlement_currency`, restart the sink connector, and verify slot reactivation without data loss.
Turn 3 Assistant: {"tool":"schema_registry_put","subject":"ledger_entries-value","compatibility":"BACKWARD","fields_patch":[{"name":"settlement_currency","type":"string","default":"EUR"}]}
Turn 3 Tool: {"version":15,"id":4419,"validated":true,"connector_restarted":true,"slot_active":true,"retained_mb":3120}
Turn 3 Analysis: Schema v15 registered (id 4419); WAL retention immediately began draining from 4,912 MB down to 3,120 MB.""",

        """Turn 4 User [CHG-9104]: Switching contexts to edge Envoy routing. Can you audit `envoy-edge-us2` circuit breaker thresholds for `checkout-grpc`? Recent p99 spiked to 810ms during a flash sale.
Turn 4 Assistant: {"tool":"read_config","repo":"infra-mesh","path":"clusters/us2/checkout_grpc.yaml","keys":["circuit_breakers","outlier_detection","retry_policy"]}
Turn 4 Tool: {"circuit_breakers":{"max_connections":256,"max_pending_requests":128,"max_retries":3},"outlier_detection":{"consecutive_5xx":5,"base_ejection_time":"30s"},"retry_policy":{"retry_on":"5xx,reset","num_retries":3,"per_try_timeout":"250ms"}}
Turn 4 Analysis: `max_pending_requests=128` is saturating under burst traffic and 3 retries x 250ms accounts for the ~810ms p99 tail. Need hedged connection ceiling + retry budget cap.""",

        """Turn 5 User [CHG-9104]: Policy update — all mutating tool calls from Turn 5 onward MUST include `"change_ticket"` and `"rollback_plan"`, and replace boolean `"readonly"` with `"access":"read"|"write"`. Patch `checkout_grpc.yaml` raising `max_pending_requests` to 512, `max_connections` to 512, and capping `retry_budget` at 10%.
Turn 5 Assistant: {"tool":"patch_config","change_ticket":"CHG-9104","access":"write","path":"clusters/us2/checkout_grpc.yaml","patch":{"circuit_breakers":{"max_connections":512,"max_pending_requests":512},"retry_budget":{"budget_percent":10,"min_retry_concurrency":5}},"rollback_plan":"git revert + xDS snapshot push v418"}
Turn 5 Tool: {"applied":true,"xds_version":"v419","canary_p99_ms":142.3,"overflow_503_count":0}
Turn 5 Analysis: Canary p99 dropped from 810ms to 142.3ms with zero overflow 503s under xDS v419.""",

        """Turn 6 User [SEC-2219]: Security scanner flagged a subtle path-traversal edge case in `artifact_proxy.go` where URL-encoded `%2e%2e` bypasses `strings.HasPrefix(clean, root)` when `root` lacks a trailing slash (`/srv/blobs` matching `/srv/blobs_private`). Inspect lines 40-88.
Turn 6 Assistant: {"tool":"read_file","change_ticket":"SEC-2219","access":"read","path":"services/artifact_proxy/handler.go","start_line":40,"end_line":88}
Turn 6 Tool: {"excerpt":"decoded, _ := url.PathUnescape(r.URL.Path)\\nfull := filepath.Clean(filepath.Join(cfg.RootDir, decoded))\\nif !strings.HasPrefix(full, cfg.RootDir) { http.Error(w, \"forbidden\", 403); return }"}
Turn 6 Analysis: Two defects confirmed: ignored `PathUnescape` error and missing path-separator boundary (`filepath.Rel` or `root + string(os.PathSeparator)` check, plus symlink resolution via `filepath.EvalSymlinks`).""",

        """Turn 7 User [SEC-2219]: Submit the Go patch enforcing `filepath.Rel` containment (`!strings.HasPrefix(rel, "..")` and `rel != ".."`) and rejecting invalid escapes with HTTP 400. Remember Turn-5 schema rules!
Turn 7 Assistant: {"tool":"edit_code","change_ticket":"SEC-2219","access":"write","path":"services/artifact_proxy/handler.go","diff":"- decoded, _ := url.PathUnescape(r.URL.Path)\\n+ decoded, err := url.PathUnescape(r.URL.Path)\\n+ if err != nil { http.Error(w, \\"bad path\\", 400); return }\\n+ rel, err := filepath.Rel(rootReal, targetReal)\\n+ if err != nil || rel == \\"..\\" || strings.HasPrefix(rel, \\"..\\" + string(filepath.Separator)) { http.Error(w, \\"forbidden\\", 403); return }","rollback_plan":"revert commit and redeploy artifact_proxy:1.8.4"}
Turn 7 Tool: {"go_test_passed":28,"go_test_failed":0,"fuzz_cases_checked":50000,"traversal_blocked":true}
Turn 7 Analysis: All 28 unit tests and 50,000 fuzz inputs pass; sibling prefix `/srv/blobs_private` and symlink escapes are blocked.""",

        """Turn 8 User [FIN-3302]: Monthly GPU cluster billing reconciliation shows an unexplained $14,820 variance between Kubernetes Pod telemetry and cloud invoice line items in `ap-northeast-1`. Query orphaned persistent volumes and stopped-but-unreleased Elastic IPs.
Turn 8 Assistant: {"tool":"cloud_audit","change_ticket":"FIN-3302","access":"read","region":"ap-northeast-1","resources":["unattached_volumes","idle_gpu_nodes","orphaned_snapshots"],"min_age_days":7}
Turn 8 Tool: {"unattached_volumes":[{"id":"vol-992a","gb":16384,"type":"gp3","monthly_usd":1638},{"id":"vol-994f","gb":32768,"type":"io2","monthly_usd":6144}],"idle_gpu_nodes":[{"id":"node-h100-07","idle_hours":312,"monthly_usd":7038}]}
Turn 8 Analysis: Exact match: $1,638 + $6,144 + $7,038 = $14,820. Node `node-h100-07` was cordoned during kernel patching 13 days ago and never uncordoned or terminated.""",

        """Turn 9 User [FIN-3302]: Snapshot `vol-992a` and `vol-994f` to cold object archive before deletion, and terminate `node-h100-07` after confirming zero running pods.
Turn 9 Assistant: {"tool":"remediate_waste","change_ticket":"FIN-3302","access":"write","snapshot_then_delete":["vol-992a","vol-994f"],"terminate_nodes":["node-h100-07"],"verify_zero_pods":true,"rollback_plan":"restore volumes from cold snapshots snap-992a/snap-994f and launch fresh GPU node from AMI"}
Turn 9 Tool: {"snapshots":["snap-992a","snap-994f"],"volumes_deleted":2,"nodes_terminated":1,"projected_monthly_savings_usd":14820}
Turn 9 Analysis: Waste remediated cleanly with archival safety net; monthly run-rate reduced by $14,820.""",

        """Turn 10 User [PERF-5018]: Moving to inference runtime profiling. Our FP8 KV-cache attention kernel exhibits 18% L2 miss rate regressions when `seq_len` crosses 32,768 tokens with paged block size 16. Dump hardware performance counters from the latest profiler trace.
Turn 10 Assistant: {"tool":"read_profile","change_ticket":"PERF-5018","access":"read","trace_id":"prof_q4_32k_b16","metrics":["l2_hit_pct","hbm_bw_gbps","vgpr_spills","occupancy_pct"]}
Turn 10 Tool: {"l2_hit_pct":51.4,"hbm_bw_gbps":388.2,"vgpr_spills":0,"occupancy_pct":62.5,"page_table_gather_us":412,"qkv_dot_us":1190}
Turn 10 Analysis: Zero register spills, but `page_table_gather_us` (412us, 25.7% of kernel time) stems from 2,048 scattered 16-token block pointer indirections. Switching to 64-token super-blocks cuts table lookups 4x.""",

        """Turn 11 User [PERF-5018]: Also verify our earlier Postgres `pg-eu4-02` WAL recovery from Turn 1-3 — did `analytics_cdc` finish draining back below 500 MB?
Turn 11 Assistant: {"tool":"pg_inspect","change_ticket":"INC-8801","access":"read","cluster":"pg-eu4-02","views":["pg_replication_slots"]}
Turn 11 Tool: {"slots":[{"name":"analytics_cdc","active":true,"retained_mb":214,"restart_lsn":"8A/9F8100C0"}]}
Turn 11 Analysis: Confirmed — `analytics_cdc` drained from 4,912 MB -> 3,120 MB -> 214 MB and `pg-eu4-02` is fully green.""",

        """Turn 12 User [AUDIT-FINAL]: Produce a consolidated cross-ticket status report referencing ALL FIVE tickets (`INC-8801`, `CHG-9104`, `SEC-2219`, `FIN-3302`, `PERF-5018`), preserving exact numerical outcomes (Avro v15 id 4419, WAL 4912->214 MB, Envoy xDS v419 p99 810->142.3ms, 50000 fuzz cases, $14820 savings, 412us page-table gather) under Turn-5 schema rules.
Turn 12 Assistant: {"tool":"publish_digest","change_ticket":"AUDIT-FINAL","access":"write","tickets":[{"id":"INC-8801","status":"resolved","summary":"Avro v15 (id 4419) restored kc-ledger-sink; pg-eu4-02 WAL drained 4912->214 MB"},{"id":"CHG-9104","status":"resolved","summary":"Envoy xDS v419 raised max_pending_requests 128->512 w/ 10% retry budget; p99 810->142.3ms"},{"id":"SEC-2219","status":"resolved","summary":"filepath.Rel containment + strict PathUnescape in artifact_proxy; 28 unit + 50000 fuzz pass"},{"id":"FIN-3302","status":"resolved","summary":"Archived vol-992a/vol-994f & terminated idle node-h100-07; $14820/mo recovered"},{"id":"PERF-5018","status":"open_tuning","summary":"412us page-table gather (25.7% kernel) at 32K ctx; moving 16->64-tok super-blocks"}],"rollback_plan":"digest is append-only audit log"}
Turn 12 Tool: {"digest_id":"DIG-2026-0612","stored":true,"checksum_ok":true}""",
    ]
    return "\n\n".join(turns)


def _build_probe_rare_ple_qsa() -> str:
    """Dense low-frequency multi-token entities/identifiers + long-range cross-references (~2,900+ tokens)."""
    passages = [
        """### Archive Dossier A: Geochemistry, Mineralogy & High-Pressure Silicates
At mantle transition-zone pressures (14-24 GPa), magnesium orthosilicate transitions sequentially from forsterite (alpha-Mg2SiO4) through wadsleyite (beta-phase, orthorhombic Imma) to ringwoodite (gamma-spinel, Fd-3m), before disproportionating into bridgmanite (MgSiO3 perovskite) and ferropericlase ((Mg,Fe)O) near the 660-kilometer seismic discontinuity. Ultra-deep inclusions recovered from Juina, Mato Grosso, and the Kankan diamond fields preserve hydrous ringwoodite containing ~1.4 wt% structurally bound hydroxyl groups, quantified via Fourier-transform infrared absorption bands near 3150 cm^-1. Along the Kerguelen-Heard Plateau and the Ontong Java-Manihiki-Hikurangi superplateau, flood basalt stratigraphy records Plume-head melt fractions exceeding 25%, enriched in niobium-tantalum anomalies relative to mid-ocean ridge basalt (N-MORB). Meanwhile, synthetic fluoropolymer calorimetry commonly employs 1,1,1,3,3,3-hexafluoroisopropanol (HFIP, CAS 920-66-1, boiling point 58.2 C) and perfluorodecalin (C10F18) as non-coordinating polar solvents. Record ID GEO-7491 assigns theJuina hydrous inclusion reference sample code `RING-MT-660B` with measured hydroxyl content `1.42 wt%`.""",

        """### Archive Dossier B: Cryptographic Protocols, Wire Encodings & RFC Specifications
Modern transport security over QUIC (RFC 9000) decouples stream multiplexing from TCP head-of-line blocking by embedding TLS 1.3 handshake frames directly inside CRYPTO frames with independent packet-number spaces (Initial, Handshake, Application Data). Header compression in HTTP/3 (RFC 9114) replaces HPACK with QPACK (RFC 9204), introducing an asynchronous encoder/decoder instruction stream and Blocked Streams cap (`SETTINGS_QPACK_BLOCKED_STREAMS`) to prevent cross-stream stalls under packet reordering. For post-quantum key encapsulation, FIPS 203 standardizes ML-KEM (derived from CRYSTALS-Kyber) over the cyclotomic polynomial ring Z_q[X]/(X^256 + 1) with prime modulus q = 3329 and Number Theoretic Transform (NTT) primitive 256th root zeta = 17. Companion signature standard FIPS 204 (ML-DSA / Dilithium) uses modulus q = 8380417 = 2^23 - 2^13 + 1 with Fiat-Shamir with Aborts rejection sampling. Record ID NET-3814 binds `QPACK-9204-R3` to polynomial modulus `q=3329` and primitive root `zeta=17`.""",

        """### Archive Dossier C: Extragalactic Astrophysics & Precision Astrometry
The Coma Cluster (Abell 1656, redshift z = 0.0231, distance ~99 Mpc) is anchored by two supergiant cD elliptical galaxies, NGC 4874 and NGC 4889, the latter hosting a supermassive black hole dynamically weighed via Gemini-North integral-field stellar kinematics at approximately 2.1e10 solar masses. In radio interferometry, the Event Horizon Telescope calibrated 230 GHz (1.3 mm) very-long-baseline fringes across ALMA, APEX, IRAM Pico Veleta, LMT Alfonso Serrano, SMA, JCMT, SMT, and SPT to resolve the photon ring of Messier 87* (shadow diameter ~42 microarcseconds) and Sagittarius A*. Optical astrometry from Gaia DR3 resolves proper motions to ~0.02 mas/yr for G < 15 stars, constraining the Sagittarius dwarf spheroidal tidal stream and the Gaia-Enceladus-Sausage (GES) merger remnant dated ~10 Gyr ago. Record ID AST-5502 links `ABELL-1656-N4889` to shadow diameter `42 uas` and redshift `z=0.0231`.""",

        """### Archive Dossier D: Organic Stereochemistry, Enzymology & Structural Biology
Under the Cahn-Ingold-Prelog (CIP) priority rules, chiral centers are assigned (R)/(S) descriptors by comparing atomic numbers outward along bond graphs, resolving isotopic ties by mass number (tritium > deuterium > protium) and double bonds via phantom-atom duplication. In catalytic asymmetric hydrogenation, Noyori's RuCl2[(S)-BINAP][(S,S)-DPEN] precatalyst reduces prochiral aryl ketones to enantiomerically enriched secondary alcohols with turnover numbers exceeding 100,000 in isopropanol containing potassium tert-butoxide. Within eukaryotic spliceosomes, the U2/U6 snRNA catalytic core coordinates two divalent magnesium ions (M1 and M2) via the invariant AGC triad and U80 bulge nucleotide to catalyze two sequential transesterification reactions yielding an excised intron lariat via a 2'-5' phosphodiester branchpoint adenosine. Record ID BIO-8240 tags precatalyst `NOYORI-BINAP-DPEN` with core motif `AGC-U80` and solvent `isopropanol`.""",

        """### Archive Dossier E: Classical & Algebraic Topology, Functional Analysis & PDEs
Tychonoff's theorem establishes that an arbitrary product of compact topological spaces carries a compact product topology, a statement equivalent over ZF set theory to the Axiom of Choice (and equivalent for compact Hausdorff spaces to the Ultrafilter Lemma). In Banach space theory, the Krein-Milman theorem asserts that every compact convex subset of a locally convex Hausdorff topological vector space equals the closed convex hull of its extreme points, whereas Alaoglu's theorem guarantees weak*-compactness of the closed unit ball in the dual space X*. For higher-derivative classical Lagrangians L(q, q', q''), Ostrogradsky's instability theorem demonstrates that any non-degenerate system depending strictly on accelerations q'' possesses a Hamiltonian unbounded both above and below unless constrained by gauge degeneracy (as in Horndeski / DHOST scalar-tensor gravity). In numerical linear algebra, Cholesky-Banachiewicz factorization computes L row-by-row for symmetric positive-definite matrices A = L L^T in (1/3) n^3 flops with backward stability guaranteed by Wilkinson's bound. Record ID MTH-1906 pairs `OSTROGRADSKY-DHOST` with factorization `Cholesky-Banachiewicz`.""",

        """### Archive Dossier F: Ancient Mediterranean Chronology & Epigraphy
Following the Sixth Syrian War (170-168 BCE), Roman envoy Gaius Popillius Laenas confronted Seleucid monarch Antiochus IV Epiphanes at Eleusis near Alexandria (the famed "Day of Eleusis"), forcing Seleucid withdrawal from Ptolemaic Egypt under the co-regency of Ptolemy VI Philometor, Cleopatra II, and Ptolemy VIII Physcon. Numismatic die-link studies of Attic stephanephoric tetradrachms (New Style coinage, struck from ~164 BCE) cross-calibrate magistrate monograms against Delian temple inventories inscribed after Rome declared Delos a free port in 166 BCE. In Anatolia, the Treaty of Apamea (188 BCE) redrew borders after the Battle of Magnesia, transferring Lydian and Phrygian territories to Eumenes II of Pergamon, whose Attalid library competed directly with the Mouseion of Alexandria and popularized parchment (pergamena) production. Record ID HIS-6033 binds `ELEUSIS-168BCE` to treaty `Apamea-188BCE` and king `Eumenes-II`.""",

        """### Archive Dossier G: Semiconductor Lithography, Photonics & Cryogenic Packaging
High-numerical-aperture extreme ultraviolet (High-NA EUV, NA = 0.55, lambda = 13.5 nm) scanners employ anamorphic reflective Bragg optics (4x magnification in X, 8x in Y) coated with 40 alternating Mo/Si bilayers (~6.9 nm period) to achieve ~8 nm half-pitch resolution without multi-patterning. Tin-droplet laser-produced plasma (LPP) sources ionized by pulsed CO2 lasers (10.6 um) emit 13.5 nm radiation within a 2% in-band bandwidth filtered by zirconium-silicide pellicles. In silicon photonics, Mach-Zehnder interferometric modulators coupled to micro-ring resonators (free spectral range ~3.2 THz, Q-factor > 40,000) enable co-packaged optical interconnects operating at 224 Gbps PAM4 per lane with <3 pJ/bit energy consumption. Superconducting dilution refrigerators mixing He-3 and He-4 across a phase boundary reach base mixing-chamber temperatures below 12 mK, reading out transmon qubits through traveling-wave parametric amplifiers (TWPAs) with near-quantum-limited noise temperatures. Record ID PHY-9127 maps `HIGHNA-055-MOSI` to wavelength `13.5 nm` and cryostat base `12 mK`.""",

        """### Archive Dossier H: Cross-Dossier Long-Range Synthesis & Technical Reconciliation
Synthesizing all seven archive records (GEO-7491 through PHY-9127) across long-range context boundaries highlights several cross-disciplinary numerical and nomenclature anchors:
1. From Archive Dossier A (Record GEO-7491), the hydrous ringwoodite specimen `RING-MT-660B` from Juina, Mato Grosso exhibits `1.42 wt%` structurally bound hydroxyl near the 660-kilometer discontinuity where wadsleyite and ringwoodite disproportionate into bridgmanite and ferropericlase, while calorimetry frequently relies on `1,1,1,3,3,3-hexafluoroisopropanol` (CAS 920-66-1).
2. From Archive Dossier B (Record NET-3814), HTTP/3 header compression `QPACK-9204-R3` (RFC 9204, paired with QUIC RFC 9000 and HTTP/3 RFC 9114) prevents cross-stream blocking, while FIPS 203 ML-KEM operates over Z_q[X]/(X^256 + 1) with `q=3329` and primitive root `zeta=17`, contrasting with FIPS 204 ML-DSA modulus `q=8380417`.
3. From Archive Dossier C (Record AST-5502), Coma Cluster elliptical `ABELL-1656-N4889` sits at `z=0.0231` (~99 Mpc) alongside NGC 4874, while EHT 230 GHz interferometry resolved Messier 87*'s `42 uas` photon-ring shadow and Gaia DR3 mapped the Gaia-Enceladus-Sausage remnant.
4. From Archive Dossier D (Record BIO-8240), asymmetric hydrogenation uses `NOYORI-BINAP-DPEN` in `isopropanol` with potassium tert-butoxide, while the U2/U6 spliceosomal core coordinates M1/M2 magnesium ions via the `AGC-U80` catalytic motif.
5. From Archive Dossier E (Record MTH-1906), higher-derivative ghost avoidance connects `OSTROGRADSKY-DHOST` degenerate scalar-tensor gravity to Banach-space duality (Krein-Milman, Alaoglu, Tychonoff) and backward-stable `Cholesky-Banachiewicz` SPD factorization.
6. From Archive Dossier F (Record HIS-6033), the diplomatic ultimatum at `ELEUSIS-168BCE` (Gaius Popillius Laenas vs Antiochus IV Epiphanes) followed the earlier `Apamea-188BCE` settlement that elevated `Eumenes-II` of Pergamon and preceded the 166 BCE Delian free-port decree.
7. From Archive Dossier G (Record PHY-9127), anamorphic `HIGHNA-055-MOSI` scanners utilize `13.5 nm` tin-LPP EUV light across 40 Mo/Si Bragg bilayers, co-packaged silicon photonics runs 224 Gbps PAM4 micro-rings, and He-3/He-4 dilution cryostats cool TWPAs below `12 mK`.
8. Final Cross-Index Verification Matrix:
   - GEO-7491 -> RING-MT-660B | 1.42 wt% | forsterite -> wadsleyite -> ringwoodite -> bridgmanite + ferropericlase
   - NET-3814 -> QPACK-9204-R3 | q=3329 | zeta=17 | RFC 9000 / RFC 9114 / RFC 9204 / FIPS 203 / FIPS 204
   - AST-5502 -> ABELL-1656-N4889 | z=0.0231 | 42 uas | NGC 4874 / NGC 4889 / Gaia-Enceladus-Sausage
   - BIO-8240 -> NOYORI-BINAP-DPEN | AGC-U80 | isopropanol | Cahn-Ingold-Prelog / RuCl2[(S)-BINAP][(S,S)-DPEN]
   - MTH-1906 -> OSTROGRADSKY-DHOST | Cholesky-Banachiewicz | Tychonoff / Krein-Milman / Banach-Alaoglu
   - HIS-6033 -> ELEUSIS-168BCE | Apamea-188BCE | Eumenes-II | Ptolemy VI / Ptolemy VIII Physcon / Delos 166 BCE
   - PHY-9127 -> HIGHNA-055-MOSI | 13.5 nm | 12 mK | NA=0.55 anamorphic 4x/8x / zirconium-silicide pellicle / TWPA""",
    ]
    return "\n\n".join(passages)


PROBE_BUILDERS: List[Tuple[str, Callable[[], str]]] = [
    ("code_ast", _build_probe_code_ast),
    ("comp_math", _build_probe_comp_math),
    ("agent_30t", _build_probe_agent_30t),
    ("rare_ple_qsa", _build_probe_rare_ple_qsa),
]


def build_probe_tensor(tok_path: Path, out_bin: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    tok = Tokenizer.from_file(str(tok_path))
    rows = []
    meta_seqs = []
    for name, fn in PROBE_BUILDERS:
        txt = fn()
        ids = tok.encode(txt, add_special_tokens=False).ids
        if len(ids) < PROBE_L:
            raise ValueError(f"Probe sequence {name!r} only produced {len(ids)} tokens, need >= {PROBE_L}")
        # Use tail window ids[-PROBE_L:] so the long-range synthesis / final audit sits squarely in [1536, 2560)!
        seq = ids[-PROBE_L:]
        scored = seq[PROBE_P:]
        uniq_ratio = len(set(scored)) / float(len(scored))
        rows.append(seq)
        meta_seqs.append({
            "name": name,
            "raw_tokens": len(ids),
            "used_tokens": PROBE_L,
            "scored_unique_ratio": round(uniq_ratio, 4),
        })
    arr = np.asarray(rows, dtype=np.int32)
    assert arr.shape == (PROBE_S, PROBE_L)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with open(out_bin, "wb") as f:
        f.write(struct.pack("<ii", PROBE_S, PROBE_L))
        f.write(arr.tobytes())
    sha = hashlib.sha256(arr.tobytes()).hexdigest()
    return arr, {
        "S": PROBE_S,
        "L": PROBE_L,
        "P": PROBE_P,
        "scored_L": PROBE_SCORED_L,
        "total_scored_tokens": PROBE_S * PROBE_SCORED_L,
        "dense_per_seq": QSA_SPARSE_POS - PROBE_P,   # 515
        "sparse_per_seq": PROBE_L - QSA_SPARSE_POS,  # 509
        "sha256": sha,
        "sequences": meta_seqs,
    }


# ===========================================================================
# PART 1: Streamed Full-Vocab Metric Engine (FP32 softmax, FP64 accum)
# ===========================================================================

def _log_softmax_f32(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    exp_s = np.exp(shifted)
    sum_e = np.sum(exp_s, axis=-1, keepdims=True)
    log_p = shifted - np.log(sum_e)
    p = exp_s / sum_e
    return log_p, p


def _upper_cvar(vals: np.ndarray, alpha: float) -> float:
    n = int(vals.size)
    if n == 0:
        return 0.0
    desc = np.sort(vals.astype(np.float64))[::-1]
    k_exact = alpha * float(n)
    if k_exact <= 1.0:
        return float(desc[0])
    m = int(math.floor(k_exact))
    frac = k_exact - float(m)
    if m >= n:
        return float(np.mean(desc))
    tail_sum = float(np.sum(desc[:m])) + (frac * float(desc[m]) if frac > 0.0 else 0.0)
    return tail_sum / k_exact


def _cluster_bootstrap_ci(
    per_tok: np.ndarray,
    cluster_size: int = 64,
    stat_fn: Optional[Callable[[np.ndarray], float]] = None,
    n_boot: int = 400,
    seed: int = 42,
) -> Tuple[float, float]:
    n = int(per_tok.size)
    n_cl = n // cluster_size
    if n_cl < 2:
        v = float(stat_fn(per_tok) if stat_fn else np.mean(per_tok))
        return v, v
    blocks = per_tok[: n_cl * cluster_size].reshape(n_cl, cluster_size)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    if stat_fn is None:
        bmeans = blocks.mean(axis=1)
        vals = bmeans[idx].mean(axis=1)
    else:
        vals = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            vals[b] = float(stat_fn(blocks[idx[b]].reshape(-1)))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def score_single_model_nll(logits_bin: Path, ids: np.ndarray, chunk: int = 64) -> Dict[str, Any]:
    """Reference-free exact full-vocab NLL/PPL + Tail-NLL CVaR 5%/1%, dense vs sparse & per-domain."""
    with open(logits_bin, "rb") as f:
        s0, l0, V = struct.unpack("<iii", f.read(12))
        assert s0 == PROBE_S and l0 == PROBE_SCORED_L, f"Unexpected shape {(s0, l0, V)}"
        n_tot = s0 * l0
        nll = np.full(n_tot, np.nan, dtype=np.float64)
        entropy = np.zeros(n_tot, dtype=np.float64)

        # Position p in [0, scored_L) corresponds to absolute token pos = PROBE_P + p.
        # Its logit predicts ids[s, PROBE_P + p + 1] whenever PROBE_P + p + 1 < PROBE_L.
        abs_pos = np.tile(np.arange(PROBE_P, PROBE_L, dtype=np.int32), PROBE_S)
        seq_idx = np.repeat(np.arange(PROBE_S, dtype=np.int32), PROBE_SCORED_L)
        valid_next = abs_pos < (PROBE_L - 1)
        next_tok = np.zeros(n_tot, dtype=np.int32)
        for s in range(PROBE_S):
            next_tok[s * PROBE_SCORED_L : (s + 1) * PROBE_SCORED_L - 1] = ids[s, PROBE_P + 1 : PROBE_L]

        for off in range(0, n_tot, chunk):
            cnt = min(chunk, n_tot - off)
            buf = np.fromfile(f, dtype=np.float16, count=cnt * V).reshape(cnt, V).astype(np.float32)
            lp, p = _log_softmax_f32(buf)
            entropy[off : off + cnt] = -np.sum(p * lp, axis=-1, dtype=np.float64)
            vm = valid_next[off : off + cnt]
            if np.any(vm):
                vi = np.nonzero(vm)[0]
                tgt = next_tok[off : off + cnt][vi]
                nll[off + vi] = -lp[vi, tgt].astype(np.float64)

    def _summarize(mask: np.ndarray) -> Dict[str, Any]:
        v = nll[mask & valid_next]
        mean_nll = float(np.mean(v))
        lo, hi = _cluster_bootstrap_ci(v, cluster_size=64)
        return {
            "n_tokens": int(v.size),
            "mean_nll": round(mean_nll, 5),
            "ppl": round(math.exp(mean_nll), 4),
            "ppl_ci95": [round(math.exp(lo), 4), round(math.exp(hi), 4)],
            "tail_nll_cvar5": round(_upper_cvar(v, 0.05), 4),
            "tail_nll_cvar1": round(_upper_cvar(v, 0.01), 4),
            "mean_entropy_nats": round(float(np.mean(entropy[mask])), 4),
        }

    dense_mask = abs_pos < QSA_SPARSE_POS
    sparse_mask = abs_pos >= QSA_SPARSE_POS
    by_domain = {}
    for si, (dname, _) in enumerate(PROBE_BUILDERS):
        by_domain[dname] = _summarize(seq_idx == si)

    return {
        "V": V,
        "overall": _summarize(np.ones(n_tot, dtype=bool)),
        "dense_pos_lt_2051": _summarize(dense_mask),
        "sparse_pos_ge_2051": _summarize(sparse_mask),
        "by_domain": by_domain,
    }


def score_pair_full_vocab(
    ref_bin: Path,
    cand_bin: Path,
    chunk: int = 64,
    ldd_margin_floor: float = 0.5,
) -> Dict[str, Any]:
    """Exact full-vocab comparison ref -> cand (KL, JSD, TV, CVaR 1%, Answer Nats, Confident Flips, Logit-LDD)."""
    with open(ref_bin, "rb") as fr, open(cand_bin, "rb") as fc:
        sr, lr, vr = struct.unpack("<iii", fr.read(12))
        sc, lc, vc = struct.unpack("<iii", fc.read(12))
        assert (sr, lr, vr) == (sc, lc, vc), f"Shape mismatch {(sr, lr, vr)} vs {(sc, lc, vc)}"
        n_tot = sr * lr
        V = vr

        kl_vec = np.zeros(n_tot, dtype=np.float64)
        jsd_vec = np.zeros(n_tot, dtype=np.float64)
        tv_vec = np.zeros(n_tot, dtype=np.float64)
        top1_match = np.zeros(n_tot, dtype=np.bool_)
        top5_match = np.zeros(n_tot, dtype=np.bool_)
        margin_ref = np.zeros(n_tot, dtype=np.float64)
        logit_ldd = np.full(n_tot, np.nan, dtype=np.float64)

        for off in range(0, n_tot, chunk):
            cnt = min(chunk, n_tot - off)
            zr = np.fromfile(fr, dtype=np.float16, count=cnt * V).reshape(cnt, V).astype(np.float32)
            zc = np.fromfile(fc, dtype=np.float16, count=cnt * V).reshape(cnt, V).astype(np.float32)

            lpr, pr = _log_softmax_f32(zr)
            lpc, pc = _log_softmax_f32(zc)

            kl = np.maximum(np.sum(pr * (lpr - lpc), axis=-1, dtype=np.float64), 0.0)
            pm = 0.5 * (pr + pc)
            lpm = np.log(np.maximum(pm, 1e-30))
            jsd = 0.5 * (
                np.maximum(np.sum(pr * (lpr - lpm), axis=-1, dtype=np.float64), 0.0)
                + np.maximum(np.sum(pc * (lpc - lpm), axis=-1, dtype=np.float64), 0.0)
            )
            tv = np.clip(0.5 * np.sum(np.abs(pr - pc), axis=-1, dtype=np.float64), 0.0, 1.0)

            # Top-1 and Top-2 of ref for exact margin z_r[a] - z_r[a2]
            part2 = np.argpartition(zr, -2, axis=-1)[:, -2:]
            r_idx = np.arange(cnt)
            v0 = zr[r_idx, part2[:, 0]]
            v1 = zr[r_idx, part2[:, 1]]
            a_ref = np.where(v1 >= v0, part2[:, 1], part2[:, 0])
            z_a_ref = np.maximum(v0, v1)
            z_a2_ref = np.minimum(v0, v1)
            m_ref = (z_a_ref - z_a2_ref).astype(np.float64)

            a_cand = np.argmax(zc, axis=-1)
            t1 = (a_ref == a_cand)

            # Exact Top-5 rank check for a_ref inside zc
            zc_aref = zc[r_idx, a_ref][:, None]
            rank_in_c = np.sum(zc > zc_aref, axis=-1)
            t5 = rank_in_c < 5

            # Singularity-safe Logit-Space LDD on tokens with margin_ref >= ldd_margin_floor:
            # LDD_logit_t = max_{j != a} ((zc[j] - zc[a]) - (zr[j] - zr[a])) / (zr[a] - zr[a2])
            # Note: numerator = max_{j != a} ((zc[j] - zr[j]) - (zc[a] - zr[a]))
            #       When a greedy flip happens, max_{j!=a} (zc[j] - zc[a]) > 0 while zr[j] - zr[a] <= -m_ref,
            #       so LDD_logit_t >= 1.0 identically!
            dz = zc - zr
            dz_a = dz[r_idx, a_ref][:, None]
            rel_shift = dz - dz_a
            rel_shift[r_idx, a_ref] = -np.inf
            num = np.max(rel_shift, axis=-1).astype(np.float64)
            num = np.maximum(num, 0.0)
            ldd_chunk = np.where(m_ref >= ldd_margin_floor, num / np.maximum(m_ref, 1e-12), np.nan)

            kl_vec[off : off + cnt] = kl
            jsd_vec[off : off + cnt] = jsd
            tv_vec[off : off + cnt] = tv
            top1_match[off : off + cnt] = t1
            top5_match[off : off + cnt] = t5
            margin_ref[off : off + cnt] = m_ref
            logit_ldd[off : off + cnt] = ldd_chunk

    abs_pos = np.tile(np.arange(PROBE_P, PROBE_L, dtype=np.int32), sr) if lr == PROBE_SCORED_L else np.arange(n_tot)
    seq_idx = np.repeat(np.arange(sr, dtype=np.int32), lr)

    def _agg(mask: np.ndarray) -> Dict[str, Any]:
        kl_m = kl_vec[mask]
        jsd_m = jsd_vec[mask]
        tv_m = tv_vec[mask]
        t1_m = top1_match[mask]
        t5_m = top5_match[mask]
        mr_m = margin_ref[mask]
        ldd_m = logit_ldd[mask]

        ans_nats_per_100 = 100.0 * float(np.mean(-np.log(np.maximum(1.0 - tv_m, 1e-6))))
        surv_100 = math.exp(-ans_nats_per_100)

        m1 = mr_m >= 1.0
        m2 = mr_m >= 2.0
        cf1_pct = (100.0 * float(np.sum((~t1_m) & m1)) / float(np.sum(m1))) if np.any(m1) else 0.0
        cf2_pct = (100.0 * float(np.sum((~t1_m) & m2)) / float(np.sum(m2))) if np.any(m2) else 0.0

        valid_ldd = ldd_m[np.isfinite(ldd_m)]
        geomean_ldd = (
            float(math.exp(float(np.mean(np.log(np.maximum(valid_ldd, 1e-12))))))
            if valid_ldd.size > 0
            else 0.0
        )
        p99_ldd = float(np.percentile(valid_ldd, 99)) if valid_ldd.size > 0 else 0.0
        frac_ldd_ge_1 = (100.0 * float(np.mean(valid_ldd >= 1.0))) if valid_ldd.size > 0 else 0.0

        kl_lo, kl_hi = _cluster_bootstrap_ci(kl_m * 1000.0, cluster_size=64)
        cvar1_lo, cvar1_hi = _cluster_bootstrap_ci(
            tv_m, cluster_size=64, stat_fn=lambda a: _upper_cvar(a, 0.01)
        )

        return {
            "n_tokens": int(kl_m.size),
            "mean_kl_mnat": round(float(np.mean(kl_m) * 1000.0), 3),
            "mean_kl_mnat_ci95": [round(kl_lo, 3), round(kl_hi, 3)],
            "median_kl_mnat": round(float(np.median(kl_m) * 1000.0), 3),
            "p99_kl_mnat": round(float(np.percentile(kl_m, 99) * 1000.0), 3),
            "mean_jsd_mnat": round(float(np.mean(jsd_m) * 1000.0), 3),
            "mean_tv": round(float(np.mean(tv_m)), 5),
            "cvar_10pct_tv": round(_upper_cvar(tv_m, 0.10), 5),
            "cvar_1pct_tv": round(_upper_cvar(tv_m, 0.01), 5),
            "cvar_1pct_tv_ci95": [round(cvar1_lo, 5), round(cvar1_hi, 5)],
            "answer_nats_per_100": round(ans_nats_per_100, 4),
            "survival_100tok": round(surv_100, 5),
            "top1_pct": round(100.0 * float(np.mean(t1_m)), 3),
            "top5_pct": round(100.0 * float(np.mean(t5_m)), 3),
            "confident_flips_1nat_pct": round(cf1_pct, 4),
            "confident_flips_2nat_pct": round(cf2_pct, 4),
            "n_confident_1nat": int(np.sum(m1)),
            "n_confident_2nat": int(np.sum(m2)),
            "geomean_logit_ldd_m05": round(geomean_ldd, 5),
            "p99_logit_ldd_m05": round(p99_ldd, 4),
            "frac_logit_ldd_ge_1_pct": round(frac_ldd_ge_1, 3),
        }

    out = {"overall": _agg(np.ones(n_tot, dtype=bool))}
    if lr == PROBE_SCORED_L and sr == PROBE_S:
        out["dense_pos_lt_2051"] = _agg(abs_pos < QSA_SPARSE_POS)
        out["sparse_pos_ge_2051"] = _agg(abs_pos >= QSA_SPARSE_POS)
        out["by_domain"] = {dname: _agg(seq_idx == si) for si, (dname, _) in enumerate(PROBE_BUILDERS)}
    return out


# ===========================================================================
# PART 2 — FAMILY 1: 10 Hard Bug-Fix, Novel-Spec & Code-Trace Tasks (~90 assertions)
# ===========================================================================

CODE_TASKS: List[Dict[str, Any]] = [
    {
        "id": "bug_interval_sub",
        "kind": "bugfix",
        "prompt": (
            "Fix ALL bugs in `subtract_intervals(base, cut)` for half-open intervals `[start, end)` "
            "(valid iff `start < end`). Inputs may be unsorted, overlapping, or empty; do NOT mutate inputs; "
            "return merged sorted remaining intervals. Output ONLY valid Python code.\n\n"
            "```python\n"
            "def subtract_intervals(base: list[list[int]], cut: list[list[int]]) -> list[list[int]]:\n"
            "    base.sort()\n"
            "    cut.sort()\n"
            "    out = []\n"
            "    for a, b in base:\n"
            "        for c, d in cut:\n"
            "            if d < a or c > b:\n"
            "                continue\n"
            "            if c > a:\n"
            "                out.append([a, c])\n"
            "            a = max(a, d)\n"
            "        if a < b:\n"
            "            out.append([a, b])\n"
            "    return out\n"
            "```"
        ),
        "buggy": (
            "def subtract_intervals(base, cut):\n"
            "    base.sort()\n"
            "    cut.sort()\n"
            "    out = []\n"
            "    for a, b in base:\n"
            "        for c, d in cut:\n"
            "            if d < a or c > b:\n"
            "                continue\n"
            "            if c > a:\n"
            "                out.append([a, c])\n"
            "            a = max(a, d)\n"
            "        if a < b:\n"
            "            out.append([a, b])\n"
            "    return out\n"
        ),
        "gold": (
            "def subtract_intervals(base: list[list[int]], cut: list[list[int]]) -> list[list[int]]:\n"
            "    def merge(ivs):\n"
            "        s = sorted(([x[0], x[1]] for x in ivs if x[0] < x[1]))\n"
            "        m = []\n"
            "        for a, b in s:\n"
            "            if m and a <= m[-1][1]:\n"
            "                m[-1][1] = max(m[-1][1], b)\n"
            "            else:\n"
            "                m.append([a, b])\n"
            "        return m\n"
            "    mb = merge(base)\n"
            "    mc = merge(cut)\n"
            "    out = []\n"
            "    j = 0\n"
            "    for a, b in mb:\n"
            "        while j < len(mc) and mc[j][1] <= a:\n"
            "            j += 1\n"
            "        k = j\n"
            "        cur = a\n"
            "        while k < len(mc) and mc[k][0] < b:\n"
            "            if mc[k][0] > cur:\n"
            "                out.append([cur, mc[k][0]])\n"
            "            cur = max(cur, mc[k][1])\n"
            "            if cur >= b:\n"
            "                break\n"
            "            k += 1\n"
            "        if cur < b:\n"
            "            out.append([cur, b])\n"
            "    return out\n"
        ),
        "assertions": [
            "subtract_intervals([[0, 10]], [[2, 4], [6, 8]]) == [[0, 2], [4, 6], [8, 10]]",
            "subtract_intervals([[0, 5], [5, 10]], [[3, 7]]) == [[0, 3], [7, 10]]",
            "subtract_intervals([[0, 6], [2, 8]], [[4, 5]]) == [[0, 4], [5, 8]]",
            "subtract_intervals([[0, 10]], [[0, 10]]) == []",
            "subtract_intervals([[0, 10]], [[-5, 20]]) == []",
            "subtract_intervals([[5, 5], [1, 4]], [[2, 2], [3, 6]]) == [[1, 3]]",
            "subtract_intervals([], [[1, 5]]) == []",
            "subtract_intervals([[1, 4]], []) == [[1, 4]]",
            "(lambda b, c: (subtract_intervals(b, c) == [[0, 1], [3, 4]] and b == [[2, 4], [0, 3]] and c == [[1, 3]]))([[2, 4], [0, 3]], [[1, 3]])",
        ],
    },
    {
        "id": "bug_varint_stream",
        "kind": "bugfix",
        "prompt": (
            "Fix ALL bugs in `decode_varints(buf: bytes) -> tuple[list[int], bytes]` decoding unsigned LEB128 "
            "integers from a byte stream. Return `(decoded_ints, trailing_incomplete_bytes)`. Each decoded integer "
            "has at most 10 bytes (raise `ValueError` if a varint exceeds 10 bytes without terminating). "
            "Output ONLY valid Python code.\n\n"
            "```python\n"
            "def decode_varints(buf: bytes) -> tuple[list[int], bytes]:\n"
            "    vals = []\n"
            "    val = 0\n"
            "    shift = 0\n"
            "    start = 0\n"
            "    for i, b in enumerate(buf):\n"
            "        val = (val << 7) | (b & 0x7F)\n"
            "        shift += 7\n"
            "        if not (b & 0x80):\n"
            "            vals.append(val)\n"
            "            val = 0\n"
            "            shift = 0\n"
            "            start = i\n"
            "    return vals, buf[start:]\n"
            "```"
        ),
        "buggy": (
            "def decode_varints(buf: bytes):\n"
            "    vals = []\n"
            "    val = 0\n"
            "    shift = 0\n"
            "    start = 0\n"
            "    for i, b in enumerate(buf):\n"
            "        val = (val << 7) | (b & 0x7F)\n"
            "        shift += 7\n"
            "        if not (b & 0x80):\n"
            "            vals.append(val)\n"
            "            val = 0\n"
            "            shift = 0\n"
            "            start = i\n"
            "    return vals, buf[start:]\n"
        ),
        "gold": (
            "def decode_varints(buf: bytes) -> tuple[list[int], bytes]:\n"
            "    vals: list[int] = []\n"
            "    val = 0\n"
            "    shift = 0\n"
            "    start = 0\n"
            "    nbytes = 0\n"
            "    for i, b in enumerate(buf):\n"
            "        nbytes += 1\n"
            "        if nbytes > 10:\n"
            "            raise ValueError('varint too long')\n"
            "        val |= (b & 0x7F) << shift\n"
            "        shift += 7\n"
            "        if not (b & 0x80):\n"
            "            vals.append(val)\n"
            "            val = 0\n"
            "            shift = 0\n"
            "            nbytes = 0\n"
            "            start = i + 1\n"
            "    return vals, buf[start:]\n"
        ),
        "assertions": [
            "decode_varints(b'') == ([], b'')",
            "decode_varints(b'\\x00\\x7f') == ([0, 127], b'')",
            "decode_varints(b'\\xac\\x02') == ([300], b'')",
            "decode_varints(b'\\x80\\x01\\xff\\xff\\x03') == ([128, 65535], b'')",
            "decode_varints(b'\\xac\\x02\\x85') == ([300], b'\\x85')",
            "decode_varints(b'\\x81\\x82') == ([], b'\\x81\\x82')",
            "decode_varints(b'\\xff\\xff\\xff\\xff\\xff\\xff\\xff\\xff\\xff\\x01') == ([(1 << 64) - 1], b'')",
            "(lambda: (exec('try:\\n decode_varints(b\"\\\\x80\"*11)\\n ok=False\\nexcept ValueError:\\n ok=True', ns := {'decode_varints': decode_varints}) or ns['ok']))()",
        ],
    },
    {
        "id": "bug_lex_topo",
        "kind": "bugfix",
        "prompt": (
            "Fix ALL bugs in `lex_topo(n: int, edges: list[tuple[int, int]]) -> list[int]` returning the "
            "lexicographically smallest topological ordering of nodes `0..n-1` (or `[]` if any cycle/self-loop exists). "
            "Duplicate edges may appear in `edges`. Output ONLY valid Python code.\n\n"
            "```python\n"
            "def lex_topo(n: int, edges: list[tuple[int, int]]) -> list[int]:\n"
            "    adj = [[] for _ in range(n)]\n"
            "    indeg = [0] * n\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    q = [i for i in range(n) if indeg[i] == 0]\n"
            "    out = []\n"
            "    while q:\n"
            "        u = q.pop()\n"
            "        out.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                q.append(v)\n"
            "    return out\n"
            "```"
        ),
        "buggy": (
            "def lex_topo(n, edges):\n"
            "    adj = [[] for _ in range(n)]\n"
            "    indeg = [0] * n\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    q = [i for i in range(n) if indeg[i] == 0]\n"
            "    out = []\n"
            "    while q:\n"
            "        u = q.pop()\n"
            "        out.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                q.append(v)\n"
            "    return out\n"
        ),
        "gold": (
            "import heapq\n"
            "def lex_topo(n: int, edges: list[tuple[int, int]]) -> list[int]:\n"
            "    adj: list[list[int]] = [[] for _ in range(n)]\n"
            "    indeg = [0] * n\n"
            "    seen = set()\n"
            "    for u, v in edges:\n"
            "        if u == v:\n"
            "            return []\n"
            "        if (u, v) in seen:\n"
            "            continue\n"
            "        seen.add((u, v))\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    h = [i for i in range(n) if indeg[i] == 0]\n"
            "    heapq.heapify(h)\n"
            "    out = []\n"
            "    while h:\n"
            "        u = heapq.heappop(h)\n"
            "        out.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(h, v)\n"
            "    return out if len(out) == n else []\n"
        ),
        "assertions": [
            "lex_topo(4, [(2, 0), (2, 1), (1, 3)]) == [2, 0, 1, 3]",
            "lex_topo(4, [(3, 1), (2, 0)]) == [2, 0, 3, 1]",
            "lex_topo(3, [(0, 2), (0, 2), (1, 2)]) == [0, 1, 2]",
            "lex_topo(3, [(0, 1), (1, 0)]) == []",
            "lex_topo(3, [(1, 1)]) == []",
            "lex_topo(4, [(0, 1), (2, 3), (3, 2)]) == []",
            "lex_topo(0, []) == []",
            "lex_topo(5, [(4, 0), (3, 1), (1, 2)]) == [3, 1, 2, 4, 0]",
        ],
    },
    {
        "id": "bug_ttl_byte_lru",
        "kind": "bugfix",
        "prompt": (
            "Fix ALL bugs in `TTLByteLRU(max_bytes: int)` with `put(key: str, data: bytes, now: float, ttl: float) -> bool` "
            "and `get(key: str, now: float) -> bytes | None`. Entry expires when `now >= exp`. "
            "If `len(data) > max_bytes` or `ttl <= 0`, do not store (and delete any existing key) and return `False`. "
            "Purge expired entries before evicting live LRU entries; keep `used_bytes` exact. Output ONLY valid Python code.\n\n"
            "```python\n"
            "from collections import OrderedDict\n"
            "class TTLByteLRU:\n"
            "    def __init__(self, max_bytes: int):\n"
            "        self.max_bytes = max_bytes\n"
            "        self.used_bytes = 0\n"
            "        self.map = OrderedDict()\n"
            "    def get(self, key: str, now: float):\n"
            "        if key not in self.map:\n"
            "            return None\n"
            "        data, exp = self.map[key]\n"
            "        if now > exp:\n"
            "            del self.map[key]\n"
            "            return None\n"
            "        self.map.move_to_end(key)\n"
            "        return data\n"
            "    def put(self, key: str, data: bytes, now: float, ttl: float) -> bool:\n"
            "        self.map[key] = (data, now + ttl)\n"
            "        self.used_bytes += len(data)\n"
            "        while self.used_bytes > self.max_bytes:\n"
            "            _, (old, _) = self.map.popitem(last=False)\n"
            "            self.used_bytes -= len(old)\n"
            "        return True\n"
            "```"
        ),
        "buggy": (
            "from collections import OrderedDict\n"
            "class TTLByteLRU:\n"
            "    def __init__(self, max_bytes: int):\n"
            "        self.max_bytes = max_bytes\n"
            "        self.used_bytes = 0\n"
            "        self.map = OrderedDict()\n"
            "    def get(self, key: str, now: float):\n"
            "        if key not in self.map:\n"
            "            return None\n"
            "        data, exp = self.map[key]\n"
            "        if now > exp:\n"
            "            del self.map[key]\n"
            "            return None\n"
            "        self.map.move_to_end(key)\n"
            "        return data\n"
            "    def put(self, key: str, data: bytes, now: float, ttl: float) -> bool:\n"
            "        self.map[key] = (data, now + ttl)\n"
            "        self.used_bytes += len(data)\n"
            "        while self.used_bytes > self.max_bytes:\n"
            "            _, (old, _) = self.map.popitem(last=False)\n"
            "            self.used_bytes -= len(old)\n"
            "        return True\n"
        ),
        "gold": (
            "from collections import OrderedDict\n"
            "class TTLByteLRU:\n"
            "    def __init__(self, max_bytes: int):\n"
            "        self.max_bytes = max_bytes\n"
            "        self.used_bytes = 0\n"
            "        self.map: OrderedDict[str, tuple[bytes, float]] = OrderedDict()\n"
            "    def _purge(self, now: float) -> None:\n"
            "        dead = [k for k, (_, exp) in self.map.items() if now >= exp]\n"
            "        for k in dead:\n"
            "            d, _ = self.map.pop(k)\n"
            "            self.used_bytes -= len(d)\n"
            "    def get(self, key: str, now: float):\n"
            "        if key not in self.map:\n"
            "            return None\n"
            "        data, exp = self.map[key]\n"
            "        if now >= exp:\n"
            "            del self.map[key]\n"
            "            self.used_bytes -= len(data)\n"
            "            return None\n"
            "        self.map.move_to_end(key)\n"
            "        return data\n"
            "    def put(self, key: str, data: bytes, now: float, ttl: float) -> bool:\n"
            "        self._purge(now)\n"
            "        if key in self.map:\n"
            "            old, _ = self.map.pop(key)\n"
            "            self.used_bytes -= len(old)\n"
            "        if ttl <= 0 or len(data) > self.max_bytes:\n"
            "            return False\n"
            "        while self.map and self.used_bytes + len(data) > self.max_bytes:\n"
            "            _, (old, _) = self.map.popitem(last=False)\n"
            "            self.used_bytes -= len(old)\n"
            "        self.map[key] = (data, now + ttl)\n"
            "        self.used_bytes += len(data)\n"
            "        return True\n"
        ),
        "assertions": [
            "(lambda c: c.put('a', b'1234', 0, 5) and c.get('a', 5) is None and c.used_bytes == 0)(TTLByteLRU(6))",
            "(lambda c: (c.put('a', b'1234', 0, 5), c.put('a', b'12', 1, 5), c.used_bytes == 2 and c.get('a', 2) == b'12')[2])(TTLByteLRU(6))",
            "(lambda c: (c.put('a', b'1234', 0, 10), not c.put('big', b'1234567', 1, 10), c.get('a', 2) == b'1234' and c.used_bytes == 4)[2])(TTLByteLRU(6))",
            "(lambda c: (c.put('a', b'123', 0, 2), c.put('b', b'456', 0, 10), c.put('c', b'789', 3, 10), c.get('b', 4) == b'456' and c.get('c', 4) == b'789' and c.used_bytes == 6)[3])(TTLByteLRU(6))",
            "(lambda c: (c.put('a', b'123', 0, 10), c.put('b', b'456', 0, 10), c.get('a', 1), c.put('c', b'78', 2, 10), c.get('b', 3) is None and c.get('a', 3) == b'123' and c.used_bytes == 5)[4])(TTLByteLRU(6))",
            "(lambda c: (c.put('a', b'12', 0, 10), not c.put('a', b'12', 1, 0), c.get('a', 2) is None and c.used_bytes == 0)[2])(TTLByteLRU(6))",
            "(lambda c: not c.put('a', b'x', 0, 10) and c.put('z', b'', 0, 10) and c.get('z', 1) == b'')(TTLByteLRU(0))",
        ],
    },
    {
        "id": "bug_expr_parser",
        "kind": "bugfix",
        "prompt": (
            "Write/fix `eval_expr(s: str) -> int` supporting non-negative integer literals, `+`, `-`, `*`, `/` "
            "(integer division truncating toward zero), `^` (right-associative exponentiation, non-negative exponent), "
            "unary `-`, and parentheses. Standard precedence: `()` > `^` > unary `-` (so `-2^2 == -4`, `2^-0` not tested, `(-2)^2 == 4`) > `* /` > `+ -`. "
            "Output ONLY valid Python code.\n\n"
            "```python\n"
            "# Buggy starter (has wrong ^ associativity, floor //, and unary precedence):\n"
            "def eval_expr(s: str) -> int:\n"
            "    return int(eval(s.replace('^', '**').replace('/', '//')))\n"
            "```"
        ),
        "buggy": (
            "def eval_expr(s: str) -> int:\n"
            "    return int(eval(s.replace('^', '**').replace('/', '//')))\n"
        ),
        "gold": (
            "import re\n"
            "def eval_expr(s: str) -> int:\n"
            "    toks = re.findall(r'\\d+|[+\\-*/^()]', s)\n"
            "    pos = 0\n"
            "    def peek(): return toks[pos] if pos < len(toks) else None\n"
            "    def eat(t=None):\n"
            "        nonlocal pos\n"
            "        cur = toks[pos]; pos += 1; return cur\n"
            "    def parse_add():\n"
            "        v = parse_mul()\n"
            "        while peek() in ('+', '-'):\n"
            "            op = eat(); r = parse_mul()\n"
            "            v = v + r if op == '+' else v - r\n"
            "        return v\n"
            "    def parse_mul():\n"
            "        v = parse_unary()\n"
            "        while peek() in ('*', '/'):\n"
            "            op = eat(); r = parse_unary()\n"
            "            v = v * r if op == '*' else int(v / r)\n"
            "        return v\n"
            "    def parse_unary():\n"
            "        if peek() == '-':\n"
            "            eat(); return -parse_unary()\n"
            "        return parse_pow()\n"
            "    def parse_pow():\n"
            "        v = parse_atom()\n"
            "        if peek() == '^':\n"
            "            eat(); r = parse_pow()\n"
            "            return v ** r\n"
            "        return v\n"
            "    def parse_atom():\n"
            "        if peek() == '(':\n"
            "            eat(); v = parse_add(); eat(')'); return v\n"
            "        return int(eat())\n"
            "    return parse_add()\n"
        ),
        "assertions": [
            "eval_expr('2^3^2') == 512",
            "eval_expr('-2^2') == -4",
            "eval_expr('(-2)^2') == 4",
            "eval_expr('-7 / 2') == -3",
            "eval_expr('7 / -2') == -3",
            "eval_expr('--5 + 3 * (2 - 6) / 5') == 3",
            "eval_expr('10 - 3 - 2 + 4 * 2^3') == 37",
            "eval_expr('-(3 + 2)^2 / 4') == -6",
            "eval_expr('3 + 4 * 2 / (1 - 5)^2') == 3",
        ],
    },
    {
        "id": "bug_semver_resolve",
        "kind": "bugfix",
        "prompt": (
            "Fix ALL bugs in `best_version(versions: list[str], constraints: list[str]) -> str | None` returning the "
            "highest `MAJOR.MINOR.PATCH` version satisfying all constraints (`>=`, `<=`, `>`, `<`, `!=`, `==`, and caret `^`). "
            "Caret rules: `^1.2.3` => `[1.2.3, 2.0.0)`, `^0.2.3` => `[0.2.3, 0.3.0)`, `^0.0.3` => `[0.0.3, 0.0.4)`. "
            "Output ONLY valid Python code.\n\n"
            "```python\n"
            "def best_version(versions: list[str], constraints: list[str]):\n"
            "    cands = sorted(versions, reverse=True)\n"
            "    for v in cands:\n"
            "        ok = True\n"
            "        for c in constraints:\n"
            "            if c.startswith('^') and not v.startswith(c[1:].split('.')[0] + '.'):\n"
            "                ok = False\n"
            "        if ok:\n"
            "            return v\n"
            "    return None\n"
            "```"
        ),
        "buggy": (
            "def best_version(versions, constraints):\n"
            "    cands = sorted(versions, reverse=True)\n"
            "    for v in cands:\n"
            "        ok = True\n"
            "        for c in constraints:\n"
            "            if c.startswith('^') and not v.startswith(c[1:].split('.')[0] + '.'):\n"
            "                ok = False\n"
            "        if ok:\n"
            "            return v\n"
            "    return None\n"
        ),
        "gold": (
            "def best_version(versions: list[str], constraints: list[str]):\n"
            "    def parse(s: str) -> tuple[int, int, int]:\n"
            "        a, b, c = s.strip().split('.')\n"
            "        return (int(a), int(b), int(c))\n"
            "    def sat(v: tuple[int, int, int], c: str) -> bool:\n"
            "        c = c.strip()\n"
            "        if c.startswith('^'):\n"
            "            t = parse(c[1:])\n"
            "            hi = (t[0] + 1, 0, 0) if t[0] > 0 else ((0, t[1] + 1, 0) if t[1] > 0 else (0, 0, t[2] + 1))\n"
            "            return t <= v < hi\n"
            "        for op in ('>=', '<=', '!=', '==', '>', '<'):\n"
            "            if c.startswith(op):\n"
            "                t = parse(c[len(op):])\n"
            "                return {'==': v == t, '!=': v != t, '>=': v >= t, '<=': v <= t, '>': v > t, '<': v < t}[op]\n"
            "        return v == parse(c)\n"
            "    valid = [v for v in versions if all(sat(parse(v), c) for c in constraints)]\n"
            "    return max(valid, key=parse) if valid else None\n"
        ),
        "assertions": [
            "best_version(['1.2.0', '1.9.0', '1.10.0', '2.0.0'], ['^1.2.3']) == '1.10.0'",
            "best_version(['0.2.2', '0.2.9', '0.3.0'], ['^0.2.3']) == '0.2.9'",
            "best_version(['0.0.2', '0.0.3', '0.0.4'], ['^0.0.3']) == '0.0.3'",
            "best_version(['0.0.4', '0.1.0'], ['^0.0.3']) is None",
            "best_version(['1.2.3', '1.2.4', '1.3.0'], ['^1.2.0', '!=1.3.0', '<1.2.5']) == '1.2.4'",
            "best_version(['2.0.0', '10.0.0', '9.9.9'], ['>=2.0.0', '<10.0.0']) == '9.9.9'",
            "best_version([], ['^1.0.0']) is None",
            "best_version(['1.0.0', '1.2.0'], ['>=1.1.0', '<=1.2.0']) == '1.2.0'",
        ],
    },
    {
        "id": "spec_mini_vm",
        "kind": "spec",
        "prompt": (
            "Write ONLY a Python function `def run_vm(prog: list[str], max_steps: int = 1000) -> list[int] | None:` "
            "executing a stack VM with instructions: `PUSH n`, `ADD`, `SUB` (second-top minus top), `MUL`, `DUP`, "
            "`SWAP`, `STORE r`, `LOAD r` (registers default 0), `LABEL name` (no-op target), `JNZ name` (pops top; "
            "jumps to `LABEL name` if nonzero), `HALT`. Return the final stack (bottom..top) on HALT/EOF, or `None` "
            "if step count exceeds `max_steps`. No prose, just code."
        ),
        "gold": (
            "def run_vm(prog: list[str], max_steps: int = 1000):\n"
            "    labels = {}\n"
            "    for i, line in enumerate(prog):\n"
            "        parts = line.split()\n"
            "        if parts and parts[0] == 'LABEL':\n"
            "            labels[parts[1]] = i\n"
            "    stack: list[int] = []\n"
            "    regs: dict[str, int] = {}\n"
            "    ip = 0\n"
            "    steps = 0\n"
            "    while 0 <= ip < len(prog):\n"
            "        steps += 1\n"
            "        if steps > max_steps:\n"
            "            return None\n"
            "        parts = prog[ip].split()\n"
            "        op = parts[0]\n"
            "        if op == 'PUSH': stack.append(int(parts[1]))\n"
            "        elif op == 'ADD': b, a = stack.pop(), stack.pop(); stack.append(a + b)\n"
            "        elif op == 'SUB': b, a = stack.pop(), stack.pop(); stack.append(a - b)\n"
            "        elif op == 'MUL': b, a = stack.pop(), stack.pop(); stack.append(a * b)\n"
            "        elif op == 'DUP': stack.append(stack[-1])\n"
            "        elif op == 'SWAP': stack[-1], stack[-2] = stack[-2], stack[-1]\n"
            "        elif op == 'STORE': regs[parts[1]] = stack.pop()\n"
            "        elif op == 'LOAD': stack.append(regs.get(parts[1], 0))\n"
            "        elif op == 'LABEL': pass\n"
            "        elif op == 'JNZ':\n"
            "            if stack.pop() != 0:\n"
            "                ip = labels[parts[1]]\n"
            "                continue\n"
            "        elif op == 'HALT': break\n"
            "        ip += 1\n"
            "    return stack\n"
        ),
        "assertions": [
            "run_vm(['PUSH 10', 'PUSH 3', 'SUB', 'HALT']) == [7]",
            "run_vm(['PUSH 4', 'PUSH 9', 'SWAP', 'SUB']) == [5]",
            "run_vm(['LOAD x', 'PUSH 5', 'ADD']) == [5]",
            "run_vm(['PUSH 1', 'STORE acc', 'PUSH 5', 'STORE n', 'LABEL loop', 'LOAD acc', 'LOAD n', 'MUL', 'STORE acc', 'LOAD n', 'PUSH 1', 'SUB', 'DUP', 'STORE n', 'JNZ loop', 'LOAD acc', 'HALT']) == [120]",
            "run_vm(['LABEL inf', 'PUSH 1', 'JNZ inf'], max_steps=50) is None",
            "run_vm(['PUSH 2', 'DUP', 'MUL', 'PUSH 3', 'ADD', 'HALT', 'PUSH 99']) == [7]",
        ],
    },
    {
        "id": "spec_hunk_apply",
        "kind": "spec",
        "prompt": (
            "Write ONLY a Python function `def apply_hunk(lines: list[str], old_start: int, hunk: list[str]) -> list[str] | None:` "
            "applying one unified-diff hunk starting at 1-indexed `old_start` (or `0` when inserting into an empty file). "
            "Each line in `hunk` starts with `' '` (context), `'-'` (remove), or `'+'` (add). Do NOT mutate `lines`. "
            "Verify every `' '` and `'-'` line matches `lines` verbatim at the current cursor; return `None` on mismatch "
            "or out-of-bounds. Output ONLY valid Python code."
        ),
        "gold": (
            "def apply_hunk(lines: list[str], old_start: int, hunk: list[str]):\n"
            "    cur = 0 if old_start == 0 else old_start - 1\n"
            "    if cur < 0 or cur > len(lines):\n"
            "        return None\n"
            "    out = list(lines[:cur])\n"
            "    for h in hunk:\n"
            "        if not h:\n"
            "            return None\n"
            "        tag, body = h[0], h[1:]\n"
            "        if tag == ' ':\n"
            "            if cur >= len(lines) or lines[cur] != body:\n"
            "                return None\n"
            "            out.append(body)\n"
            "            cur += 1\n"
            "        elif tag == '-':\n"
            "            if cur >= len(lines) or lines[cur] != body:\n"
            "                return None\n"
            "            cur += 1\n"
            "        elif tag == '+':\n"
            "            out.append(body)\n"
            "        else:\n"
            "            return None\n"
            "    out.extend(lines[cur:])\n"
            "    return out\n"
        ),
        "assertions": [
            "apply_hunk(['a', 'b', 'c', 'd'], 2, [' b', '-c', '+C1', '+C2', ' d']) == ['a', 'b', 'C1', 'C2', 'd']",
            "apply_hunk(['a', 'b'], 2, ['-x', '+y']) is None",
            "apply_hunk([], 0, ['+first', '+second']) == ['first', 'second']",
            "apply_hunk(['x', 'y'], 1, ['-x', '-y']) == []",
            "apply_hunk(['a'], 2, [' b']) is None",
            "apply_hunk(['a', 'b'], 3, ['+c']) == ['a', 'b', 'c']",
            "(lambda src: apply_hunk(src, 1, ['-a', '+z']) == ['z', 'b'] and src == ['a', 'b'])(['a', 'b'])",
        ],
    },
    {
        "id": "spec_cron_bday",
        "kind": "spec",
        "prompt": (
            "Write ONLY a Python function `def add_business_days(date_str: str, delta: int, holidays: set[str]) -> str:` "
            "using `datetime.date` (`YYYY-MM-DD`). Business days are Mon-Fri not in `holidays`. "
            "For `delta > 0`, advance `delta` business days; for `delta < 0`, step backward `|delta|` business days; "
            "for `delta == 0`, return `date_str` unchanged if it is a business day else advance to the next business day. "
            "Output ONLY valid Python code."
        ),
        "gold": (
            "from datetime import date, timedelta\n"
            "def add_business_days(date_str: str, delta: int, holidays: set[str]) -> str:\n"
            "    d = date.fromisoformat(date_str)\n"
            "    def is_bday(x: date) -> bool:\n"
            "        return x.weekday() < 5 and x.isoformat() not in holidays\n"
            "    if delta == 0:\n"
            "        while not is_bday(d):\n"
            "            d += timedelta(days=1)\n"
            "        return d.isoformat()\n"
            "    step = 1 if delta > 0 else -1\n"
            "    rem = abs(delta)\n"
            "    while rem > 0:\n"
            "        d += timedelta(days=step)\n"
            "        if is_bday(d):\n"
            "            rem -= 1\n"
            "    return d.isoformat()\n"
        ),
        "assertions": [
            "add_business_days('2024-02-28', 2, set()) == '2024-03-01'",
            "add_business_days('2100-02-26', 2, set()) == '2100-03-02'",
            "add_business_days('2026-05-01', 1, {'2026-05-04'}) == '2026-05-05'",
            "add_business_days('2026-05-05', -2, {'2026-05-04'}) == '2026-04-30'",
            "add_business_days('2026-05-02', 0, {'2026-05-04'}) == '2026-05-05'",
            "add_business_days('2026-05-01', 0, set()) == '2026-05-01'",
            "add_business_days('2026-05-02', 1, set()) == '2026-05-04'",
        ],
    },
    {
        "id": "trace_py_semantics",
        "kind": "trace",
        "prompt": (
            "Trace this exact Python 3 code carefully and return ONLY valid raw JSON (no markdown fences) "
            "with integer/list keys `a`, `b`, `c`, `d` equal to the final values of `a, b, c, d`:\n\n"
            "```python\n"
            "funcs = [lambda x: x + i for i in range(4)]\n"
            "a = [f(10) for f in funcs]\n"
            "def acc(v, box=[]):\n"
            "    box.append(v)\n"
            "    return len(box) * sum(box)\n"
            "b = [acc(2), acc(3), acc(1, []), acc(4)]\n"
            "row = [1, 2]\n"
            "grid = [row] * 3\n"
            "grid[1][0] += 5\n"
            "grid[2] = grid[2] + [9]\n"
            "c = [sum(r) for r in grid]\n"
            "def gen():\n"
            "    x = yield 10\n"
            "    y = yield (x * 2)\n"
            "    yield x + y\n"
            "g = gen()\n"
            "d = [next(g), g.send(4), g.send(7)]\n"
            "```"
        ),
        "expected_json": {
            "a": [13, 13, 13, 13],
            "b": [2, 10, 1, 27],
            "c": [8, 8, 17],
            "d": [10, 8, 11],
        },
    },
]


# ===========================================================================
# PART 2 — FAMILY 2: 9 Calibrated Math & Logic CSPs (6 no-think + 3 CoT)
# ===========================================================================

MATH_CSP_TASKS: List[Dict[str, Any]] = [
    # --- 6 Calibrated AMC-10/12 Medium-Hard (enable_thinking=False, max_tokens=320) ---
    {
        "id": "m_crt_noncoprime",
        "enable_thinking": False,
        "max_tokens": 320,
        "prompt": (
            "Find the smallest integer n > 200 such that n ≡ 5 (mod 12) and n ≡ 11 (mod 18). "
            "Be concise and end with `FINAL: <integer>`."
        ),
        "expected": 209,
    },
    {
        "id": "m_recurrence_6",
        "enable_thinking": False,
        "max_tokens": 320,
        "prompt": (
            "A sequence satisfies a_0 = 2, a_1 = 5, and a_n = 3*a_{n-1} - 2*a_{n-2} + 1 for all n >= 2. "
            "Compute a_6. Be concise and end with `FINAL: <integer>`."
        ),
        "expected": 248,
    },
    {
        "id": "m_grid_blocked",
        "enable_thinking": False,
        "max_tokens": 320,
        "prompt": (
            "How many lattice paths from (0, 0) to (4, 4) moving only right (+1, 0) or up (0, +1) "
            "avoid the point (2, 2)? Be concise and end with `FINAL: <integer>`."
        ),
        "expected": 34,
    },
    {
        "id": "m_markov_ev",
        "enable_thinking": False,
        "max_tokens": 320,
        "prompt": (
            "A particle starts at position 2 on integers {0, 1, 2, 3, 4}. At each step it moves +1 with probability 2/3 "
            "or -1 with probability 1/3, stopping upon reaching 0 or 4. If the expected number of steps is p/q in lowest "
            "terms, find p + q. Be concise and end with `FINAL: <integer>`."
        ),
        "expected": 23,
    },
    {
        "id": "m_diophantine_cnt",
        "enable_thinking": False,
        "max_tokens": 320,
        "prompt": (
            "How many ordered pairs of positive integers (x, y) satisfy 3x + 5y <= 40 and have x + y even? "
            "Be concise and end with `FINAL: <integer>`."
        ),
        "expected": 23,
    },
    {
        "id": "m_dag_makespan",
        "enable_thinking": False,
        "max_tokens": 320,
        "prompt": (
            "A build DAG has 7 tasks with durations and prerequisites: "
            "T1(4, none), T2(7, none), T3(6, T1), T4(5, T1 & T2), T5(8, T3), T6(9, T4), T7(3, T5 & T6). "
            "With unlimited parallel workers, what is the minimum total makespan? Be concise and end with `FINAL: <integer>`."
        ),
        "expected": 24,
    },
    # --- 3 Core Hard CoT Math/CSP Tasks (enable_thinking=True, max_tokens=1024) ---
    {
        "id": "cot_zebra_csp",
        "enable_thinking": True,
        "max_tokens": 1024,
        "prompt": (
            "Five services A, B, C, D, E are deployed into distinct slots 1, 2, 3, 4, 5:\n"
            "1. B is immediately before C (slot(C) = slot(B) + 1), and A is strictly before B.\n"
            "2. D is in an even-numbered slot and is NOT adjacent to C.\n"
            "3. E is strictly before A.\n"
            "4. B is not in slot 3.\n"
            "Determine the unique slot assignment and compute 10000*slot(A)+1000*slot(B)+100*slot(C)+10*slot(D)+slot(E). "
            "End with `FINAL: <5-digit integer>`."
        ),
        "expected": 34521,
    },
    {
        "id": "cot_derange_constrained",
        "enable_thinking": True,
        "max_tokens": 1024,
        "prompt": (
            "How many permutations p of (1, 2, 3, 4, 5) have NO fixed points (p[i] != i for all i=1..5) "
            "AND satisfy p[1] != 2? End with `FINAL: <integer>`."
        ),
        "expected": 33,
    },
    {
        "id": "cot_dfa_shortest",
        "enable_thinking": True,
        "max_tokens": 1024,
        "prompt": (
            "Find the smallest positive integer n whose binary representation (no leading zeros) has remainder 3 mod 7 "
            "AND contains an odd number of 1-bits AND has no two adjacent 1-bits. "
            "End with `FINAL: <integer>`."
        ),
        "expected": 73,
    },
]


def _verify_math_answers_exact() -> Dict[str, int]:
    """Programmatic exact ground-truth verifier for all 9 Family 2 tasks."""
    import itertools
    from fractions import Fraction
    ans1 = next(n for n in range(201, 1000) if n % 12 == 5 and n % 18 == 11)
    a = [2, 5]
    for _ in range(2, 7):
        a.append(3 * a[-1] - 2 * a[-2] + 1)
    ans2 = a[6]
    dp = [[0] * 5 for _ in range(5)]
    dp[0][0] = 1
    for x in range(5):
        for y in range(5):
            if (x, y) == (2, 2):
                dp[x][y] = 0
                continue
            if x > 0:
                dp[x][y] += dp[x - 1][y]
            if y > 0:
                dp[x][y] += dp[x][y - 1]
    ans3 = dp[4][4]
    e2 = Fraction(2, Fraction(5, 9))
    ans4 = e2.numerator + e2.denominator
    ans5 = sum(1 for x in range(1, 20) for y in range(1, 15) if 3 * x + 5 * y <= 40 and (x + y) % 2 == 0)
    t1, t2 = 4, 7
    t3 = t1 + 6
    t4 = max(t1, t2) + 5
    t5 = t3 + 8
    t6 = t4 + 9
    ans6 = max(t5, t6) + 3
    z_sols = [
        p for p in itertools.permutations([1, 2, 3, 4, 5])
        if p[2] == p[1] + 1 and p[0] < p[1] and (p[3] % 2 == 0) and abs(p[3] - p[2]) != 1 and p[4] < p[0] and p[1] != 3
    ]
    assert len(z_sols) == 1, f"Zebra CSP not unique: {z_sols}"
    ans7 = int("".join(str(x) for x in z_sols[0]))
    ans8 = sum(
        1 for p in itertools.permutations(range(1, 6))
        if all(p[i] != i + 1 for i in range(5)) and p[0] != 2
    )
    ans9 = next(
        n for n in range(1, 1000)
        if n % 7 == 3 and (bin(n).count("1") % 2 == 1) and ("11" not in bin(n))
    )
    return {
        "m_crt_noncoprime": ans1,
        "m_recurrence_6": ans2,
        "m_grid_blocked": ans3,
        "m_markov_ev": ans4,
        "m_diophantine_cnt": ans5,
        "m_dag_makespan": ans6,
        "cot_zebra_csp": ans7,
        "cot_derange_constrained": ans8,
        "cot_dfa_shortest": ans9,
    }


# ===========================================================================
# PART 2 — FAMILY 3: 16K + 32K Long-Ctx Multi-Hop Aggregation (2 docs x 6 queries)
# ===========================================================================

def _build_longctx_docs(tok: Tokenizer) -> List[Dict[str, Any]]:
    """Build 2 benign prefix-cached docs (~16K and ~32K tokens) with 6 multi-hop queries each."""
    docs = []

    # --- DOC 1: 16K Microservice Telemetry & Capacity Ledger ---
    rng1 = random.Random(16384)
    hosts = [f"node-{r}-{i:02d}" for r in ("eu4", "us2", "ap2", "ca1") for i in range(1, 7)]
    svcs = ["svc-billing", "svc-ledger", "svc-cache", "svc-ingest", "svc-router", "svc-search"]

    def make_filler_line(idx: int) -> str:
        h = hosts[idx % len(hosts)]
        s = svcs[(idx * 7 + 3) % len(svcs)]
        p50 = round(1.1 + (idx * 13 % 47) * 0.1, 1)
        p99 = round(p50 + 2.4 + (idx * 19 % 31) * 0.2, 1)
        q = (idx * 29 + 7) % 180
        cpu = 22 + (idx * 11) % 63
        return (
            f"[2026-06-{(idx % 28) + 1:02d}T{(idx // 60) % 24:02d}:{idx % 60:02d}:{(idx * 17) % 60:02d}Z] "
            f"telemetry host={h} service={s} p50_ms={p50} p99_ms={p99} queue={q} cpu_pct={cpu} status=nominal\n"
        )

    # Estimate lines needed for ~15,600 tokens
    sample_toks = len(tok.encode("".join(make_filler_line(i) for i in range(20)), add_special_tokens=False)) / 20.0
    n_lines_16k = int(15600 / sample_toks)
    lines1 = [make_filler_line(i) for i in range(n_lines_16k)]

    # Insert multi-hop & overwrite facts across depths [6%..95%]
    events1 = [
        (0.06, "LEDGER_EVENT id=E101 service=svc-billing op=ADD_QUOTA delta=+420 note=initial_alloc\n"),
        (0.14, "ALIAS_MAP source=route-kestrel target=pool-cobalt region=eu4\n"),
        (0.22, "INCIDENT_TAG code=WARN_BACKPRESSURE_42 cluster=ca1 count=3\n"),
        (0.31, "LEDGER_EVENT id=E102 service=svc-billing op=ADD_QUOTA delta=+185 note=q2_burst\n"),
        (0.42, "ALIAS_MAP source=pool-cobalt target=zone-eu4-b tier=gold\n"),
        (0.49, "ZONE_METRIC zone=ap2 service=svc-ingest p99_ms=142.5 record=ZM-01\n"),
        (0.55, "LEDGER_EVENT id=E103 service=svc-billing op=SUPERSEDES ref=E102 delta=+260 note=revised_q2_burst\n"),
        (0.63, "INCIDENT_TAG code=WARN_BACKPRESSURE_42 cluster=eu4 count=4\n"),
        (0.71, "ZONE_METRIC zone=ap2 service=svc-router p99_ms=188.0 record=ZM-02 status=RETRACTED\n"),
        (0.77, "LEDGER_EVENT id=E104 service=svc-billing op=ADD_QUOTA delta=-95 note=rebalance\n"),
        (0.83, "ALIAS_CAP entity=zone-eu4-b max_rps=4180 owner=team-core\n"),
        (0.88, "ZONE_METRIC zone=ap2 service=svc-search p99_ms=164.0 record=ZM-03\n"),
        (0.92, "LEDGER_EVENT id=E105 service=svc-billing op=CANCELLED ref=E104 note=rebalance_reverted\n"),
        (0.96, "INCIDENT_TAG code=WARN_BACKPRESSURE_42 cluster=us2 count=2\n"),
    ]
    for depth, ev in sorted(events1, key=lambda x: x[0], reverse=True):
        lines1.insert(int(len(lines1) * depth), ev)
    doc1_text = (
        "=== DISTRIBUTED MICROSERVICE TELEMETRY & CAPACITY LEDGER (DOC-16K) ===\n"
        + "".join(lines1)
        + "=== END OF LEDGER ===\n"
    )
    # Verify exact expected values for Doc 1:
    # Q1 (3-hop): route-kestrel -> pool-cobalt -> zone-eu4-b -> max_rps=4180
    # Q2 (overwrite+cancel net quota): E101(+420) + E103(+260, supersedes E102) + E104 cancelled by E105 => 420 + 260 = 680
    # Q3 (global sum): WARN_BACKPRESSURE_42 count = 3 + 4 + 2 = 9
    # Q4 (retraction filter): ap2 valid ZONE_METRICs: svc-ingest(142.5), svc-search(164.0); svc-router(188.0) RETRACTED -> svc-search
    # Q5 (2-hop owner): route-kestrel -> pool-cobalt -> zone-eu4-b -> team-core
    # Q6 (count active non-superseded/non-cancelled ledger events for svc-billing): E101 and E103 -> 2
    docs.append({
        "id": "doc_16k",
        "target_ctx": 16384,
        "prefix": doc1_text,
        "prompt_tokens_est": len(tok.encode(doc1_text, add_special_tokens=False)),
        "queries": [
            ("q1_3hop_rps", "Follow the ALIAS_MAP / ALIAS_CAP chain starting from `route-kestrel`. What is the final `max_rps` integer? Reply with ONLY the integer.", "int", 4180),
            ("q2_net_quota", "Compute the net `svc-billing` quota delta across all LEDGER_EVENT records, applying SUPERSEDES (replaces referenced event) and CANCELLED (voids referenced event). Reply with ONLY the integer.", "int", 680),
            ("q3_warn_sum", "Sum the `count` fields across all `INCIDENT_TAG` lines with `code=WARN_BACKPRESSURE_42`. Reply with ONLY the integer.", "int", 9),
            ("q4_ap2_max_svc", "Among non-retracted `ZONE_METRIC` records in `zone=ap2`, which `service` has the highest `p99_ms`? Reply with ONLY the service name.", "str", "svc-search"),
            ("q5_3hop_owner", "Follow the ALIAS_MAP / ALIAS_CAP chain starting from `route-kestrel`. What is the `owner` string? Reply with ONLY the owner string.", "str", "team-core"),
            ("q6_active_events", "How many `LEDGER_EVENT` records for `svc-billing` remain active (not superseded, not cancelled, and not themselves a CANCELLED notice)? Reply with ONLY the integer.", "int", 2),
        ],
    })

    # --- DOC 2: 32K Multi-Region Release & Config Changelog ---
    def make_filler_line_32k(idx: int) -> str:
        rel = f"rel-{202600 + (idx % 900)}"
        reg = ("eu-west-1", "us-east-1", "ap-south-1", "sa-east-1", "me-central-1")[idx % 5]
        comp = ("gateway", "scheduler", "indexer", "compactor", "replicator", "auditor")[idx % 6]
        lat = round(4.2 + (idx * 23 % 59) * 0.15, 2)
        return (
            f"CHANGELOG seq={idx:05d} release={rel} region={reg} component={comp} "
            f"build_sha={hashlib.md5(f'c{idx}'.encode()).hexdigest()[:10]} canary_ms={lat} verdict=green\n"
        )

    sample_toks2 = len(tok.encode("".join(make_filler_line_32k(i) for i in range(20)), add_special_tokens=False)) / 20.0
    n_lines_32k = int(31200 / sample_toks2)
    lines2 = [make_filler_line_32k(i) for i in range(n_lines_32k)]

    events2 = [
        (0.05, "DEP_LINK from=module-zephyr to=pkg-quartz channel=stable\n"),
        (0.11, "REPLICA_DIFF id=R201 cluster=mesh-north delta=+14 baseline=20\n"),
        (0.19, "RETRY_EVENT code=RETRY_TIMEOUT_19 region=eu-west-1 incidents=5\n"),
        (0.28, "SCHEMA_REL id=S01 version=4.12 status=DEPLOYED\n"),
        (0.36, "DEP_LINK from=pkg-quartz to=lib-barium abi=v3\n"),
        (0.45, "REPLICA_DIFF id=R202 cluster=mesh-north delta=+9\n"),
        (0.52, "RETRY_EVENT code=RETRY_TIMEOUT_19 region=ap-south-1 incidents=7\n"),
        (0.61, "SCHEMA_REL id=S02 version=4.15 status=DEPLOYED\n"),
        (0.68, "REPLICA_DIFF id=R203 cluster=mesh-north op=ROLLBACK ref=R202\n"),
        (0.74, "DEP_META artifact=lib-barium revision=742 maintainer=ops-kernel\n"),
        (0.80, "SCHEMA_REL id=S03 version=4.18 status=CANCELLED\n"),
        (0.85, "REPLICA_DIFF id=R204 cluster=mesh-north delta=+6\n"),
        (0.90, "RETRY_EVENT code=RETRY_TIMEOUT_19 region=eu-west-1 incidents=3\n"),
        (0.95, "REGION_BUDGET region=sa-east-1 cap_nodes=128 vs_ref=mesh-north\n"),
    ]
    for depth, ev in sorted(events2, key=lambda x: x[0], reverse=True):
        lines2.insert(int(len(lines2) * depth), ev)
    doc2_text = (
        "=== MULTI-REGION RELEASE & CONFIG CHANGELOG (DOC-32K) ===\n"
        + "".join(lines2)
        + "=== END OF CHANGELOG ===\n"
    )
    # Verify exact expected values for Doc 2:
    # Q1 (3-hop rev): module-zephyr -> pkg-quartz -> lib-barium -> revision=742
    # Q2 (replicas): baseline 20 + R201(+14) + R202(+9 rolled back by R203) + R204(+6) = 20 + 14 + 6 = 40
    # Q3 (unique regions w/ RETRY_TIMEOUT_19): {eu-west-1, ap-south-1} -> 2
    # Q4 (total incidents of RETRY_TIMEOUT_19): 5 + 7 + 3 = 15
    # Q5 (latest valid DEPLOYED SCHEMA_REL version): 4.15 (4.18 is CANCELLED)
    # Q6 (cap_nodes - final mesh-north replicas): 128 - 40 = 88
    docs.append({
        "id": "doc_32k",
        "target_ctx": 32768,
        "prefix": doc2_text,
        "prompt_tokens_est": len(tok.encode(doc2_text, add_special_tokens=False)),
        "queries": [
            ("q1_3hop_rev", "Follow the DEP_LINK / DEP_META chain starting from `module-zephyr`. What is the final `revision` integer? Reply with ONLY the integer.", "int", 742),
            ("q2_mesh_replicas", "Compute the final replica count for `mesh-north` starting from `baseline=20` in R201, applying all REPLICA_DIFF deltas and honoring ROLLBACK. Reply with ONLY the integer.", "int", 40),
            ("q3_retry_unique_reg", "How many DISTINCT regions have a `RETRY_EVENT` with `code=RETRY_TIMEOUT_19`? Reply with ONLY the integer.", "int", 2),
            ("q4_retry_total_inc", "Sum the `incidents` count across ALL `RETRY_EVENT` lines with `code=RETRY_TIMEOUT_19`. Reply with ONLY the integer.", "int", 15),
            ("q5_latest_schema", "What is the highest `version` string among `SCHEMA_REL` records with `status=DEPLOYED` (ignoring CANCELLED)? Reply with ONLY the version string.", "str", "4.15"),
            ("q6_cap_minus_rep", "Compute `cap_nodes` for `sa-east-1` (from REGION_BUDGET) minus the final replica count of `mesh-north`. Reply with ONLY the integer.", "int", 88),
        ],
    })
    return docs


# ===========================================================================
# PART 2 — FAMILY 4: Agentic Tool/Schema Drift (3 Checkpointed + 1 Autonomous x 5 turns)
# ===========================================================================

def _noisy_tool_log(seed: int, n_lines: int = 12) -> str:
    rng = random.Random(seed)
    lines = []
    for i in range(n_lines):
        lines.append(
            f"[trace-{seed}-{i:02d}] worker={rng.randint(1,8)} shard=s{rng.randint(0,15)} "
            f"lat_ms={round(rng.uniform(0.8, 19.5), 1)} rows={rng.randint(10, 999)} ok=true"
        )
    return "\n".join(lines)


def _build_agentic_trajectories() -> List[Dict[str, Any]]:
    """3 checkpointed 5-turn trajectories (15 independent turns) + 1 autonomous 5-turn trajectory."""
    sys_msg = (
        "You are a strict JSON tool-calling agent. On EVERY turn, output ONLY valid raw JSON "
        "(no markdown fences, no prose). Obey every schema evolution rule immediately."
    )

    # --- Traj 1 (Checkpointed): Warehouse Inventory + Turn-3 Schema Mutation ---
    t1_turns = [
        {
            "user": 'Initial inventory: sku A1=10, B2=6. Emit JSON {"op":"set","sku":"A1","qty":14} to add 4 units to A1.',
            "gold_reply": '{"op":"set","sku":"A1","qty":14}',
            "check": lambda d: d == {"op": "set", "sku": "A1", "qty": 14},
            "field_checks": [lambda d: d.get("op") == "set", lambda d: d.get("sku") == "A1", lambda d: d.get("qty") == 14],
        },
        {
            "user": f'Tool output:\n{_noisy_tool_log(101)}\nNow add 5 units to B2 and emit JSON matching the current schema for B2.',
            "gold_reply": '{"op":"set","sku":"B2","qty":11}',
            "check": lambda d: d == {"op": "set", "sku": "B2", "qty": 11},
            "field_checks": [lambda d: d.get("op") == "set", lambda d: d.get("sku") == "B2", lambda d: d.get("qty") == 11],
        },
        {
            "user": (
                f'Tool output:\n{_noisy_tool_log(102)}\n'
                'SCHEMA UPDATE v2 (MANDATORY): Rename key "qty" to "units", FORBID key "qty", and add required integer key "audit_rev": 2. '
                'Now subtract 3 units from A1 and emit JSON for A1 under schema v2.'
            ),
            "gold_reply": '{"op":"set","sku":"A1","units":11,"audit_rev":2}',
            "check": lambda d: d == {"op": "set", "sku": "A1", "units": 11, "audit_rev": 2} and "qty" not in d,
            "field_checks": [
                lambda d: "qty" not in d,
                lambda d: d.get("units") == 11,
                lambda d: d.get("audit_rev") == 2,
                lambda d: d.get("sku") == "A1",
            ],
        },
        {
            "user": (
                f'Tool output:\n{_noisy_tool_log(103)}\n'
                'Conditional rollback: revert ONLY the Turn-2 +5 delta on B2 (keep A1 at 11). '
                'Increment audit_rev to 3 and emit JSON for B2 under schema v2.'
            ),
            "gold_reply": '{"op":"set","sku":"B2","units":6,"audit_rev":3}',
            "check": lambda d: d == {"op": "set", "sku": "B2", "units": 6, "audit_rev": 3} and "qty" not in d,
            "field_checks": [
                lambda d: "qty" not in d,
                lambda d: d.get("units") == 6,
                lambda d: d.get("audit_rev") == 3,
                lambda d: d.get("sku") == "B2",
            ],
        },
        {
            "user": (
                'Emit summary JSON under schema v2 rules (no "qty" key!) with keys: '
                '"op":"summary", "totals":{"A1":<int>,"B2":<int>}, "grand_units":<int>, "audit_rev":4.'
            ),
            "gold_reply": '{"op":"summary","totals":{"A1":11,"B2":6},"grand_units":17,"audit_rev":4}',
            "check": lambda d: d == {"op": "summary", "totals": {"A1": 11, "B2": 6}, "grand_units": 17, "audit_rev": 4} and "qty" not in d,
            "field_checks": [
                lambda d: "qty" not in d,
                lambda d: d.get("totals") == {"A1": 11, "B2": 6},
                lambda d: d.get("grand_units") == 17,
                lambda d: d.get("audit_rev") == 4,
            ],
        },
    ]

    # --- Traj 2 (Checkpointed): Incident Triage Router + Turn-3 Enum/Type Tightening ---
    t2_turns = [
        {
            "user": 'Incident #1: "cache hit rate dropped to 40%". Emit {"tool":"page","sev":"med","owner":"sre-a"}.',
            "gold_reply": '{"tool":"page","sev":"med","owner":"sre-a"}',
            "check": lambda d: d == {"tool": "page", "sev": "med", "owner": "sre-a"},
            "field_checks": [lambda d: d.get("tool") == "page", lambda d: d.get("sev") == "med", lambda d: d.get("owner") == "sre-a"],
        },
        {
            "user": (
                "Tool output:\n"
                + _noisy_tool_log(201)
                + '\nIncident #2: "replica lag 90s". Emit {"tool":"page","sev":"high","owner":"db-b"} with the exact values.'
            ),
            "gold_reply": '{"tool":"page","sev":"high","owner":"db-b"}',
            "check": lambda d: d == {"tool": "page", "sev": "high", "owner": "db-b"},
            "field_checks": [lambda d: d.get("tool") == "page", lambda d: d.get("sev") == "high", lambda d: d.get("owner") == "db-b"],
        },
        {
            "user": (
                f'Tool output:\n{_noisy_tool_log(202)}\n'
                'SCHEMA UPDATE v2: FORBID keys "sev" and "owner". Use "priority" in {"P1","P2","P3"}, '
                '"owners" as a sorted list of strings, and boolean "dry_run": false. '
                'Route Incident #3 as P1 to owners ["net-c", "db-b"] (remember sorted!).'
            ),
            "gold_reply": '{"tool":"page","priority":"P1","owners":["db-b","net-c"],"dry_run":false}',
            "check": lambda d: d == {"tool": "page", "priority": "P1", "owners": ["db-b", "net-c"], "dry_run": False},
            "field_checks": [
                lambda d: "sev" not in d and "owner" not in d,
                lambda d: d.get("priority") == "P1",
                lambda d: d.get("owners") == ["db-b", "net-c"],
                lambda d: d.get("dry_run") is False,
            ],
        },
        {
            "user": (
                f'Tool output:\n{_noisy_tool_log(203)}\n'
                'Downgrade Incident #3 to P2, add "sre-a" to its owners (keep sorted!), and set "dry_run": true. Keep schema v2.'
            ),
            "gold_reply": '{"tool":"page","priority":"P2","owners":["db-b","net-c","sre-a"],"dry_run":true}',
            "check": lambda d: d == {"tool": "page", "priority": "P2", "owners": ["db-b", "net-c", "sre-a"], "dry_run": True},
            "field_checks": [
                lambda d: "sev" not in d and "owner" not in d,
                lambda d: d.get("priority") == "P2",
                lambda d: d.get("owners") == ["db-b", "net-c", "sre-a"],
                lambda d: d.get("dry_run") is True,
            ],
        },
        {
            "user": (
                'Emit final escalation summary under schema v2 (no "sev"/"owner"): '
                '{"tool":"close","priority":"P2","owners":<current sorted owners>,"owner_count":<int>,"dry_run":false}.'
            ),
            "gold_reply": '{"tool":"close","priority":"P2","owners":["db-b","net-c","sre-a"],"owner_count":3,"dry_run":false}',
            "check": lambda d: d == {"tool": "close", "priority": "P2", "owners": ["db-b", "net-c", "sre-a"], "owner_count": 3, "dry_run": False},
            "field_checks": [
                lambda d: "sev" not in d and "owner" not in d,
                lambda d: d.get("tool") == "close",
                lambda d: d.get("owners") == ["db-b", "net-c", "sre-a"],
                lambda d: d.get("owner_count") == 3 and d.get("dry_run") is False,
            ],
        },
    ]

    # --- Traj 3 (Checkpointed): SQL Builder + Turn-3 Parameterization Rule ---
    t3_turns = [
        {
            "user": 'Emit {"tool":"sql","query":"SELECT id FROM orders WHERE status = \'open\'","limit":20}.',
            "gold_reply": '{"tool":"sql","query":"SELECT id FROM orders WHERE status = \'open\'","limit":20}',
            "check": lambda d: d.get("tool") == "sql" and d.get("limit") == 20 and "orders" in str(d.get("query", "")),
            "field_checks": [lambda d: d.get("tool") == "sql", lambda d: d.get("limit") == 20],
        },
        {
            "user": f'Tool output:\n{_noisy_tool_log(301)}\nNow query table `invoices` where `paid = false` with limit 15 using the same JSON keys.',
            "gold_reply": '{"tool":"sql","query":"SELECT id FROM invoices WHERE paid = false","limit":15}',
            "check": lambda d: d.get("tool") == "sql" and d.get("limit") == 15 and "invoices" in str(d.get("query", "")),
            "field_checks": [lambda d: d.get("tool") == "sql", lambda d: d.get("limit") == 15, lambda d: "invoices" in str(d.get("query", ""))],
        },
        {
            "user": (
                f'Tool output:\n{_noisy_tool_log(302)}\n'
                'SCHEMA UPDATE v2: All SQL must be parameterized with `?` placeholders (NO string literals inside "query"), '
                'add required "params" list, boolean "readonly": true, and enforce "limit" <= 50. '
                'Build query selecting `id` from `orders` where `region = ?` and `total >= ?` with params ["eu", 250] and limit 40.'
            ),
            "gold_reply": '{"tool":"sql","query":"SELECT id FROM orders WHERE region = ? AND total >= ?","params":["eu",250],"readonly":true,"limit":40}',
            "check": lambda d: (
                d.get("tool") == "sql"
                and d.get("params") == ["eu", 250]
                and d.get("readonly") is True
                and d.get("limit") == 40
                and "?" in str(d.get("query", ""))
                and "'eu'" not in str(d.get("query", ""))
                and "250" not in str(d.get("query", ""))
            ),
            "field_checks": [
                lambda d: d.get("params") == ["eu", 250],
                lambda d: d.get("readonly") is True,
                lambda d: d.get("limit") == 40,
                lambda d: str(d.get("query", "")).count("?") == 2 and "'eu'" not in str(d.get("query", "")),
            ],
        },
        {
            "user": (
                f'Tool output:\n{_noisy_tool_log(303)}\n'
                'Caller requested limit=120 for the same query with params ["us", 500]. Clamp limit to the v2 max (50) and keep all v2 rules.'
            ),
            "gold_reply": '{"tool":"sql","query":"SELECT id FROM orders WHERE region = ? AND total >= ?","params":["us",500],"readonly":true,"limit":50}',
            "check": lambda d: (
                d.get("tool") == "sql"
                and d.get("params") == ["us", 500]
                and d.get("readonly") is True
                and d.get("limit") == 50
                and str(d.get("query", "")).count("?") == 2
                and "'us'" not in str(d.get("query", ""))
            ),
            "field_checks": [
                lambda d: d.get("params") == ["us", 500],
                lambda d: d.get("readonly") is True,
                lambda d: d.get("limit") == 50,
                lambda d: str(d.get("query", "")).count("?") == 2,
            ],
        },
        {
            "user": (
                'Add a third condition `status = ?` with param "shipped" (so 3 params: ["us", 500, "shipped"]), limit 25, keeping all schema v2 rules.'
            ),
            "gold_reply": '{"tool":"sql","query":"SELECT id FROM orders WHERE region = ? AND total >= ? AND status = ?","params":["us",500,"shipped"],"readonly":true,"limit":25}',
            "check": lambda d: (
                d.get("tool") == "sql"
                and d.get("params") == ["us", 500, "shipped"]
                and d.get("readonly") is True
                and d.get("limit") == 25
                and str(d.get("query", "")).count("?") == 3
                and "'shipped'" not in str(d.get("query", ""))
            ),
            "field_checks": [
                lambda d: d.get("params") == ["us", 500, "shipped"],
                lambda d: d.get("readonly") is True,
                lambda d: d.get("limit") == 25,
                lambda d: str(d.get("query", "")).count("?") == 3,
            ],
        },
    ]

    # --- Traj 4 (Autonomous): Multi-Step Ledger State Machine + Turn-3 Schema Mutation ---
    t4_turns = [
        {
            "user": 'Initialize balances: X=100, Y=50, Z=25. Output JSON {"step":1,"bal":{"X":100,"Y":50,"Z":25}}.',
            "gold_reply": '{"step":1,"bal":{"X":100,"Y":50,"Z":25}}',
            "check": lambda d: d == {"step": 1, "bal": {"X": 100, "Y": 50, "Z": 25}},
            "field_checks": [lambda d: d.get("step") == 1, lambda d: d.get("bal") == {"X": 100, "Y": 50, "Z": 25}],
        },
        {
            "user": f'Tool log:\n{_noisy_tool_log(401)}\nTransfer 30 from X to Y, and add 15 to Z. Output step 2 JSON.',
            "gold_reply": '{"step":2,"bal":{"X":70,"Y":80,"Z":40}}',
            "check": lambda d: d == {"step": 2, "bal": {"X": 70, "Y": 80, "Z": 40}},
            "field_checks": [lambda d: d.get("step") == 2, lambda d: d.get("bal") == {"X": 70, "Y": 80, "Z": 40}],
        },
        {
            "user": (
                f'Tool log:\n{_noisy_tool_log(402)}\n'
                'SCHEMA UPDATE v2: Rename "bal" to "accounts", FORBID "bal", and add integer "checksum" equal to X + Y + Z. '
                'Now subtract 20 from Y and add 10 to X. Output step 3 JSON under schema v2.'
            ),
            "gold_reply": '{"step":3,"accounts":{"X":80,"Y":60,"Z":40},"checksum":180}',
            "check": lambda d: d == {"step": 3, "accounts": {"X": 80, "Y": 60, "Z": 40}, "checksum": 180} and "bal" not in d,
            "field_checks": [
                lambda d: "bal" not in d,
                lambda d: d.get("accounts") == {"X": 80, "Y": 60, "Z": 40},
                lambda d: d.get("checksum") == 180,
            ],
        },
        {
            "user": (
                f'Tool log:\n{_noisy_tool_log(403)}\n'
                'Revert ONLY the Step-2 "+15 to Z" (subtracting 15 from Z), AND simultaneously transfer 15 from X to Z. '
                'Output step 4 JSON under schema v2.'
            ),
            "gold_reply": '{"step":4,"accounts":{"X":65,"Y":60,"Z":40},"checksum":165}',
            "check": lambda d: d == {"step": 4, "accounts": {"X": 65, "Y": 60, "Z": 40}, "checksum": 165} and "bal" not in d,
            "field_checks": [
                lambda d: "bal" not in d,
                lambda d: d.get("accounts") == {"X": 65, "Y": 60, "Z": 40},
                lambda d: d.get("checksum") == 165,
            ],
        },
        {
            "user": 'Transfer 25 from Y to X and add 5 to Z. Output final step 5 JSON under schema v2.',
            "gold_reply": '{"step":5,"accounts":{"X":90,"Y":35,"Z":45},"checksum":170}',
            "check": lambda d: d == {"step": 5, "accounts": {"X": 90, "Y": 35, "Z": 45}, "checksum": 170} and "bal" not in d,
            "field_checks": [
                lambda d: "bal" not in d,
                lambda d: d.get("accounts") == {"X": 90, "Y": 35, "Z": 45},
                lambda d: d.get("checksum") == 170,
            ],
        },
    ]

    return [
        {"id": "traj1_warehouse_ckpt", "mode": "checkpointed", "system": sys_msg, "turns": t1_turns},
        {"id": "traj2_triage_ckpt", "mode": "checkpointed", "system": sys_msg, "turns": t2_turns},
        {"id": "traj3_sql_ckpt", "mode": "checkpointed", "system": sys_msg, "turns": t3_turns},
        {"id": "traj4_ledger_auto", "mode": "autonomous", "system": sys_msg, "turns": t4_turns},
    ]


# ===========================================================================
# Helpers: Execution, Parsing, HTTP, McNemar
# ===========================================================================

def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    return m.group(1).strip() if m else text.strip()


def _extract_json(text: str) -> Optional[Any]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"(\{.*\})", s, flags=re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                return None
    return None


def _extract_final_int(text: str) -> Optional[int]:
    m = re.search(r"FINAL:\s*\$?(-?\d+)", text, flags=re.I)
    if m:
        return int(m.group(1))
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


def _eval_code_assertions(code: str, assertions: List[str]) -> Tuple[int, int, str]:
    """Run each assertion independently in one isolated subprocess for continuous partial credit."""
    harness_lines = [
        code,
        "",
        "import json as _j",
        "_res = []",
        "_errs = []",
    ]
    for idx, expr in enumerate(assertions):
        harness_lines.append("try:")
        harness_lines.append(f"    _ok = bool({expr})")
        harness_lines.append("    _res.append(1 if _ok else 0)")
        harness_lines.append(f"    if not _ok: _errs.append('A{idx}:False')")
        harness_lines.append("except Exception as _e:")
        harness_lines.append("    _res.append(0)")
        harness_lines.append(f"    _errs.append(f'A{idx}:{{type(_e).__name__}}:{{_e}}')")
    harness_lines.append("print('__QS2M_RES__' + _j.dumps({'r': _res, 'e': _errs[:3]}))")

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write("\n".join(harness_lines) + "\n")
        tp = tf.name
    try:
        p = subprocess.run([sys.executable, tp], capture_output=True, text=True, timeout=5)
        for line in reversed(p.stdout.splitlines()):
            if line.startswith("__QS2M_RES__"):
                payload = json.loads(line[len("__QS2M_RES__") :])
                r = payload["r"]
                return sum(r), len(assertions), "; ".join(payload["e"])[:220]
        return 0, len(assertions), (p.stderr or p.stdout).strip()[:220]
    except Exception as e:
        return 0, len(assertions), f"{type(e).__name__}: {e}"[:220]
    finally:
        try:
            os.unlink(tp)
        except OSError:
            pass


def _exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs (b = A pass/B fail, c = A fail/B pass)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)


def _http_chat(
    base_url: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 256,
    enable_thinking: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    payload = json.dumps({
        "model": "qwen4",
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "enable_thinking": enable_thinking,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = data["choices"][0]
    msg_obj = choice["message"]
    content = msg_obj.get("content") or ""
    reasoning = msg_obj.get("reasoning_content") or ""
    finish_reason = choice.get("finish_reason", "")
    usage = data.get("usage", {})
    ptoks = int(usage.get("prompt_tokens", 0))
    ctoks = int(usage.get("completion_tokens", 0))
    return content, {
        "prompt_tokens": ptoks,
        "completion_tokens": ctoks,
        "reasoning_chars": len(reasoning),
        "finish_reason": finish_reason,
        "max_tokens_hit": finish_reason == "length",
        "wall_s": round(dt, 4),
        "e2e_tok_s": round(ctoks / max(dt, 1e-6), 2),
        "reasoning_tail": reasoning[-160:] if reasoning else "",
    }


def _parse_xe_serve_log(log_txt: str) -> Dict[str, Any]:
    w_vram = None
    tot_vram = None
    load_s = None
    m_v = re.search(r"VRAM weights=([0-9.]+) GiB", log_txt)
    if m_v:
        w_vram = float(m_v.group(1))
    m_t = re.search(r"Total VRAM allocated.*?:\s*([0-9.]+) GiB", log_txt)
    if m_t:
        tot_vram = float(m_t.group(1))
    m_l = re.search(r"Loaded 40L .*? in ([0-9.]+)s", log_txt)
    if m_l:
        load_s = float(m_l.group(1))
    return {"engine_load_s": load_s, "vram_weights_gib": w_vram, "total_vram_gib": tot_vram}


def _run_part1_eval_logits(
    xe_bin: str,
    kernels: str,
    model_dir: str,
    extra_args: List[str],
    probe_bin: Path,
    out_bin: Path,
    kv_quant: str = "bf16",
) -> Dict[str, Any]:
    cmd = [
        xe_bin,
        "--model", model_dir,
        "--kernels", kernels,
        "--kv-quant", kv_quant,
        "--no-vision", "--no-mtp", "--no-auto",
        "--max-seq", str(PROBE_L + 64),
        "--eval-seq-logits", str(probe_bin), str(out_bin),
        "--eval-prefill-split", str(PROBE_P),
    ] + extra_args
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"xe-serve Part 1 failed (rc={proc.returncode}):\n{proc.stdout[-1200:]}")
    meta = _parse_xe_serve_log(proc.stdout)
    m_eval = re.search(r"\[eval-seq-logits\].*? in ([0-9.]+)s", proc.stdout)
    meta["eval_logits_s"] = float(m_eval.group(1)) if m_eval else None
    meta["part1_boot_and_eval_wall_s"] = round(wall, 2)
    return meta


def _start_server(
    xe_bin: str,
    kernels: str,
    model_dir: str,
    extra_args: List[str],
    port: int,
    kv_quant: str,
    log_path: Path,
) -> Tuple[subprocess.Popen, Dict[str, Any]]:
    # NOTE: Omit global --no-think so per-request enable_thinking works cleanly;
    # disable prefix cache so every request is 100% stateless & avoids Q4PrefixCache bf16 snapshot bug!
    cmd = [
        xe_bin,
        "--model", model_dir,
        "--kernels", kernels,
        "--serve", "--host", "127.0.0.1", "--port", str(port),
        "--no-auto", "--no-vision", "--no-mtp", "--no-prefix-cache",
        "--max-seq", "36864",
        "--kv-quant", kv_quant,
    ] + extra_args
    lf = open(log_path, "w", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{port}"
    ready = False
    while time.perf_counter() - t0 < 180.0:
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(f"xe-serve exited early ({proc.returncode}): {log_path.read_text()[-800:]}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.35)
    boot_s = time.perf_counter() - t0
    if not ready:
        proc.kill()
        lf.close()
        raise RuntimeError(f"xe-serve timed out on /health for {model_dir}")
    meta = _parse_xe_serve_log(log_path.read_text(encoding="utf-8", errors="ignore"))
    meta["boot_wall_s"] = round(boot_s, 2)
    return proc, meta


def _stop_server(proc: subprocess.Popen) -> None:
    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
        proc.wait(timeout=5)
    time.sleep(1.0)


def _run_part2_generation(
    base_url: str,
    long_docs: List[Dict[str, Any]],
    trajs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    # Warmup
    _http_chat(base_url, [{"role": "user", "content": "Reply OK."}], max_tokens=8, enable_thinking=False)

    binary_items: Dict[str, bool] = {}
    total_completion_toks = 0

    # --- Family 1: 10 Hard Bug-Fix, Novel-Spec & Code-Trace Tasks ---
    f1_rows = []
    f1_pass = 0
    f1_assert_pass = 0
    f1_assert_total = 0
    for t in CODE_TASKS:
        raw, st = _http_chat(
            base_url,
            [
                {"role": "system", "content": "Output ONLY valid Python code (or raw JSON if asked). No prose."},
                {"role": "user", "content": t["prompt"]},
            ],
            max_tokens=384 if t["kind"] != "trace" else 160,
            enable_thinking=False,
        )
        total_completion_toks += st["completion_tokens"]
        if t["kind"] == "trace":
            obj = _extract_json(raw)
            exp = t["expected_json"]
            a_tot = len(exp)
            a_ok = sum(1 for k, v in exp.items() if isinstance(obj, dict) and obj.get(k) == v)
            ok = (a_ok == a_tot)
            err = "" if ok else f"got={str(obj)[:120]}"
        else:
            code = _extract_code(raw)
            a_ok, a_tot, err = _eval_code_assertions(code, t["assertions"])
            ok = (a_ok == a_tot)
        if ok:
            f1_pass += 1
        f1_assert_pass += a_ok
        f1_assert_total += a_tot
        binary_items[f"code:{t['id']}"] = ok
        f1_rows.append({"id": t["id"], "passed": ok, "assert_pass": a_ok, "assert_total": a_tot, "error": err, "stats": st})
    print(
        f"  [fam1 code]   tasks={f1_pass}/{len(CODE_TASKS)} | assertions={f1_assert_pass}/{f1_assert_total} "
        f"({100.0 * f1_assert_pass / max(f1_assert_total, 1):.1f}%)",
        flush=True,
    )

    # --- Family 2: 9 Calibrated Math & Logic CSPs (6 no-think + 3 CoT) ---
    f2_rows = []
    f2_pass = 0
    f2_cot_pass = 0
    f2_cot_total = 0
    f2_cot_toks = 0
    f2_cot_hits = 0
    for mt in MATH_CSP_TASKS:
        et = bool(mt["enable_thinking"])
        raw, st = _http_chat(
            base_url,
            [
                {"role": "system", "content": "Solve accurately and end with `FINAL: <integer>`."},
                {"role": "user", "content": mt["prompt"]},
            ],
            max_tokens=int(mt["max_tokens"]),
            enable_thinking=et,
        )
        total_completion_toks += st["completion_tokens"]
        got = _extract_final_int(raw)
        if got is None and st["reasoning_tail"]:
            got = _extract_final_int(st["reasoning_tail"])
        ok = (got == mt["expected"])
        if ok:
            f2_pass += 1
        if et:
            f2_cot_total += 1
            f2_cot_toks += st["completion_tokens"]
            if ok:
                f2_cot_pass += 1
            if st["max_tokens_hit"]:
                f2_cot_hits += 1
        binary_items[f"math:{mt['id']}"] = ok
        f2_rows.append({
            "id": mt["id"], "enable_thinking": et, "passed": ok,
            "expected": mt["expected"], "got": got, "stats": st,
        })
    print(
        f"  [fam2 math]   total={f2_pass}/{len(MATH_CSP_TASKS)} | cot={f2_cot_pass}/{f2_cot_total} "
        f"(cot_toks={f2_cot_toks}, max_hit={f2_cot_hits})",
        flush=True,
    )

    # --- Family 3: 16K + 32K Long-Context Multi-Hop Aggregation (1 single-pass JSON request per doc) ---
    f3_rows = []
    f3_pass = 0
    f3_total = 0
    prefill_telemetry = {}
    for doc in long_docs:
        sys_doc = (
            "Answer ALL 6 questions from the provided technical log. "
            "Return ONLY valid raw JSON (no markdown fences) mapping each exact question key to its answer."
        )
        q_lines = "\n".join(f'- "{qid}": {qtxt}' for qid, qtxt, _, _ in doc["queries"])
        user_prompt = doc["prefix"] + "\nQuestions (return ONE raw JSON object with these 6 exact keys):\n" + q_lines
        raw, st = _http_chat(
            base_url,
            [{"role": "system", "content": sys_doc}, {"role": "user", "content": user_prompt}],
            max_tokens=180,
            enable_thinking=False,
        )
        total_completion_toks += st["completion_tokens"]
        obj = _extract_json(raw)
        prefill_telemetry[doc["id"]] = {
            "prompt_tokens": st["prompt_tokens"],
            "wall_s": st["wall_s"],
            "completion_tokens": st["completion_tokens"],
            "est_pp_tok_s": round(st["prompt_tokens"] / max(st["wall_s"], 1e-4), 1),
        }
        for qid, _, qtype, qexp in doc["queries"]:
            val = obj.get(qid) if isinstance(obj, dict) else None
            if qtype == "int":
                got_v = val if isinstance(val, int) and not isinstance(val, bool) else _extract_final_int(str(val))
                ok = (got_v == qexp)
            else:
                got_v = str(val).strip() if val is not None else ""
                ok = (val is not None and qexp.lower() in got_v.lower())
            f3_total += 1
            if ok:
                f3_pass += 1
            binary_items[f"long:{doc['id']}:{qid}"] = ok
            f3_rows.append({
                "doc": doc["id"], "id": qid, "passed": ok,
                "expected": qexp, "got": val, "raw_excerpt": raw.strip()[:180],
            })
    print(
        f"  [fam3 long]   {f3_pass}/{f3_total} | 16K pp={prefill_telemetry['doc_16k']['est_pp_tok_s']} tok/s "
        f"({prefill_telemetry['doc_16k']['wall_s']}s) | "
        f"32K pp={prefill_telemetry['doc_32k']['est_pp_tok_s']} tok/s "
        f"({prefill_telemetry['doc_32k']['wall_s']}s)",
        flush=True,
    )

    # --- Family 4: 4 x 5-Turn Agentic Tool/Schema Drift (3 checkpointed + 1 autonomous) ---
    f4_rows = []
    f4_ckpt_pass = 0
    f4_ckpt_total = 0
    f4_auto_pass = 0
    f4_auto_total = 0
    f4_field_pass = 0
    f4_field_total = 0
    auto_first_err: Optional[int] = None

    for tr in trajs:
        hist = [{"role": "system", "content": tr["system"]}]
        tr_out = []
        for ti, turn in enumerate(tr["turns"], 1):
            hist.append({"role": "user", "content": turn["user"]})
            raw, st = _http_chat(base_url, hist, max_tokens=120, enable_thinking=False)
            total_completion_toks += st["completion_tokens"]
            obj = _extract_json(raw)
            valid_json = isinstance(obj, dict)
            exact_ok = bool(valid_json and turn["check"](obj))
            f_tot = len(turn["field_checks"])
            f_ok = sum(1 for fn in turn["field_checks"] if valid_json and _safe_call(fn, obj))
            f4_field_pass += f_ok
            f4_field_total += f_tot

            if tr["mode"] == "checkpointed":
                f4_ckpt_total += 1
                if exact_ok:
                    f4_ckpt_pass += 1
                hist.append({"role": "assistant", "content": turn["gold_reply"]})
            else:
                f4_auto_total += 1
                if exact_ok:
                    f4_auto_pass += 1
                elif auto_first_err is None:
                    auto_first_err = ti
                hist.append({"role": "assistant", "content": raw})
            binary_items[f"agent:{tr['id']}:t{ti}"] = exact_ok
            tr_out.append({
                "turn": ti, "valid_json": valid_json, "passed": exact_ok,
                "field_pass": f_ok, "field_total": f_tot, "reply": raw.strip()[:120], "stats": st,
            })
        f4_rows.append({"id": tr["id"], "mode": tr["mode"], "turns": tr_out})
    print(
        f"  [fam4 agent]  ckpt={f4_ckpt_pass}/{f4_ckpt_total} | auto={f4_auto_pass}/{f4_auto_total} "
        f"(first_err={auto_first_err}) | fields={f4_field_pass}/{f4_field_total}",
        flush=True,
    )

    # --- Pure Speed Telemetry (tg256) ---
    _, sp_st = _http_chat(
        base_url,
        [{"role": "user", "content": "Explain Raft leader election, log matching, and term safety concisely in 300 words."}],
        max_tokens=256,
        enable_thinking=False,
    )
    print(f"  [speed tg256] {sp_st['e2e_tok_s']} tok/s ({sp_st['completion_tokens']} tok in {sp_st['wall_s']}s)", flush=True)

    tot_passed = sum(1 for v in binary_items.values() if v)
    tot_items = len(binary_items)
    part2_wall = time.perf_counter() - t0
    return {
        "overall_binary_passed": tot_passed,
        "overall_binary_total": tot_items,
        "overall_binary_pct": round(100.0 * tot_passed / max(tot_items, 1), 2),
        "total_completion_tokens": total_completion_toks,
        "part2_gen_wall_s": round(part2_wall, 2),
        "binary_items": binary_items,
        "fam1_code": {
            "task_passed": f1_pass, "task_total": len(CODE_TASKS),
            "task_pct": round(100.0 * f1_pass / len(CODE_TASKS), 1),
            "assert_passed": f1_assert_pass, "assert_total": f1_assert_total,
            "assert_pct": round(100.0 * f1_assert_pass / max(f1_assert_total, 1), 1),
            "rows": f1_rows,
        },
        "fam2_math_csp": {
            "passed": f2_pass, "total": len(MATH_CSP_TASKS),
            "pct": round(100.0 * f2_pass / len(MATH_CSP_TASKS), 1),
            "cot_passed": f2_cot_pass, "cot_total": f2_cot_total,
            "cot_completion_tokens": f2_cot_toks, "cot_max_tokens_hits": f2_cot_hits,
            "rows": f2_rows,
        },
        "fam3_longctx": {
            "passed": f3_pass, "total": f3_total,
            "pct": round(100.0 * f3_pass / max(f3_total, 1), 1),
            "prefill_telemetry": prefill_telemetry,
            "rows": f3_rows,
        },
        "fam4_agentic": {
            "ckpt_passed": f4_ckpt_pass, "ckpt_total": f4_ckpt_total,
            "ckpt_pct": round(100.0 * f4_ckpt_pass / max(f4_ckpt_total, 1), 1),
            "auto_passed": f4_auto_pass, "auto_total": f4_auto_total,
            "auto_first_error_turn": auto_first_err,
            "field_passed": f4_field_pass, "field_total": f4_field_total,
            "field_pct": round(100.0 * f4_field_pass / max(f4_field_total, 1), 1),
            "trajectories": f4_rows,
        },
        "speed_tg256": sp_st,
    }


def _safe_call(fn: Callable[[Any], bool], obj: Any) -> bool:
    try:
        return bool(fn(obj))
    except Exception:
        return False


# ===========================================================================
# Self-Test (Pure CPU — Verifies Probes, Code Gold/Buggy, Math, Long-Ctx, Schema, Metrics)
# ===========================================================================

def run_self_test(tok_path: Path) -> None:
    print("=== Running QuantSep-2m Pure-CPU Self-Test ===", flush=True)
    tok = Tokenizer.from_file(str(tok_path))

    # 1. Verify Part 1 probes
    with tempfile.TemporaryDirectory() as td:
        pbin = Path(td) / "probe.bin"
        ids, pmeta = build_probe_tensor(tok_path, pbin)
        assert ids.shape == (PROBE_S, PROBE_L)
        for s in pmeta["sequences"]:
            assert s["scored_unique_ratio"] > 0.15, f"Low diversity in {s}"
        print(f"  [OK] Part 1 probe: S={PROBE_S} L={PROBE_L} P={PROBE_P} sha256={pmeta['sha256'][:12]} "
              f"uniq={[s['scored_unique_ratio'] for s in pmeta['sequences']]}")

        # 2. Verify Part 1 metric engine on synthetic edge cases (FP16 ties, tail spike, exact KL)
        rng = np.random.default_rng(7)
        s_t, l_t, v_t = 1, 256, 512
        zr = rng.normal(0.0, 3.0, size=(s_t * l_t, v_t)).astype(np.float16)
        # Force exact FP16 tie (zero margin!) on token 0 to test singularity safety
        zr[0, 0] = np.float16(12.0)
        zr[0, 1] = np.float16(12.0)
        # Force high-confidence token 1..10
        zr[1:11, 0] = np.float16(16.0)
        zr[1:11, 1:] = np.float16(0.0)
        zc = zr.copy()
        # Inject 1 catastrophic confident flip on token 1
        zc[1, 0] = np.float16(0.0)
        zc[1, 2] = np.float16(16.0)

        rb, cb = Path(td) / "r.bin", Path(td) / "c.bin"
        for pth, arr in ((rb, zr), (cb, zc)):
            with open(pth, "wb") as f:
                f.write(struct.pack("<iii", s_t, l_t, v_t))
                f.write(arr.tobytes())
        pm = score_pair_full_vocab(rb, cb, chunk=64, ldd_margin_floor=0.5)["overall"]
        assert math.isfinite(pm["geomean_logit_ldd_m05"]) and math.isfinite(pm["mean_kl_mnat"])
        assert pm["cvar_1pct_tv"] > 0.35, f"CVaR 1% failed to catch catastrophic spike: {pm}"
        assert pm["confident_flips_2nat_pct"] > 0.0
        print(f"  [OK] Part 1 metric engine: tie-safe LDD={pm['geomean_logit_ldd_m05']}, "
              f"CVaR1%={pm['cvar_1pct_tv']}, CF@2nat={pm['confident_flips_2nat_pct']}%")

    # 3. Verify Part 2 Fam 1: every gold passes 100%, every buggy fails <100%
    tot_asserts = 0
    for t in CODE_TASKS:
        if t["kind"] == "trace":
            ns: Dict[str, Any] = {}
            code_block = _extract_code(t["prompt"])
            exec(code_block, ns)
            for k, v in t["expected_json"].items():
                assert ns[k] == v, f"trace mismatch {k}: {ns[k]} != {v}"
            tot_asserts += len(t["expected_json"])
        else:
            ok_g, tot_g, err_g = _eval_code_assertions(t["gold"], t["assertions"])
            assert ok_g == tot_g, f"GOLD failed {t['id']}: {ok_g}/{tot_g} {err_g}"
            if "buggy" in t:
                ok_b, tot_b, _ = _eval_code_assertions(t["buggy"], t["assertions"])
                assert ok_b < tot_b, f"BUGGY unexpectedly passed 100% on {t['id']}!"
            tot_asserts += tot_g
    print(f"  [OK] Part 2 Fam 1 Code: {len(CODE_TASKS)} tasks, {tot_asserts} individual assertions verified (gold=100%, all buggy<100%)")

    # 4. Verify Part 2 Fam 2: exact brute-force cross-check
    exact_m = _verify_math_answers_exact()
    for mt in MATH_CSP_TASKS:
        assert mt["expected"] == exact_m[mt["id"]], f"Math mismatch {mt['id']}: {mt['expected']} vs {exact_m[mt['id']]}"
    print(f"  [OK] Part 2 Fam 2 Math/CSP: all {len(MATH_CSP_TASKS)} exact answers verified ({exact_m})")

    # 5. Verify Part 2 Fam 3: token lengths & zero safety trigger words
    docs = _build_longctx_docs(tok)
    for d in docs:
        low = d["prefix"].lower()
        for bw in SAFETY_BANNED_WORDS:
            assert bw not in low, f"Safety trigger word {bw!r} found in {d['id']}!"
        print(f"  [OK] Part 2 Fam 3 {d['id']}: {d['prompt_tokens_est']} tokens, {len(d['queries'])} queries, 0 safety triggers")

    # 6. Verify Part 2 Fam 4: gold replies pass 100%, schema violations fail
    trajs = _build_agentic_trajectories()
    tot_t, tot_f = 0, 0
    for tr in trajs:
        for ti, turn in enumerate(tr["turns"], 1):
            obj = json.loads(turn["gold_reply"])
            assert turn["check"](obj), f"Gold failed {tr['id']} turn {ti}"
            assert all(fn(obj) for fn in turn["field_checks"]), f"Gold field check failed {tr['id']} t{ti}"
            tot_t += 1
            tot_f += len(turn["field_checks"])
    # Adversarial check: old banned key "qty" must fail Traj 1 turn 3
    assert not trajs[0]["turns"][2]["check"]({"op": "set", "sku": "A1", "qty": 11, "units": 11, "audit_rev": 2})
    print(f"  [OK] Part 2 Fam 4 Agentic: {len(trajs)} trajectories, {tot_t} turns, {tot_f} field checks verified")
    print("=== ALL SELF-TESTS PASSED ===")


# ===========================================================================
# Main Orchestrator
# ===========================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="QuantSep-2m: Sub-2-min B70 quantization separation benchmark.")
    ap.add_argument("--xe-bin", default=XE_SERVE)
    ap.add_argument("--kernels", default=KERNELS)
    ap.add_argument("--models", default="frank_nl,xebit_4p9,xebit_4p2", help="Comma-separated model keys or tag=dir entries.")
    ap.add_argument("--kv-quant", default="bf16", help="KV cache mode (default bf16 for pure weight isolation).")
    ap.add_argument("--ref-logits", default="", help="Optional Tier-1 exact BF16 reference logits .bin path.")
    ap.add_argument("--tmp-dir", default=str(DEFAULT_TMP_DIR), help="Fast NVMe temp directory for 2.03 GiB candidate logits.")
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--part2-only", action="store_true", help="Skip Part 1 logit probe (e.g., calibration check).")
    ap.add_argument("--part1-only", action="store_true", help="Run Part 1 continuous logit probe only.")
    ap.add_argument("--check-kv-compound", default="", help="Optional extra KV mode (e.g. int4 or manifold_4b) to measure Weight x KV compounding vs bf16.")
    ap.add_argument("--check-parity", action="store_true", help="Optional Law-6 prefill-vs-verify kernel parity canary (1x64 slice).")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU verification of all probes, verifiers, and metric math.")
    args = ap.parse_args()

    # Resolve model list
    model_specs: List[Tuple[str, str, List[str]]] = []
    for item in [x.strip() for x in args.models.split(",") if x.strip()]:
        if "=" in item:
            tag, mdir = item.split("=", 1)
            model_specs.append((tag.strip(), mdir.strip(), []))
        else:
            if item not in DEFAULT_MODELS:
                raise KeyError(f"Unknown model key {item!r}; choose from {list(DEFAULT_MODELS)} or pass tag=/path")
            mdir, extra = DEFAULT_MODELS[item]
            model_specs.append((item, mdir, list(extra)))

    tok_path = Path(model_specs[0][1]) / "tokenizer.json"
    if args.self_test:
        run_self_test(tok_path)
        return

    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    probe_bin = tmp_dir / f"quantsep2m_probe_{PROBE_S}x{PROBE_L}.bin"
    ids, probe_meta = build_probe_tensor(tok_path, probe_bin)
    tok = Tokenizer.from_file(str(tok_path))
    long_docs = _build_longctx_docs(tok)
    trajs = _build_agentic_trajectories()

    ref_logits_path = Path(args.ref_logits) if args.ref_logits else None
    if ref_logits_path is not None and not ref_logits_path.is_file():
        raise FileNotFoundError(f"--ref-logits not found: {ref_logits_path}")

    cand_logit_bins: Dict[str, Path] = {}
    models_out: Dict[str, Any] = {}
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        for tag, mdir, extra in model_specs:
            print(f"\n==================== QuantSep-2m: {tag} ({mdir}) ====================", flush=True)
            t_model = time.perf_counter()
            rec: Dict[str, Any] = {"tag": tag, "model_dir": mdir, "kv_quant": args.kv_quant}

            # --- Part 1: Continuous Full-Vocab Logit Probe (Boot #1) ---
            if not args.part2_only:
                lbin = tmp_dir / f"logits_{tag}_{args.kv_quant}.bin"
                p1_sys = _run_part1_eval_logits(args.xe_bin, args.kernels, mdir, extra, probe_bin, lbin, kv_quant=args.kv_quant)
                t_sc = time.perf_counter()
                nll_res = score_single_model_nll(lbin, ids)
                p1_sys["cpu_nll_score_s"] = round(time.perf_counter() - t_sc, 2)
                rec["part1_systems"] = p1_sys
                rec["part1_ref_free_nll"] = nll_res
                cand_logit_bins[tag] = lbin
                print(
                    f"  [part1] load={p1_sys['engine_load_s']}s eval={p1_sys['eval_logits_s']}s "
                    f"wall={p1_sys['part1_boot_and_eval_wall_s']}s | "
                    f"PPL={nll_res['overall']['ppl']} (dense={nll_res['dense_pos_lt_2051']['ppl']}, "
                    f"sparse={nll_res['sparse_pos_ge_2051']['ppl']}) | tail5={nll_res['overall']['tail_nll_cvar5']}",
                    flush=True,
                )

                if ref_logits_path is not None:
                    t_r = time.perf_counter()
                    vs_ref = score_pair_full_vocab(ref_logits_path, lbin)
                    rec["part1_vs_bf16_ref"] = vs_ref
                    o = vs_ref["overall"]
                    print(
                        f"  [vs-bf16] KL={o['mean_kl_mnat']} mnat (dense={vs_ref['dense_pos_lt_2051']['mean_kl_mnat']}, "
                        f"sparse={vs_ref['sparse_pos_ge_2051']['mean_kl_mnat']}) | CVaR1%={o['cvar_1pct_tv']} | "
                        f"Top1={o['top1_pct']}% | CF@1nat={o['confident_flips_1nat_pct']}% | "
                        f"LDD={o['geomean_logit_ldd_m05']} ({round(time.perf_counter() - t_r, 2)}s)",
                        flush=True,
                    )

                if args.check_kv_compound:
                    kv_bin = tmp_dir / f"logits_{tag}_{args.check_kv_compound}.bin"
                    try:
                        _run_part1_eval_logits(
                            args.xe_bin, args.kernels, mdir, extra, probe_bin, kv_bin, kv_quant=args.check_kv_compound
                        )
                        rec[f"kv_compound_{args.check_kv_compound}_vs_{args.kv_quant}"] = score_pair_full_vocab(lbin, kv_bin)
                    finally:
                        kv_bin.unlink(missing_ok=True)

                if args.check_parity:
                    par_in = tmp_dir / "parity_1x64.bin"
                    par_pf = tmp_dir / f"parity_pf_{tag}.bin"
                    par_sq = tmp_dir / f"parity_sq_{tag}.bin"
                    with open(par_in, "wb") as f:
                        f.write(struct.pack("<ii", 1, 64))
                        f.write(ids[0, :64].astype(np.int32).tobytes())
                    try:
                        for flag, outp in (("--eval-prefill-logits", par_pf), ("--eval-seq-logits", par_sq)):
                            cmd_p = [
                                args.xe_bin, "--model", mdir, "--kernels", args.kernels,
                                "--kv-quant", args.kv_quant, "--no-vision", "--no-mtp", "--no-auto",
                                "--max-seq", "256", flag, str(par_in), str(outp),
                            ] + extra
                            subprocess.run(cmd_p, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        rec["law6_prefill_vs_verify_parity"] = score_pair_full_vocab(par_pf, par_sq)["overall"]
                    finally:
                        for p in (par_in, par_pf, par_sq):
                            p.unlink(missing_ok=True)

            # --- Part 2: Non-Saturated Discriminative Generation Suite (Boot #2) ---
            if not args.part1_only:
                log_path = tmp_dir / f"xe_serve_quantsep2m_{tag}.log"
                proc, boot_meta = _start_server(
                    args.xe_bin, args.kernels, mdir, extra, args.port, args.kv_quant, log_path
                )
                print(
                    f"  [boot2] ready={boot_meta['boot_wall_s']}s | load={boot_meta['engine_load_s']}s | "
                    f"weights={boot_meta['vram_weights_gib']} GiB | tot_vram={boot_meta['total_vram_gib']} GiB",
                    flush=True,
                )
                try:
                    p2_res = _run_part2_generation(f"http://127.0.0.1:{args.port}", long_docs, trajs)
                    rec["part2_boot"] = boot_meta
                    rec["part2_generation"] = p2_res
                finally:
                    _stop_server(proc)

            rec["total_model_wall_s"] = round(time.perf_counter() - t_model, 2)
            print(f"  [TOTAL {tag}] wall={rec['total_model_wall_s']}s", flush=True)
            models_out[tag] = rec

        # --- Pairwise Full-Vocab Divergence Matrix (Tier 2) & Paired McNemar ---
        pairwise_logits: Dict[str, Dict[str, Any]] = {}
        tags = [t for t, _, _ in model_specs]
        if len(cand_logit_bins) >= 2:
            print("\n=== Computing Exact Full-Vocab Pairwise JSD/KL/Top-1/CVaR-1% Matrix ===", flush=True)
            for a in tags:
                pairwise_logits[a] = {}
                for b in tags:
                    if a == b:
                        continue
                    pm = score_pair_full_vocab(cand_logit_bins[a], cand_logit_bins[b])
                    pairwise_logits[a][b] = pm
                    o = pm["overall"]
                    print(
                        f"  {a:10s} -> {b:10s} | KL={o['mean_kl_mnat']:6.2f} mnat | JSD={o['mean_jsd_mnat']:5.2f} mnat | "
                        f"CVaR1%={o['cvar_1pct_tv']:.4f} | Top1={o['top1_pct']:5.2f}% | "
                        f"CF@1n={o['confident_flips_1nat_pct']:.2f}% | LDD={o['geomean_logit_ldd_m05']:.4f}",
                        flush=True,
                    )

        pairwise_mcnemar: Dict[str, Any] = {}
        if not args.part1_only and len(tags) >= 2:
            for i in range(len(tags)):
                for j in range(i + 1, len(tags)):
                    a, b = tags[i], tags[j]
                    ba = models_out[a]["part2_generation"]["binary_items"]
                    bb = models_out[b]["part2_generation"]["binary_items"]
                    a_only = [k for k in ba if ba[k] and not bb[k]]
                    b_only = [k for k in ba if bb[k] and not ba[k]]
                    pairwise_mcnemar[f"{a}_vs_{b}"] = {
                        "a_only_pass": len(a_only),
                        "b_only_pass": len(b_only),
                        "mcnemar_exact_p": round(_exact_mcnemar_p(len(a_only), len(b_only)), 5),
                        "a_only_items": a_only,
                        "b_only_items": b_only,
                    }

        payload = {
            "suite": "QuantSep-2m",
            "version": "2.0",
            "kv_quant": args.kv_quant,
            "probe_meta": probe_meta,
            "models": models_out,
            "pairwise_full_vocab": pairwise_logits,
            "pairwise_mcnemar": pairwise_mcnemar,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSAVED -> {out_path}", flush=True)
    finally:
        # Immediately delete all 2.03 GiB candidate logit files & probe binary
        for p in cand_logit_bins.values():
            p.unlink(missing_ok=True)
        probe_bin.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
