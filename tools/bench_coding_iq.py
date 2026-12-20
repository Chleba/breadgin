#!/usr/bin/env python3
"""Executable Hard Coding & Systems-Debugging Benchmark for breadgin.

Compares `glm-5.3-flash` (standard) vs `glm-5.3-flash-think` (2-pass Self-Verify)
vs `glm-5.3-flash-pro` (3-path Parallel Deep Synthesis) by executing every generated
Python solution against strict hidden unit tests in an isolated subprocess.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

SYSTEM_PROMPT = (
    "You are an expert software engineer. Solve the task with a single, self-contained "
    "Python 3 implementation using only the Python standard library. Output your final "
    "code inside a ```python ... ``` fenced code block. Make sure every edge case is handled cleanly."
)

PROBLEMS = [
    {
        "id": "sql_where_3vl",
        "prompt": (
            "Implement `eval_where(expr: str, row: dict) -> bool` in Python (stdlib only).\n"
            "Parse and evaluate a SQL WHERE expression over `row` (keys are identifiers, values are int/float/str/None).\n"
            "Requirements:\n"
            "- Operators & precedence (highest to lowest): parentheses `(...)`, `NOT`, comparisons (`=`, `!=`, `<`, `<=`, `>`, `>=`, `IS NULL`, `IS NOT NULL`, `[NOT] IN (v1, v2, ...)`, `[NOT] BETWEEN a AND b`, `[NOT] LIKE 'pat'`), `AND`, `OR`.\n"
            "- Case-insensitive keywords (`AND`, `OR`, `NOT`, `IS`, `NULL`, `IN`, `BETWEEN`, `LIKE`, `TRUE`, `FALSE`).\n"
            "- String literals use single quotes with `''` for escaped single quote. Numbers can be negative ints/floats.\n"
            "- `LIKE` supports `%` (0+ chars, including newlines) and `_` (any 1 char), case-sensitive.\n"
            "- **Strict SQL 3-valued logic (TRUE, FALSE, UNKNOWN/None):**\n"
            "  - Comparing NULL with `=`, `!=`, `<`, etc., or `NULL LIKE ...` yields UNKNOWN (except `IS NULL`/`IS NOT NULL`).\n"
            "  - `x IN (1, NULL)`: TRUE if x==1, UNKNOWN if x is not 1 (e.g. x==2 -> UNKNOWN!), and `x NOT IN (1, NULL)` is FALSE if x==1, UNKNOWN if x==2!\n"
            "  - `NOT UNKNOWN -> UNKNOWN`; `TRUE OR UNKNOWN -> TRUE`; `FALSE AND UNKNOWN -> FALSE`; `TRUE AND UNKNOWN -> UNKNOWN`; `FALSE OR UNKNOWN -> UNKNOWN`.\n"
            "  - Final return value: `True` ONLY if the top-level result is TRUE (`False` for FALSE or UNKNOWN).\n"
            "  - Missing column in `row` is treated as NULL.\n"
        ),
        "tests": r'''
assert eval_where("a = 1 AND b = 2", {"a": 1, "b": 2}) is True
assert eval_where("a = 1 AND b = 3", {"a": 1, "b": 2}) is False
assert eval_where("a = 1 OR b = NULL", {"a": 1, "b": 2}) is True
assert eval_where("a = 2 OR b = NULL", {"a": 1, "b": 2}) is False
assert eval_where("NOT (a = NULL)", {"a": 1}) is False  # NOT UNKNOWN = UNKNOWN -> False!
assert eval_where("NOT (a = 2) AND b IS NOT NULL", {"a": 1, "b": 0}) is True
assert eval_where("c IS NULL", {"a": 1}) is True
assert eval_where("x IN (1, NULL)", {"x": 1}) is True
assert eval_where("x IN (1, NULL)", {"x": 2}) is False
assert eval_where("x NOT IN (1, NULL)", {"x": 2}) is False  # CRITICAL SQL 3VL trap!
assert eval_where("x NOT IN (1, 3)", {"x": 2}) is True
assert eval_where("NOT (x IN (1, NULL))", {"x": 2}) is False
assert eval_where("x BETWEEN 10 AND 20 AND y NOT BETWEEN 1 AND 5", {"x": 15, "y": 6}) is True
assert eval_where("x BETWEEN 10 AND 20", {"x": None}) is False
assert eval_where("name LIKE 'O''Brien%'", {"name": "O'Brien Jr"}) is True
assert eval_where("name LIKE 'a_c%z'", {"name": "abcmnoz"}) is True
assert eval_where("name NOT LIKE 'a_c%'", {"name": "abx"}) is True
assert eval_where("a = 1 OR b = 2 AND c = 3", {"a": 1, "b": 0, "c": 0}) is True  # AND binds tighter than OR
assert eval_where("(a = 1 OR b = 2) AND c = 3", {"a": 1, "b": 0, "c": 0}) is False
assert eval_where("x > -5.5 AND x <= -2", {"x": -3.2}) is True
''',
    },
    {
        "id": "tarjan_multigraph",
        "prompt": (
            "Implement `find_bridges_and_articulations(n: int, edges: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], list[int]]` in Python.\n"
            "Given an undirected multigraph with vertices `0..n-1` and `edges` (may contain **parallel edges**, **self-loops**, and disconnected components):\n"
            "- Return `(bridges, articulations)`:\n"
            "  - `bridges`: sorted list of `(min(u, v), max(u, v))` for every bridge edge. IMPORTANT: if two vertices have 2+ parallel edges between them, NEITHER edge is a bridge! Self-loops are never bridges.\n"
            "  - `articulations`: sorted list of unique articulation vertex indices whose removal increases the number of connected components.\n"
            "- Must run in O(V + E) iterative or safe recursion (`sys.setrecursionlimit`) handling up to `n = 20000` without RecursionError.\n"
        ),
        "tests": r'''
b, a = find_bridges_and_articulations(4, [(0,1),(1,2),(2,3)])
assert b == [(0,1),(1,2),(2,3)] and a == [1, 2]
# Parallel edge cancels bridge!
b, a = find_bridges_and_articulations(4, [(0,1),(1,2),(1,2),(2,3)])
assert b == [(0,1),(2,3)] and a == [1, 2]
# Self-loops and parallel edges on root
b, a = find_bridges_and_articulations(3, [(0,0),(0,1),(0,1),(1,2),(1,2)])
assert b == [] and a == [1]
# Cycle with chord
b, a = find_bridges_and_articulations(4, [(0,1),(1,2),(2,3),(3,0),(0,2)])
assert b == [] and a == []
# Disconnected with isolated nodes + deep chain (n=15000)
edges = [(i, i+1) for i in range(14999)]
b, a = find_bridges_and_articulations(15002, edges)
assert len(b) == 14999 and len(a) == 14998 and a[0] == 1 and a[-1] == 14998
# Star graph
b, a = find_bridges_and_articulations(5, [(0,1),(0,2),(0,3),(0,4)])
assert b == [(0,1),(0,2),(0,3),(0,4)] and a == [0]
''',
    },
    {
        "id": "cron_next_trigger",
        "prompt": (
            "Implement `next_cron_time(expr: str, after_iso: str) -> str` in Python (stdlib `datetime` only).\n"
            "Given a standard 5-field cron expression `minute hour dom month dow` and an ISO timestamp `YYYY-MM-DDTHH:MM`:\n"
            "Find the STRICTLY NEXT matching timestamp (at least 1 minute after `after_iso`), formatted as `YYYY-MM-DDTHH:MM`.\n"
            "Rules:\n"
            "- Fields: `minute` (0-59), `hour` (0-23), `dom` (1-31), `month` (1-12), `dow` (0-7 where BOTH 0 and 7 mean Sunday, 1=Monday .. 6=Saturday).\n"
            "- Syntax per field: `*`, `*/step`, `a`, `a-b`, `a-b/step`, `a/step` (means `a-max/step`), and comma-separated lists of these.\n"
            "- **CRITICAL POSIX cron rule:** If BOTH `dom` AND `dow` are restricted (neither is `*`), a date matches if EITHER `dom` OR `dow` matches! If only one is restricted (the other is `*`), that restricted field must match.\n"
            "- Must handle leap years (`2024-02-29`, `2028-02-29`, non-leap `2100-02-29` does not exist!) fast (do NOT loop minute-by-minute across 4 years!).\n"
        ),
        "tests": r'''
assert next_cron_time("*/15 * * * *", "2025-03-10T10:15") == "2025-03-10T10:30"
assert next_cron_time("0 0 29 2 *", "2024-02-29T00:00") == "2028-02-29T00:00"
assert next_cron_time("0 0 29 2 *", "2096-02-29T00:00") == "2104-02-29T00:00"  # 2100 is NOT a leap year!
# Sunday as 7 vs 0 (2025-03-09 is Sunday, 2025-03-10 is Monday)
assert next_cron_time("30 9 * * 7", "2025-03-09T09:29") == "2025-03-09T09:30"
assert next_cron_time("30 9 * * 0", "2025-03-09T09:30") == "2025-03-16T09:30"
# POSIX OR semantics when BOTH dom and dow are restricted:
# 2025-03-10 is Monday (dow=1); 15th is Saturday -> next match after 2025-03-10T00:00 is 2025-03-10T12:00 (Monday) OR 15th!
assert next_cron_time("0 12 15 * 1", "2025-03-10T00:00") == "2025-03-10T12:00"
assert next_cron_time("0 12 15 * 1", "2025-03-10T12:00") == "2025-03-15T12:00"
assert next_cron_time("5-20/5 23 31 12 *", "2025-12-31T23:15") == "2025-12-31T23:20"
assert next_cron_time("5-20/5 23 31 12 *", "2025-12-31T23:20") == "2026-12-31T23:05"
''',
    },
    {
        "id": "json_patch_rfc6902",
        "prompt": (
            "Implement `apply_json_patch(doc, patch: list[dict])` in Python (stdlib only) following RFC 6902 + RFC 6901.\n"
            "Requirements:\n"
            "- Operations: `add`, `remove`, `replace`, `move`, `copy`, `test`.\n"
            "- RFC 6901 JSON Pointer unescaping: `~1` -> `/`, `~0` -> `~` (in that order! `~01` -> `~1`, NOT `/`). Empty pointer `\"\"` targets the root document.\n"
            "- Arrays: valid index `0..len-1` (no leading zeros like `01`), and `-` for `add` appends to end. `add` at index `i` inserts before `i` (allowing `i == len`). `replace` requires existing index `< len`.\n"
            "- `move`: cannot move a path into a proper child of itself (raise `ValueError`).\n"
            "- **Atomicity & Isolation:** Must NOT mutate the caller's `doc` (return a new deep-copied result), and if ANY operation fails (e.g. `test` mismatch, missing parent/key, bad index), raise `ValueError` without mutating `doc`.\n"
            "- Note on `test`: in Python `True == 1` and `False == 0`, but in JSON `true != 1` and `false != 0`! Handle JSON type equality strictly.\n"
        ),
        "tests": r'''
import copy
orig = {"a/b": 1, "m~n": [10, 20], "flag": True, "nested": {"x": 5}}
snap = copy.deepcopy(orig)
res = apply_json_patch(orig, [
    {"op": "test", "path": "/a~1b", "value": 1},
    {"op": "add", "path": "/m~0n/-", "value": 30},
    {"op": "add", "path": "/m~0n/1", "value": 15},
    {"op": "copy", "from": "/nested", "path": "/nested2"},
    {"op": "replace", "path": "/nested2/x", "value": 99},
    {"op": "move", "from": "/a~1b", "path": "/moved"},
])
assert orig == snap  # original untouched
assert res["m~n"] == [10, 15, 20, 30]
assert res["nested"]["x"] == 5 and res["nested2"]["x"] == 99  # deep copy!
assert res["moved"] == 1 and "a/b" not in res
# ~01 must become ~1, NOT /
assert apply_json_patch({"~1": 42}, [{"op": "replace", "path": "/~01", "value": 99}]) == {"~1": 99}
# Strict JSON bool vs int in test
try:
    apply_json_patch({"flag": True}, [{"op": "test", "path": "/flag", "value": 1}])
    assert False, "True must not equal 1 in JSON test"
except ValueError:
    pass
# Leading zero array index invalid
try:
    apply_json_patch([1, 2], [{"op": "replace", "path": "/01", "value": 9}])
    assert False, "Leading zero index must fail"
except ValueError:
    pass
# Move into own child invalid
try:
    apply_json_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
    assert False, "Move into descendant must fail"
except ValueError:
    pass
# Root replacement
assert apply_json_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1, 2]}]) == [1, 2]
''',
    },
    {
        "id": "exact_rational_calc",
        "prompt": (
            "Implement `eval_exact(expr: str) -> str` in Python (stdlib `fractions.Fraction` allowed).\n"
            "Evaluate an arithmetic expression to an exact reduced fraction string (`\"p/q\"` with `q > 1`, or `\"p\"` if `q == 1`).\n"
            "Grammar & subtle precedence rules:\n"
            "- Binary operators: `+`, `-` (lowest, left-assoc), `*`, `/` (middle, left-assoc), `^` (highest binary, RIGHT-associative: `2^3^2 == 2^(3^2) == 512`).\n"
            "- **CRITICAL unary precedence:** `-2^2 == -(2^2) == -4`, `2^-3 == 1/8`, `2^-3^2 == 2^(-(3^2)) == 1/512`, `--3 == 3`, `(-2)^2 == 4`, `3*-2 == -6`, `2^+3 == 8`.\n"
            "- Integer and decimal literals (e.g. `0.1 + 0.2 == 3/10`, NOT floating-point drift!).\n"
            "- Negative integer exponents allowed (`(2/3)^-2 == 9/4`). Division by zero raises `ZeroDivisionError`.\n"
        ),
        "tests": r'''
assert eval_exact("0.1 + 0.2") == "3/10"
assert eval_exact("2^3^2") == "512"
assert eval_exact("-2^2") == "-4"
assert eval_exact("(-2)^2") == "4"
assert eval_exact("2^-3") == "1/8"
assert eval_exact("2^-3^2") == "1/512"
assert eval_exact("(2/3)^-2") == "9/4"
assert eval_exact("--3 + -+2 * -4") == "11"
assert eval_exact("10 - 3 - 2") == "5"
assert eval_exact("24 / 6 / 2") == "2"
assert eval_exact("-(1 + 2)^2 / (3 * 0.5)") == "-6"
try:
    eval_exact("1 / (2 - 2)")
    assert False
except ZeroDivisionError:
    pass
''',
    },
    {
        "id": "interval_set_64bit",
        "prompt": (
            "Implement class `IntervalSet` in Python representing a set of half-open integer intervals `[l, r)` (with `l < r`, supporting negative and huge 64-bit integers up to `±10^15`).\n"
            "Methods:\n"
            "- `add(l: int, r: int)`: add `[l, r)` (no-op if `l >= r`), merging overlapping/adjacent intervals.\n"
            "- `remove(l: int, r: int)`: remove `[l, r)` (no-op if `l >= r`), splitting intervals as needed.\n"
            "- `contains_point(x: int) -> bool`: True iff `x` is covered.\n"
            "- `contains_range(l: int, r: int) -> bool`: True iff EVERY integer in `[l, r)` is covered (`True` if `l >= r`).\n"
            "- `total_length() -> int`: total number of covered integers.\n"
            "- `intervals() -> list[tuple[int, int]]`: sorted disjoint non-adjacent `(l, r)` list.\n"
            "Must handle 50,000 operations in well under 1 second (use `bisect`).\n"
        ),
        "tests": r'''
s = IntervalSet()
s.add(10, 20)
s.add(20, 30)
assert s.intervals() == [(10, 30)] and s.total_length() == 20
s.remove(15, 25)
assert s.intervals() == [(10, 15), (25, 30)] and s.total_length() == 10
assert s.contains_point(14) is True and s.contains_point(15) is False and s.contains_point(25) is True
assert s.contains_range(10, 15) is True and s.contains_range(10, 16) is False
assert s.contains_range(5, 5) is True
s.add(-10**15, 10**15)
s.remove(-5, 5)
assert s.total_length() == 2 * 10**15 - 10
assert s.contains_range(-10**15, -5) is True and s.contains_range(-6, 6) is False
# Stress against brute force on small domain
import random
rng = random.Random(42)
s2 = IntervalSet()
ref = set()
for _ in range(1000):
    l = rng.randint(-30, 30)
    r = rng.randint(-30, 30)
    if rng.random() < 0.55:
        s2.add(l, r)
        for x in range(l, r): ref.add(x)
    else:
        s2.remove(l, r)
        for x in range(l, r): ref.discard(x)
    assert s2.total_length() == len(ref)
    for x in range(-31, 32):
        assert s2.contains_point(x) == (x in ref)
    ql, qr = rng.randint(-30, 30), rng.randint(-30, 30)
    assert s2.contains_range(ql, qr) == all(x in ref for x in range(ql, qr))
''',
    },
    {
        "id": "semver_resolver",
        "prompt": (
            "Implement `resolve_version(versions: list[str], constraint: str) -> str | None` in Python (stdlib only).\n"
            "Return the HIGHEST SemVer 2.0 version from `versions` matching `constraint` (or `None` if none match).\n"
            "Rules:\n"
            "- SemVer 2.0 format: `MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`.\n"
            "- Precedence: compare MAJOR, MINOR, PATCH as ints; normal version > prerelease (`1.0.0 > 1.0.0-rc.1`); prerelease dot-separated identifiers: numeric < alphanumeric, numeric compared as int (`alpha.2 < alpha.10`), alphanumeric ASCII lex, fewer fields < more fields if prefix matches; `+BUILD` metadata is IGNORED in comparisons and range matching.\n"
            "- Constraints: OR groups separated by `||`; within each group, space-separated comparators (all must hold): `=`, `>=`, `<=`, `>`, `<`, `!=`, `^`, `~`, or exact version (no op).\n"
            "- Caret `^`: `^1.2.3` => `>=1.2.3 <2.0.0`; `^0.2.3` => `>=0.2.3 <0.3.0`; `^0.0.3` => `>=0.0.3 <0.0.4`!\n"
            "- Tilde `~`: `~1.2.3` => `>=1.2.3 <1.3.0`.\n"
            "- **CRITICAL npm/SemVer prerelease rule:** A prerelease version (like `1.5.0-alpha.1`) ONLY matches a comparator set if AT LEAST ONE comparator in that set has a prerelease tag on the SAME `[major, minor, patch]` tuple!\n"
        ),
        "tests": r'''
vs = ["0.0.3", "0.0.4", "0.2.3", "0.2.9", "0.3.0", "1.0.0-alpha.2", "1.0.0-alpha.10", "1.0.0-beta.1", "1.0.0+build.9", "1.2.3", "1.5.0-alpha.1", "1.9.0", "2.0.0-alpha.1", "2.0.0"]
assert resolve_version(vs, "^1.2.3") == "1.9.0"  # must NOT pick 2.0.0-alpha.1!
assert resolve_version(vs, "^0.2.3") == "0.2.9"
assert resolve_version(vs, "^0.0.3") == "0.0.3"
assert resolve_version(vs, "~1.2.3") == "1.2.3"
assert resolve_version(vs, ">=1.0.0-alpha.1 <1.0.0") == "1.0.0-beta.1"
assert resolve_version(vs, ">=1.0.0-alpha.1 <1.0.0-beta.1") == "1.0.0-alpha.10"
assert resolve_version(vs, ">=1.0.0 <1.5.0 || >=2.0.0-alpha.0 <2.0.0") == "2.0.0-alpha.1"
assert resolve_version(vs, ">=1.2.0 <1.9.0") == "1.2.3"  # 1.5.0-alpha.1 excluded!
assert resolve_version(["1.0.0+b1", "1.0.0-rc.1"], ">=1.0.0") == "1.0.0+b1"
''',
    },
    {
        "id": "buddy_allocator_bughunt",
        "prompt": (
            "The Python buddy memory allocator below has MULTIPLE subtle bugs (alignment, coalescing, splitting, double-free, and size bounds). "
            "Fix ALL bugs and return the complete, corrected `BuddyAllocator` class.\n"
            "```python\n"
            "class BuddyAllocator:\n"
            "    def __init__(self, total_size: int, min_block: int = 16):\n"
            "        # total_size and min_block are powers of 2, total_size >= min_block\n"
            "        self.total_size = total_size\n"
            "        self.min_block = min_block\n"
            "        self.free_lists = {}  # size -> sorted list of block start offsets\n"
            "        sz = min_block\n"
            "        while sz <= total_size:\n"
            "            self.free_lists[sz] = []\n"
            "            sz *= 2\n"
            "        self.free_lists[total_size].append(0)\n"
            "        self.allocated = {}  # offset -> block_size\n"
            "\n"
            "    def alloc(self, size: int) -> int | None:\n"
            "        if size <= 0:\n"
            "            return None\n"
            "        # BUG 1: wrong power-of-2 rounding\n"
            "        need = self.min_block\n"
            "        while need < size:\n"
            "            need *= 2\n"
            "        if need > self.total_size:\n"
            "            return None\n"
            "        cur = need\n"
            "        while cur <= self.total_size and not self.free_lists[cur]:\n"
            "            cur *= 2\n"
            "        if cur > self.total_size:\n"
            "            return None\n"
            "        addr = self.free_lists[cur].pop(0)\n"
            "        while cur > need:\n"
            "            cur //= 2\n"
            "            # BUG 2: buddy added without keeping sorted / wrong offset\n"
            "            self.free_lists[cur].append(addr + cur)\n"
            "        self.allocated[addr] = size  # BUG 3: stores requested size instead of block size\n"
            "        return addr\n"
            "\n"
            "    def free(self, addr: int) -> None:\n"
            "        if addr not in self.allocated:\n"
            "            return  # BUG 4: must raise ValueError on invalid/double free\n"
            "        sz = self.allocated.pop(addr)\n"
            "        while sz < self.total_size:\n"
            "            buddy = addr ^ (sz // 2)  # BUG 5: wrong buddy XOR!\n"
            "            if buddy in self.free_lists[sz]:\n"
            "                self.free_lists[sz].remove(buddy)\n"
            "                addr = min(addr, buddy)\n"
            "                sz *= 2\n"
            "            else:\n"
            "                break\n"
            "        self.free_lists[sz].append(addr)\n"
            "```\n"
            "Requirements:\n"
            "- `alloc(size)`: returns lowest-address available offset (always pick smallest offset from free list) of a power-of-2 block `>= max(size, min_block)`, or `None` if OOM or `size <= 0`.\n"
            "- `free(addr)`: raises `ValueError` on invalid or double free; recursively coalesces buddies (`addr ^ sz`) up to `total_size` and keeps free lists sorted.\n"
            "- Also implement `free_bytes() -> int` returning total free bytes.\n"
        ),
        "tests": r'''
import random
ba = BuddyAllocator(1024, 16)
assert ba.free_bytes() == 1024
a = ba.alloc(1)
b = ba.alloc(17)
c = ba.alloc(16)
assert a == 0 and b == 32 and c == 16
assert ba.free_bytes() == 1024 - 16 - 32 - 16
ba.free(a); ba.free(b); ba.free(c)
assert ba.free_bytes() == 1024
assert ba.alloc(1024) == 0
assert ba.alloc(1) is None
ba.free(0)
try:
    ba.free(0)
    assert False, "double free must raise ValueError"
except ValueError:
    pass
# Randomized stress test checking zero overlap & full coalesce back to 1024
rng = random.Random(123)
live = {}
for _ in range(1000):
    if live and rng.random() < 0.45:
        off = rng.choice(list(live.keys()))
        ba.free(off)
        del live[off]
    else:
        req = rng.randint(1, 200)
        off = ba.alloc(req)
        if off is not None:
            blk = 16
            while blk < req: blk *= 2
            assert off % blk == 0
            for o2, b2 in live.items():
                assert off + blk <= o2 or o2 + b2 <= off
            live[off] = blk
for off in list(live.keys()):
    ba.free(off)
assert ba.free_bytes() == 1024 and ba.alloc(1024) == 0
''',
    },
    {
        "id": "regex_backref",
        "prompt": (
            "Implement `regex_fullmatch(pattern: str, text: str) -> bool` in Python WITHOUT importing `re`.\n"
            "Must support:\n"
            "- Literal chars, `.` (any char), escaped chars `\\.`, `\\*`, `\\+`, `\\?`, `\\(`, `\\)`, `\\[`, `\\]`, `\\|`, `\\\\`.\n"
            "- Character classes `[abc]`, ranges `[a-z0-9]`, negated `[^0-9]`, literal `-` at start/end.\n"
            "- Quantifiers `*` (0+), `+` (1+), `?` (0 or 1) on atoms or groups.\n"
            "- Grouping `(...)` and alternation `|` inside or outside groups.\n"
            "- **Backreferences `\\1`..`\\9`** referring to the exact substring matched by capturing group 1..9 (numbered by opening `(`). If a group did not participate in the match, `\\k` fails to match.\n"
            "- **CRITICAL edge case:** Must NOT hang/infinite-loop on nullable quantifiers like `(a*)*` or `(|a)*`!\n"
        ),
        "tests": r'''
assert regex_fullmatch(r"(a+)\1", "aaaa") is True
assert regex_fullmatch(r"(a+)\1", "aaa") is False
assert regex_fullmatch(r"([a-z]+)_\1", "foo_foo") is True
assert regex_fullmatch(r"([a-z]+)_\1", "foo_bar") is False
assert regex_fullmatch(r"(a|ab)\1", "abab") is True
assert regex_fullmatch(r"(a|ab)\1", "aba") is False
assert regex_fullmatch(r"((a)(b))\2\3\1", "ababab") is True
assert regex_fullmatch(r"(a)?\1", "") is False  # unmatched optional group -> \1 must fail!
assert regex_fullmatch(r"(a)?\1", "aa") is True
assert regex_fullmatch(r"[^0-9]+-[0-9]+", "abc-123") is True
assert regex_fullmatch(r"[^0-9]+-[0-9]+", "a1-123") is False
assert regex_fullmatch(r"(a*)*b", "aaaaab") is True
assert regex_fullmatch(r"(a*)*b", "aaaaa") is False  # must NOT infinite-loop!
assert regex_fullmatch(r"(|a)*b", "aaab") is True
assert regex_fullmatch(r"a\.b\+c", "a.b+c") is True
assert regex_fullmatch(r"a\.b\+c", "axb+c") is False
''',
    },
    {
        "id": "lru_ttl_cache",
        "prompt": (
            "Implement class `LruTtlCache` in Python (stdlib only).\n"
            "Constructor: `LruTtlCache(capacity: int)` (`capacity >= 0`).\n"
            "Methods (all timestamps `now_ms: int` are monotonically non-decreasing):\n"
            "- `put(key, value, ttl_ms: int, now_ms: int) -> None`: inserts/updates `key` with expiration `expires_at = now_ms + ttl_ms` (if `ttl_ms <= 0`, key is immediately expired and removed if present; if `capacity == 0`, no-op). Before evicting LRU when at capacity, MUST purge expired entries first so live keys are not needlessly evicted! Updating an existing live key refreshes both its value, TTL, and LRU recency.\n"
            "- `get(key, now_ms: int)`: returns value and marks most-recently-used if present and `now_ms < expires_at`; else removes if expired and returns `None`.\n"
            "- `peek(key, now_ms: int)`: returns value if live WITHOUT changing LRU order (still cleans up if expired, returning `None`).\n"
            "- `size(now_ms: int) -> int`: returns exact count of live (non-expired) keys.\n"
        ),
        "tests": r'''
c = LruTtlCache(2)
c.put("a", 1, ttl_ms=100, now_ms=0)
c.put("b", 2, ttl_ms=500, now_ms=0)
assert c.peek("a", 50) == 1  # must NOT refresh "a" LRU!
assert c.get("a", 50) == 1   # NOW "a" is MRU, "b" is LRU
c.put("c", 3, ttl_ms=500, now_ms=60)  # evicts "b" (LRU), NOT "a"
assert c.get("b", 60) is None and c.get("a", 60) == 1 and c.get("c", 60) == 3
# At now_ms=100, "a" is expired (100 < 100 is False). Putting "d" must purge "a", NOT evict "c"!
c.put("d", 4, ttl_ms=500, now_ms=100)
assert c.get("a", 100) is None and c.get("c", 100) == 3 and c.get("d", 100) == 4
assert c.size(100) == 2
# ttl_ms <= 0 deletes existing key
c.put("c", 99, ttl_ms=0, now_ms=100)
assert c.get("c", 100) is None and c.size(100) == 1
# Boundary: expires_at == now_ms is expired
c.put("k", 7, ttl_ms=10, now_ms=200)
assert c.get("k", 209) == 7 and c.get("k", 210) is None
''',
    },
    {
        "id": "lex_topo_or_cycle",
        "prompt": (
            "Implement `topo_or_min_cycle(n: int, edges: list[tuple[int, int]]) -> tuple[str, list[int]]` in Python (stdlib only).\n"
            "Given a directed graph on vertices `0..n-1` (may contain duplicate edges, self-loops, disconnected components):\n"
            "- If the graph is a DAG, return `(\"dag\", order)` where `order` is the **lexicographically smallest** topological ordering of `0..n-1`.\n"
            "- If the graph has a cycle, return `(\"cycle\", cycle_nodes)` where `cycle_nodes` is a **valid elementary directed cycle** `[v0, v1, ..., vk]` (with edge `v_i -> v_{i+1}` and `vk -> v0`, all `v_i` distinct; for a self-loop `u -> u`, return `[u]`) that starts at the **smallest possible vertex `v0`** and among elementary cycles containing `v0` has the **shortest length** (tie-break: lexicographically smallest list).\n"
        ),
        "tests": r'''
kind, res = topo_or_min_cycle(4, [(2, 3), (0, 3), (0, 3)])
assert kind == "dag" and res == [0, 1, 2, 3]
kind, res = topo_or_min_cycle(4, [(3, 1), (1, 0), (2, 0)])
assert kind == "dag" and res == [2, 3, 1, 0]
# Self-loop at 2, longer cycle at 0->1->0: 0 < 2 so must pick [0, 1]!
kind, res = topo_or_min_cycle(3, [(2, 2), (0, 1), (1, 0)])
assert kind == "cycle" and res == [0, 1]
# Self-loop at 0 beats 0->1->0 (same min vertex 0, shorter length 1 < 2!)
kind, res = topo_or_min_cycle(3, [(0, 0), (0, 1), (1, 0)])
assert kind == "cycle" and res == [0]
# Two length-3 cycles starting at 1: [1, 2, 4] vs [1, 3, 2] -> [1, 2, 4] is lex smaller!
kind, res = topo_or_min_cycle(5, [(0, 1), (1, 3), (3, 2), (2, 1), (1, 2), (2, 4), (4, 1)])
assert kind == "cycle" and res == [1, 2, 4]
''',
    },
    {
        "id": "myers_diff_patch",
        "prompt": (
            "Implement `make_patch(old: str, new: str) -> list[tuple]` and `apply_patch(old: str, patch: list[tuple]) -> str` in Python (stdlib only, do NOT use `difflib`).\n"
            "- Represent lines cleanly preserving exact trailing newlines (including empty strings, single line without trailing `\\n`, adding/removing final `\\n`, multi-line edits).\n"
            "- `make_patch` must produce a minimal edit script (only changed/inserted/deleted operations, NOT storing unchanged lines as copies of the whole file when unchanged!).\n"
            "- `apply_patch(old, make_patch(old, new)) == new` MUST hold for ALL strings, and applying a patch to a mismatched `old` string must raise `ValueError`.\n"
        ),
        "tests": r'''
pairs = [
    ("", ""),
    ("", "hello"),
    ("hello", ""),
    ("a\nb\nc", "a\nb\nc\n"),
    ("a\nb\nc\n", "a\nb\nc"),
    ("a\nb\nc\nd\ne\n", "a\nx\nc\ny\nz\ne\n"),
    ("\n\n", "\n"),
    ("line1\nline2\nline3", "line0\nline1\nline3\nline4"),
]
for old, new in pairs:
    p = make_patch(old, new)
    assert apply_patch(old, p) == new, f"Failed on {old!r} -> {new!r}"
# Check patch is actually compact on a 500-line file with 1 line changed
big_old = "\n".join(f"line_{i}" for i in range(500)) + "\n"
big_new = big_old.replace("line_250\n", "CHANGED_250\n")
p_big = make_patch(big_old, big_new)
assert len(p_big) <= 4, f"Patch not minimal: {len(p_big)} ops"
assert apply_patch(big_old, p_big) == big_new
# Mismatched base raises ValueError
try:
    apply_patch("completely different\n", p_big)
    assert False, "Expected ValueError on mismatched base"
except ValueError:
    pass
''',
    },
]


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the longest python block (sometimes models include a tiny snippet then full code)
        return max(blocks, key=len)
    return text


def call_model(base_url: str, model_spec: str, prompt: str, max_tokens: int = 4096) -> dict:
    if "@" in model_spec:
        model, effort = model_spec.split("@", 1)
    else:
        model, effort = model_spec, "max"
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "reasoning_effort": effort,
        "enable_thinking": True,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning_len": len(msg.get("reasoning_content") or ""),
        "usage": data.get("usage", {}),
        "elapsed_s": round(elapsed_s, 2),
    }


def run_tests(code: str, tests: str) -> tuple[bool, str]:
    script = code + "\n\n# === HIDDEN TESTS ===\n" + tests + "\nprint('__ALL_PASS__')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            text=True,
            timeout=10,
        )
        ok = proc.returncode == 0 and "__ALL_PASS__" in proc.stdout
        err = "" if ok else (proc.stderr.strip() or proc.stdout.strip())[-400:]
        return ok, err
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT (>10s)"
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--models", nargs="+", default=["glm-5.3-flash@low", "glm-5.3-flash@max", "glm-5.3-flash-think", "glm-5.3-flash-pro"])
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    report = {"base_url": args.base_url, "num_problems": len(PROBLEMS), "models": {}}

    for model in args.models:
        print(f"\n================ MODEL: {model} ================", flush=True)
        passed = 0
        total_s = 0.0
        rows = []
        for idx, prob in enumerate(PROBLEMS, 1):
            try:
                res = call_model(args.base_url, model, prob["prompt"], max_tokens=args.max_tokens)
                code = extract_python_code(res["content"])
                ok, err = run_tests(code, prob["tests"])
                total_s += res["elapsed_s"]
                if ok:
                    passed += 1
                status = "PASS" if ok else "FAIL"
                print(
                    f"[{idx:02d}/{len(PROBLEMS)}] {prob['id']:<24} {status}  "
                    f"({res['elapsed_s']:5.1f}s | comp={res['usage'].get('completion_tokens', 0)} tok)"
                    + (f"  err={err.splitlines()[-1][:90]}" if not ok and err else ""),
                    flush=True,
                )
                rows.append({
                    "id": prob["id"],
                    "passed": ok,
                    "elapsed_s": res["elapsed_s"],
                    "completion_tokens": res["usage"].get("completion_tokens", 0),
                    "cached_tokens": res["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0),
                    "error": err,
                })
            except Exception as e:
                print(f"[{idx:02d}/{len(PROBLEMS)}] {prob['id']:<24} ERROR ({e})", flush=True)
                rows.append({"id": prob["id"], "passed": False, "error": str(e)})
        pct = 100.0 * passed / len(PROBLEMS)
        print(f"==> {model}: {passed}/{len(PROBLEMS)} PASSED ({pct:.1f}%) in {total_s:.1f}s", flush=True)
        report["models"][model] = {
            "passed": passed,
            "total": len(PROBLEMS),
            "pass_rate_pct": round(pct, 1),
            "total_time_s": round(total_s, 1),
            "problems": rows,
        }

    print("\n================ SUMMARY ================", flush=True)
    for m, info in report["models"].items():
        print(f"  {m:<24} : {info['passed']:2d}/{info['total']} ({info['pass_rate_pct']:5.1f}%) | {info['total_time_s']:6.1f}s", flush=True)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved benchmark report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
