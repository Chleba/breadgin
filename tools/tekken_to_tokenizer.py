#!/usr/bin/env python3
"""Convert a Mistral tekken.json into an HF-`tokenizers`-compatible tokenizer.json.

The engine (crates/engine) uses the HF `tokenizers` Rust crate (0.21), which
consumes `tokenizer.json`. Mistral ships `tekken.json` (tiktoken-style BPE:
ranked byte vocab + regex pre-tokenization pattern, no explicit merge table).

This script:
  1. rebuilds the BPE merge table from the ranked vocab (for each token T of
     rank r, simulate tiktoken BPE on T's bytes using only ranks < r; the final
     merge pair (a, b) is the training split that created T),
  2. maps ids: special tokens keep their tekken rank (0..999), regular tokens
     get id = 1000 + rank (tekken `default_num_special_tokens` = 1000),
  3. emits a tokenizer.json with a Split pre-tokenizer using the tekken
     pattern followed by a ByteLevel (use_regex=false) byte->unicode mapping,
     a ByteLevel decoder, and the special tokens as added tokens,
  4. computes reference encodings for a set of sample strings with a pure
     python tiktoken-style BPE and writes them to
     tokenizer_check_vectors.json (consumed by the Rust ignored test
     `nemochonk::chat::tests::tokenizer_json_roundtrip`).

Usage:
    python3 tools/tekken_to_tokenizer.py <tekken.json> <output_dir>

No third-party python packages are required (the tekken regex is compiled with
stdlib `re` after expanding \\p{...} classes into explicit unicode ranges built
from `unicodedata`).
"""

import base64
import json
import re
import sys
import unicodedata
from pathlib import Path

# ---------------------------------------------------------------------------
# Unicode character-class expansion (stdlib `re` has no \p{...})
# ---------------------------------------------------------------------------

def _build_ranges(pred):
    """Compact inclusive codepoint ranges [start, end] for codepoints matching pred."""
    ranges = []
    start = None
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:  # surrogates: not valid scalar values
            if start is not None:
                ranges.append((start, cp - 1))
                start = None
            continue
        if pred(cp):
            if start is None:
                start = cp
        else:
            if start is not None:
                ranges.append((start, cp - 1))
                start = None
    if start is not None:
        ranges.append((start, 0x10FFFF))
    return ranges


def _ranges_to_class(ranges):
    """Render ranges as a regex character-class body (escaped)."""
    parts = []
    for a, b in ranges:
        if a == b:
            parts.append(_chr_class_escape(a))
        elif b == a + 1:
            parts.append(_chr_class_escape(a) + _chr_class_escape(b))
        else:
            parts.append(_chr_class_escape(a) + "-" + _chr_class_escape(b))
    return "".join(parts)


def _chr_class_escape(cp):
    ch = chr(cp)
    if ch in "]\\^-":
        return "\\%s" % ch
    if cp < 0x20 or cp == 0x7F:
        return "\\u%04x" % cp
    return ch


def _cat(cp):
    return unicodedata.category(chr(cp))


def _build_class_cache():
    cats = {
        "L": lambda cp: _cat(cp).startswith("L"),
        "Lu": lambda cp: _cat(cp) == "Lu",
        "Ll": lambda cp: _cat(cp) == "Ll",
        "Lt": lambda cp: _cat(cp) == "Lt",
        "Lm": lambda cp: _cat(cp) == "Lm",
        "Lo": lambda cp: _cat(cp) == "Lo",
        "M": lambda cp: _cat(cp).startswith("M"),
        "N": lambda cp: _cat(cp).startswith("N"),
    }
    return {name: _ranges_to_class(_build_ranges(pred)) for name, pred in cats.items()}


def expand_tekken_pattern(pattern, class_cache):
    """Replace \\p{X} with explicit character classes.

    Bracket-aware: inside a [...] class the body is inserted bare, outside a
    class it is wrapped in brackets.
    """
    out = []
    i = 0
    in_class = False
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\" and i + 1 < len(pattern) and pattern[i + 1] == "p":
            j = pattern.index("}", i)
            name = pattern[i + 3 : j]  # skip \\p{
            if name not in class_cache:
                raise ValueError("unsupported unicode class \\p{%s}" % name)
            body = class_cache[name]
            out.append(body if in_class else "[" + body + "]")
            i = j + 1
            continue
        if ch == "[" and not in_class:
            in_class = True
        elif ch == "]" and in_class:
            in_class = False
        out.append(ch)
        i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# GPT-2 style byte <-> unicode mapping (same as tiktoken/HF ByteLevel)
# ---------------------------------------------------------------------------

def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_UNI = bytes_to_unicode()


def bytes_to_token_str(b: bytes) -> str:
    return "".join(BYTE_UNI[byte] for byte in b)


# ---------------------------------------------------------------------------
# tiktoken-style BPE over raw bytes
# ---------------------------------------------------------------------------

def bpe_merge_parts(piece: bytes, ranks: dict, max_rank: int = None):
    """tiktoken byte_pair_merge: repeatedly merge the adjacent pair whose
    concatenation has the lowest rank. Returns the list of byte-string parts.
    If max_rank is given, only tokens with rank < max_rank may be merged."""
    parts = [bytes([b]) for b in piece]
    while len(parts) > 1:
        best_rank = None
        best_idx = None
        for i in range(len(parts) - 1):
            cat = parts[i] + parts[i + 1]
            r = ranks.get(cat)
            if r is not None and (max_rank is None or r < max_rank):
                if best_rank is None or r < best_rank:
                    best_rank = r
                    best_idx = i
        if best_idx is None:
            break
        parts[best_idx] = parts[best_idx] + parts[best_idx + 1]
        del parts[best_idx + 1]
    return parts


def build_merges(vocab_bytes_by_rank):
    """Reconstruct the merge table: for each multi-byte token T (in rank order),
    simulate BPE on T's bytes with ranks < rank(T); the final pair is the
    training split of T."""
    ranks = {tok: r for r, tok in enumerate(vocab_bytes_by_rank)}
    merges = []
    fallback = 0
    for r, tok in enumerate(vocab_bytes_by_rank):
        if len(tok) < 2:
            continue
        parts = bpe_merge_parts(tok, ranks, max_rank=r)
        if len(parts) == 2:
            merges.append((parts[0], parts[1]))
        else:
            # Fallback: leftmost split into two known tokens.
            done = False
            for i in range(1, len(tok)):
                a, b = tok[:i], tok[i:]
                if a in ranks and b in ranks:
                    merges.append((a, b))
                    done = True
                    break
            if not done:
                raise ValueError("no valid split for token rank %d (%r)" % (r, tok))
            fallback += 1
    if fallback:
        print("warning: %d tokens needed fallback split" % fallback, file=sys.stderr)
    return merges


def encode_text(text: str, pretoken_re, ranks) -> list:
    """Reference tiktoken-style encoding of `text` (regular tokens only)."""
    ids = []
    for piece in pretoken_re.findall(text):
        parts = bpe_merge_parts(piece.encode("utf-8"), ranks)
        ids.extend(1000 + ranks[p] for p in parts)
    return ids


# ---------------------------------------------------------------------------

SAMPLES = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "Le café est très bon, n'est-ce pas?",
    "日本語のテキストです。",
    "Emoji test: 🎉🚀🌍 — done.",
    "Numbers: 1234567890 and 42 and 007.",
    "def foo(x):\n    return x + 1\n",
    "  leading spaces and trailing   ",
    "tab\there\ttabs",
    "MIXEDCase123with456Numbers",
    "Ünïcödé àccents: ñ, ö, ü, ç",
    "a",
    "",
    "https://example.com/path?query=1&x=2#frag",
    "<html><body>Hi</body></html>",
    "C++ and C# and F*ck... punctuation!!!",
    "한국어 텍스트",
    "Привет, мир!",
    "x" * 50,
]


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    tekken_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    print("loading %s ..." % tekken_path)
    tekken = json.loads(tekken_path.read_text())
    config = tekken["config"]
    num_special = config["default_num_special_tokens"]
    vocab_size = config["default_vocab_size"]
    pattern = config["pattern"]
    assert config["num_vocab_tokens"] == vocab_size

    special_tokens = tekken["special_tokens"]
    vocab = tekken["vocab"]
    assert len(special_tokens) == num_special, (len(special_tokens), num_special)
    assert len(vocab) + num_special == vocab_size

    # --- id mapping ---------------------------------------------------------
    # special tokens: id = tekken rank (0..999); regular tokens: id = 1000 + rank
    id_to_piece = {}
    for st in special_tokens:
        assert st["rank"] not in id_to_piece
        id_to_piece[st["rank"]] = st["token_str"]
    vocab_bytes_by_rank = [None] * len(vocab)
    for entry in vocab:
        raw = base64.b64decode(entry["token_bytes"])
        tid = num_special + entry["rank"]
        assert tid not in id_to_piece
        vocab_bytes_by_rank[entry["rank"]] = raw
        id_to_piece[tid] = raw
    assert len(id_to_piece) == vocab_size

    # --- rebuild merges -----------------------------------------------------
    print("rebuilding BPE merges for %d vocab tokens ..." % len(vocab))
    merges = build_merges(vocab_bytes_by_rank)
    print("built %d merges" % len(merges))

    # --- model vocab in byte->unicode alphabet ------------------------------
    # Special tokens are included in the model vocab too (standard HF practice):
    # the `tokenizers` crate only honors explicit added-token ids when the id is
    # claimed by the model vocab.
    model_vocab = {}
    for st in special_tokens:
        model_vocab[st["token_str"]] = st["rank"]
    for r, raw in enumerate(vocab_bytes_by_rank):
        model_vocab[bytes_to_token_str(raw)] = num_special + r
    assert len(model_vocab) == vocab_size

    # --- pretokenizer regex --------------------------------------------------
    print("expanding tekken pattern ...")
    class_cache = _build_class_cache()
    py_pattern = expand_tekken_pattern(pattern, class_cache)
    pretoken_re = re.compile(py_pattern)

    # --- assemble tokenizer.json ---------------------------------------------
    added_tokens = []
    for st in special_tokens:
        added_tokens.append(
            {
                "id": st["rank"],
                "content": st["token_str"],
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        )
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": pattern},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": model_vocab,
            "merges": [[bytes_to_token_str(a), bytes_to_token_str(b)] for a, b in merges],
        },
    }
    out_path = out_dir / "tokenizer.json"
    out_path.write_text(json.dumps(tokenizer_json, ensure_ascii=False))
    print("wrote %s (%.1f MB)" % (out_path, out_path.stat().st_size / 1e6))

    # --- reference check vectors ---------------------------------------------
    ranks = {tok: r for r, tok in enumerate(vocab_bytes_by_rank)}
    vectors = []
    for text in SAMPLES:
        ids = encode_text(text, pretoken_re, ranks)
        vectors.append({"text": text, "ids": ids})
    # special-token id spot checks
    special_ids = {st["token_str"]: st["rank"] for st in special_tokens}
    vectors.append(
        {
            "text": "[INST]hi[/INST]",
            "ids_with_special": [special_ids["[INST]"]]
            + encode_text("hi", pretoken_re, ranks)
            + [special_ids["[/INST]"]],
        }
    )
    check = {
        "source": str(tekken_path),
        "vocab_size": vocab_size,
        "num_special_tokens": num_special,
        "bos_id": special_ids["<s>"],
        "eos_id": special_ids["</s>"],
        "samples": vectors,
    }
    check_path = out_dir / "tokenizer_check_vectors.json"
    check_path.write_text(json.dumps(check, ensure_ascii=False, indent=1))
    print("wrote %s" % check_path)

    # quick self-check: decode reference ids back to text
    for v in vectors:
        if "ids" not in v:
            continue
        text = v["text"]
        ids = v["ids"]
        acc = b""
        for i in ids:
            acc += id_to_piece[i] if isinstance(id_to_piece[i], bytes) else id_to_piece[i].encode("utf-8")
        assert acc.decode("utf-8") == text, "roundtrip failed for %r" % text
    print("reference round-trip OK for %d samples" % len(vectors))


if __name__ == "__main__":
    main()
