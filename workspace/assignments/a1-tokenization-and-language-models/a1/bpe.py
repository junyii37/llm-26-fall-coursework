"""A1 Part 1: GPT-2 pre-tokenizer and byte-level BPE (train, encode, decode).

Standard library only. See README.md for the exact rules and the tie-break.
"""

from __future__ import annotations

import heapq
import re
from collections import Counter, defaultdict

# GPT-2's pattern in Python `re` syntax. Python has no \p{L} / \p{N}: a letter is [^\W\d_]
# and a digit is \d. The "other" branch must then be "non-space that is neither letter nor
# digit" written as a lookahead, because [^\s\w] would silently drop underscores (\w includes
# "_") and break the round trip. Every character lands in exactly one branch. Known difference
# from tiktoken: numerals that are not decimal digits (², ½, Ⅻ) count as \w but not \d in
# Python, so they join the letter branch here, while GPT-2's \p{N} puts them with digits.
GPT2_PATTERN = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d"  # contraction suffixes
    r"| ?[^\W\d_]+"  # optional space + letters
    r"| ?\d+"  # optional space + decimal digits
    r"| ?(?:(?![^\W\d_]|\d)\S)+"  # optional space + run of other non-space characters (punctuation, _, symbols)
    r"|\s+(?!\S)"  # whitespace not followed by a non-space (the run keeps its last space for the next word)
    r"|\s+"  # any remaining whitespace
)


def pretokenize(text: str) -> list[str]:
    """Chunk text with the GPT-2 rules; chunks concatenate back to the input."""
    return GPT2_PATTERN.findall(text)


def _pair_counts(chunks: dict[tuple[bytes, ...], int]) -> Counter:
    counts: Counter = Counter()
    for symbols, n in chunks.items():
        for a, b in zip(symbols, symbols[1:]):
            counts[(a, b)] += n
    return counts


def _merge_symbols(symbols: tuple[bytes, ...], pair: tuple[bytes, bytes]) -> tuple[bytes, ...]:
    out: list[bytes] = []
    i = 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


class _DescendingPair:
    """Reverse pair ordering so heap ties choose the lexicographically greater pair."""

    __slots__ = ("pair",)

    def __init__(self, pair: tuple[bytes, bytes]):
        self.pair = pair

    def __lt__(self, other: "_DescendingPair") -> bool:
        return self.pair > other.pair

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _DescendingPair) and self.pair == other.pair


def _merge_chunk_by_rank(symbols: tuple[bytes, ...], ranks: dict[tuple[bytes, bytes], int]) -> list[bytes]:
    """Apply learned merges in rank order with a heap of the currently adjacent pairs."""
    size = len(symbols)
    if size < 2:
        return list(symbols)

    pieces = list(symbols)
    previous = [i - 1 for i in range(size)]
    following = [i + 1 for i in range(size)]
    following[-1] = -1
    alive = [True] * size
    candidates: list[tuple[int, int]] = []

    def add_candidate(left: int) -> None:
        right = following[left]
        if right >= 0:
            rank = ranks.get((pieces[left], pieces[right]))
            if rank is not None:
                heapq.heappush(candidates, (rank, left))

    for i in range(size - 1):
        add_candidate(i)

    while candidates:
        rank, left = heapq.heappop(candidates)
        if not alive[left]:
            continue
        right = following[left]
        if right < 0 or not alive[right]:
            continue
        pair = (pieces[left], pieces[right])
        if ranks.get(pair) != rank:
            continue

        pieces[left] += pieces[right]
        alive[right] = False
        after = following[right]
        following[left] = after
        if after >= 0:
            previous[after] = left
        if previous[left] >= 0:
            add_candidate(previous[left])
        add_candidate(left)

    out: list[bytes] = []
    i = 0
    while i >= 0:
        if alive[i]:
            out.append(pieces[i])
        i = following[i]
    return out


def train_bpe(text: str, vocab_size: int) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Learn byte-level BPE merges inside pre-tokenized chunks.

    Start from the 256 single-byte tokens. Repeat until the vocabulary has
    ``vocab_size`` entries or no pair remains: maintain adjacent-pair counts
    weighted by chunk frequency, merge the most frequent pair, and break ties
    by the lexicographically greater pair of byte strings. Update counts only
    for chunks containing the selected pair; all other counts stay valid.
    Returns (vocab: id -> bytes, merges in learned order).
    """
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    merges: list[tuple[bytes, bytes]] = []
    if vocab_size <= len(vocab):
        return vocab, merges

    chunks: dict[tuple[bytes, ...], int] = Counter(
        tuple(bytes((byte,)) for byte in chunk.encode("utf-8"))
        for chunk in pretokenize(text)
    )
    pair_counts = _pair_counts(chunks)
    pair_chunks: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = defaultdict(set)
    for symbols in chunks:
        for pair in set(zip(symbols, symbols[1:])):
            pair_chunks[pair].add(symbols)

    versions: dict[tuple[bytes, bytes], int] = defaultdict(int)
    heap: list[tuple[int, _DescendingPair, int, tuple[bytes, bytes]]] = []

    def queue_pair(pair: tuple[bytes, bytes], count: int) -> None:
        versions[pair] += 1
        if count > 0:
            heapq.heappush(heap, (-count, _DescendingPair(pair), versions[pair], pair))

    for pair, count in pair_counts.items():
        queue_pair(pair, count)

    while len(vocab) < vocab_size:
        best: tuple[bytes, bytes] | None = None
        while heap:
            negative_count, _, version, candidate = heapq.heappop(heap)
            if version == versions[candidate] and pair_counts.get(candidate, 0) == -negative_count:
                best = candidate
                break
        if best is None:
            break

        affected = tuple(pair_chunks.get(best, ()))
        deltas: Counter = Counter()
        merged_chunks: Counter = Counter()
        for old_symbols in affected:
            frequency = chunks.pop(old_symbols, 0)
            if not frequency:
                continue
            for old_pair in zip(old_symbols, old_symbols[1:]):
                deltas[old_pair] -= frequency
                members = pair_chunks.get(old_pair)
                if members is not None:
                    members.discard(old_symbols)
                    if not members:
                        del pair_chunks[old_pair]
            merged_chunks[_merge_symbols(old_symbols, best)] += frequency

        for new_symbols, frequency in merged_chunks.items():
            chunks[new_symbols] = chunks.get(new_symbols, 0) + frequency
            for new_pair in zip(new_symbols, new_symbols[1:]):
                deltas[new_pair] += frequency
                pair_chunks[new_pair].add(new_symbols)

        for pair, change in deltas.items():
            if not change:
                continue
            updated = pair_counts.get(pair, 0) + change
            if updated < 0:
                raise AssertionError("incremental BPE pair count became negative")
            if updated:
                pair_counts[pair] = updated
            else:
                pair_counts.pop(pair, None)
            queue_pair(pair, updated)

        merges.append(best)
        vocab[len(vocab)] = best[0] + best[1]
    return vocab, merges


def encode(text: str, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]]) -> list[int]:
    """Apply the merges in learned order inside each chunk; return token ids."""
    token_ids = {piece: token_id for token_id, piece in vocab.items()}
    ranks = {pair: rank for rank, pair in enumerate(merges)}
    encoded: list[int] = []
    for chunk in pretokenize(text):
        symbols = tuple(bytes((byte,)) for byte in chunk.encode("utf-8"))
        for piece in _merge_chunk_by_rank(symbols, ranks):
            encoded.append(token_ids[piece])
    return encoded


def decode(ids: list[int], vocab: dict[int, bytes]) -> str:
    """Concatenate the bytes of the ids and decode UTF-8 (errors="replace")."""
    return b"".join(vocab[token_id] for token_id in ids).decode("utf-8", errors="replace")
