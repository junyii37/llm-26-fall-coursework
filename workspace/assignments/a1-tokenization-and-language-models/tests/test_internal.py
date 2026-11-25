"""Additional private checks for edge cases required by the A1 specification."""

import math
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from a1.bpe import decode, encode, pretokenize, train_bpe  # noqa: E402
from a1.evaluate import score  # noqa: E402
from a1.ngram import BOS, EOS, NGramLM  # noqa: E402
from a1.nplm import (  # noqa: E402
    NeuralNGramLM,
    log2_prob as neural_log2_prob,
    make_examples,
    nearest_neighbours,
    parameter_count,
    train as train_neural,
)


def test_pretokenizer_preserves_all_unicode_input():
    samples = ["", "a_b", "x²y", "  two  spaces", "复旦 NLP!\n\t", "can't 123"]
    for text in samples:
        pieces = pretokenize(text)
        assert "".join(pieces) == text


def test_bpe_uses_lexicographically_greater_pair_for_ties():
    vocab, merges = train_bpe("ab ac", 257)
    assert len(merges) == 1
    assert merges[0] == (b"a", b"c")
    assert vocab[256] == b"ac"


def test_bpe_counts_overlapping_pairs_and_rank_encoder_matches_sequential_merges():
    vocab, merges = train_bpe("aaa", 258)
    assert merges == [(b"a", b"a"), (b"aa", b"a")]
    assert len(vocab) == 258  # the first merge counts both overlapping positions

    vocab, merges = train_bpe("banana bandana banana", 275)
    for text in ["banana", " bandana", "banana bandana", "unseen 中文!", ""]:
        expected = _naive_encode_pieces(text, merges)
        ids = encode(text, vocab, merges)
        assert [vocab[token_id] for token_id in ids] == expected
        assert decode(ids, vocab) == text


def _naive_merge(symbols, pair):
    """Independent left-to-right merge oracle; deliberately avoids production helpers."""
    result = []
    index = 0
    while index < len(symbols):
        if index + 1 < len(symbols) and (symbols[index], symbols[index + 1]) == pair:
            result.append(symbols[index] + symbols[index + 1])
            index += 2
        else:
            result.append(symbols[index])
            index += 1
    return tuple(result)


def _naive_train_bpe(text, vocab_size):
    chunks = {}
    for chunk in pretokenize(text):
        symbols = tuple(bytes([byte]) for byte in chunk.encode("utf-8"))
        chunks[symbols] = chunks.get(symbols, 0) + 1
    vocab = {byte: bytes([byte]) for byte in range(256)}
    merges = []
    while len(vocab) < vocab_size:
        counts = {}
        for symbols, frequency in chunks.items():
            for pair in zip(symbols, symbols[1:]):
                counts[pair] = counts.get(pair, 0) + frequency
        if not counts:
            break
        best_count = max(counts.values())
        best = max(pair for pair, count in counts.items() if count == best_count)
        next_chunks = {}
        for symbols, frequency in chunks.items():
            merged = _naive_merge(symbols, best)
            next_chunks[merged] = next_chunks.get(merged, 0) + frequency
        chunks = next_chunks
        merges.append(best)
        vocab[len(vocab)] = best[0] + best[1]
    return vocab, merges


def _naive_encode_pieces(text, merges):
    result = []
    for chunk in pretokenize(text):
        symbols = tuple(bytes([byte]) for byte in chunk.encode("utf-8"))
        for pair in merges:
            symbols = _naive_merge(symbols, pair)
        result.extend(symbols)
    return result


def test_incremental_bpe_matches_independent_full_recount_on_random_unicode():
    rng = random.Random(20260930)
    alphabet = "abacabadab猫犬é🙂_!?"
    for _ in range(40):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 38)))
        target_vocab = rng.randrange(257, 276)
        actual_vocab, actual_merges = train_bpe(text, target_vocab)
        expected_vocab, expected_merges = _naive_train_bpe(text, target_vocab)
        assert actual_merges == expected_merges
        assert actual_vocab == expected_vocab
        ids = encode(text, actual_vocab, actual_merges)
        assert decode(ids, actual_vocab) == text


def test_bpe_round_trip_on_officially_used_empty_ascii_and_unicode_cases():
    text = "Hello, how are you? Héllò hôw are ü? 🙃 复旦 NLP!"
    vocab, merges = train_bpe(text, 320)
    for sample in ["", "s", "🙃", "Hello, how are you?", "Héllò hôw are ü? 🙃", text]:
        token_ids = encode(sample, vocab, merges)
        assert decode(token_ids, vocab) == sample


def test_ngram_smoothing_and_interpolation_are_distributions_for_unseen_histories():
    lm = NGramLM(3, 5).fit([[0, 1, 0], [2, 1]])
    for history in [[BOS, BOS], [77, 88], [0, 1]]:
        add_total = sum(lm.prob_add(history, token, 0.5) for token in range(5)) + lm.prob_add(history, EOS, 0.5)
        interp_total = sum(lm.prob_interp(history, token) for token in range(5)) + lm.prob_interp(history, EOS)
        assert math.isclose(add_total, 1.0, abs_tol=1e-12)
        assert math.isclose(interp_total, 1.0, abs_tol=1e-12)


def test_interpolation_em_likelihood_is_monotonic_at_every_iteration():
    lm = NGramLM(3, 5).fit([[0, 1, 2, 1], [2, 1, 0], [1, 1, 2]])
    dev = [[0, 1, 2], [4, 3, 1]]
    scores = []
    for _ in range(20):
        score = sum(lm.log2_prob(ids, "interp")[0] for ids in dev)
        scores.append(score)
        lm.tune(dev, iterations=1)
    score = sum(lm.log2_prob(ids, "interp")[0] for ids in dev)
    scores.append(score)
    assert all(after >= before - 1e-10 for before, after in zip(scores, scores[1:]))
    assert math.isclose(sum(lm.weights), 1.0, abs_tol=1e-12)
    traced = NGramLM(3, 5).fit([[0, 1, 2, 1], [2, 1, 0], [1, 1, 2]])
    trace = []
    traced_weights = traced.tune(dev, iterations=20, trace=trace)
    assert len(trace) == 21 and trace[-1]["weights"] == traced_weights
    assert all(b["log2_likelihood"] >= a["log2_likelihood"] - 1e-10
               for a, b in zip(trace, trace[1:]))


def test_ngram_probabilities_match_independent_counts_and_include_eos():
    from collections import Counter
    from itertools import product

    sequences = [[0, 1, 0], [2, 1], []]
    vocab_size = 3
    for order in (1, 2, 3, 4):
        lm = NGramLM(order, vocab_size).fit(sequences)
        counts = [Counter() for _ in range(order + 1)]
        totals = [Counter() for _ in range(order + 1)]
        for sequence in sequences:
            padded = [BOS] * (order - 1) + sequence + [EOS]
            for position in range(order - 1, len(padded)):
                for k in range(1, order + 1):
                    history = tuple(padded[max(0, position - k + 1):position]) if k > 1 else ()
                    counts[k][(history, padded[position])] += 1
                    totals[k][history] += 1
        candidates = list(range(vocab_size)) + [EOS]
        histories = [[], [BOS], [BOS, BOS], [BOS, BOS, BOS], [9], [0], [0, 1]]
        for history in histories:
            for token in candidates:
                h = tuple(history[-(order - 1):]) if order > 1 else ()
                expected = counts[order][(h, token)] / totals[order][h] if totals[order][h] else 0.0
                assert math.isclose(lm.prob_mle(history, token), expected, abs_tol=1e-12)
                assert lm.prob_add(history, token, 0.25) > 0
            assert math.isclose(
                sum(lm.prob_add(history, token, 0.25) for token in candidates), 1.0, abs_tol=1e-12
            )


def test_mle_floor_scores_eos_and_sampler_respects_id_range():
    lm = NGramLM(2, 4).fit([[0, 1], [2]])
    log2p, count = lm.log2_prob([3, 3], kind="mle")
    assert count == 3  # two ids plus EOS
    assert math.isfinite(log2p)
    sample = lm.sample(random.Random(7), max_tokens=50)
    assert len(sample) <= 50
    assert all(0 <= token < 4 for token in sample)


def test_mle_scoring_is_normalized_for_unseen_histories():
    lm = NGramLM(2, 4).fit([[0, 1], [2]])
    floor = 1e-6
    uniform = 1.0 / 5
    # Token 3 is unseen after BOS, and its one-token history is also unseen.
    first_probability = floor * uniform
    eos_log2, _ = lm.log2_prob([3], kind="mle")
    probabilities = [2 ** eos_log2 / first_probability]
    for token in range(4):
        total = lm.totals[2].get((token,), 0)
        last_eos = ((1 - floor) * lm.prob_mle([token], EOS) + floor * uniform
                    if total else uniform)
        sequence_log2, _ = lm.log2_prob([3, token], kind="mle")
        probabilities.append(2 ** sequence_log2 / first_probability / last_eos)
    assert all(math.isclose(p, uniform, rel_tol=1e-12) for p in probabilities)
    assert math.isclose(sum(probabilities), 1.0, abs_tol=1e-12)
    assert all(lm.prob_mle([3], token) == 0 for token in list(range(4)) + [EOS])


def test_mle_scoring_empty_training_uses_uniform_distribution():
    lm = NGramLM(1, 3).fit([])
    eos_log2, count = lm.log2_prob([], kind="mle")
    assert count == 1
    probabilities = [2 ** eos_log2]
    for token in range(3):
        log2p, n = lm.log2_prob([token], kind="mle")
        assert n == 2
        probabilities.append(2 ** (log2p - eos_log2))
    assert all(math.isclose(p, 0.25, abs_tol=1e-12) for p in probabilities)
    assert math.isclose(sum(probabilities), 1.0, abs_tol=1e-12)


def test_ngram_short_histories_keep_all_available_tokens():
    lm = NGramLM(4, 4).fit([[0, 1, 2]])
    for k in range(1, 5):
        for history in ([], [0], [0, 1], [0, 1, 2], [BOS, 0, 1, 2]):
            expected = tuple(history[-(k - 1):]) if k > 1 else ()
            assert lm._history(history, k) == expected


def test_neural_shapes_parameter_tying_and_scoring():
    vocab_size = 9
    untied = NeuralNGramLM(vocab_size, context=3, dim=8, hidden=8)
    tied = NeuralNGramLM(vocab_size, context=3, dim=8, hidden=8, tie_output=True)
    x, y = make_examples([[1, 2, 3], [4, 5]], untied)
    assert x.shape == (7, 3) and y.shape == (7,)
    assert untied(x).shape == (7, vocab_size + 2)
    assert parameter_count(untied) - parameter_count(tied) == (vocab_size + 2) * 8
    assert tied.output_layer.weight is tied.embedding.weight
    assert len({id(parameter) for parameter in tied.parameters()}) == len(list(tied.parameters()))
    torch.nn.functional.cross_entropy(tied(x), y).backward()
    assert tied.embedding.weight.grad is not None
    assert torch.count_nonzero(tied.embedding.weight.grad).item() > 0
    total_log2, n = neural_log2_prob(untied, [[1, 2, 3]])
    assert n == 4 and math.isfinite(total_log2)
    assert len(nearest_neighbours(untied, 3, 4)) == 4


def test_neural_training_on_available_cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA-compatible accelerator unavailable")
    model = NeuralNGramLM(8, context=3, dim=8, hidden=8).to("cuda")
    history = train_neural(model, [[1, 2, 3, 4], [2, 3, 1]], [[1, 3, 2]], epochs=1, batch_size=4)
    assert len(history) == 1
    assert math.isfinite(history[0]["train_loss"]) and math.isfinite(history[0]["dev_loss"])
    log2p, n = neural_log2_prob(model, [[1, 2, 3]])
    assert n == 4 and math.isfinite(log2p)


def test_neural_early_stopping_restores_best_dev_checkpoint_and_learns_toy_data():
    torch.manual_seed(31)
    model = NeuralNGramLM(4, context=2, dim=8, hidden=8)
    history = train_neural(
        model, [[0, 1, 2, 3], [0, 1, 2, 3]], [[0, 1, 2, 3]],
        epochs=30, batch_size=4, patience=3, min_delta=100.0, restore_best=True, seed=31,
    )
    assert 1 < len(history) <= 30
    assert all(math.isfinite(row["dev_loss"]) for row in history)
    assert history[-1]["epoch"] == 4
    scores = [row["dev_loss"] for row in history]
    assert min(scores) <= scores[0]
    log2p, count = neural_log2_prob(model, [[0, 1, 2, 3]])
    assert count == 5 and math.isfinite(log2p)
    restored_dev_loss = -log2p * math.log(2) / count
    assert math.isclose(restored_dev_loss, min(scores), abs_tol=1e-6)


def test_neural_cpu_tiny_batch_training_reduces_training_loss():
    torch.manual_seed(17)
    model = NeuralNGramLM(2, context=1, dim=8, hidden=8).to("cpu")
    history = train_neural(
        model, [[0, 1, 0, 1]] * 4, [[0, 1, 0, 1]], epochs=12, batch_size=8, lr=0.02, seed=17,
    )
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert math.isfinite(neural_log2_prob(model, [[0, 1, 0, 1]])[0])


def test_score_converts_total_log_probability_to_perplexity_and_bits_per_byte():
    lm = NGramLM(1, 3).fit([[0, 1]])
    actual = score(lm, [[0, 1]], test_bytes=6, kind="add", delta=0.5)
    log2p, n = lm.log2_prob([0, 1], kind="add", delta=0.5)
    assert actual == {
        "perplexity": round(2 ** (-log2p / n), 2),
        "bits_per_byte": round(-log2p / 6, 4),
    }
