"""A1 Part 4: perplexity and bits per byte of every model on the held-out files.

    python a1/evaluate.py data/          # writes results.json next to the a1/ package

This file is mostly scaffolding that calls your Parts 1–3; the only piece you
write is ``score``. The layout of ``results.json`` is fixed by ``SCHEMA`` below
and by the code in ``evaluate_source``; the graders read exactly these keys.

Byte counts: ``bits_per_byte`` divides by the UTF-8 length of the documents
that are actually modelled, i.e. each document stripped of surrounding
whitespace, summed over documents; the blank-line separators are not counted.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a1.bpe import decode, encode, train_bpe  # noqa: E402
from a1.ngram import NGramLM, pad  # noqa: E402
from a1.nplm import NeuralNGramLM, log2_prob as nplm_log2_prob, nearest_neighbours, parameter_count  # noqa: E402
from a1.nplm import train as train_nplm  # noqa: E402

VOCAB_SIZE = 1000
ORDERS = (1, 2, 3)
DELTAS = (0.01, 0.1, 0.5, 1.0)
NPLM = dict(context=3, dim=64, hidden=64, epochs=30, patience=5, min_delta=0.001)
SOURCES = {
    "tinystories": ("tinystories-train.txt", "tinystories-dev.txt", "tinystories-test.txt"),
    "chinese": ("chinese-web-train.txt", "chinese-web-dev.txt", "chinese-web-test.txt"),
}

SCHEMA = {  # the exact shape of results.json (values are examples)
    "tinystories": {
        "vocab_size": 1000,
        "bytes_per_token": 3.14,  # test bytes / test tokens under your tokenizer
        "orders": {
            "1": {  # one entry per order in ORDERS, keyed by the order as a string
                "mle": {"perplexity": 304.3, "bits_per_byte": 2.636},
                "add": {"delta": 0.5, "perplexity": 304.2, "bits_per_byte": 2.636},
                "interp": {"weights": [0.001, 0.999], "perplexity": 304.3, "bits_per_byte": 2.636},
            },
        },
        "nplm": {  # TinyStories only
            "context": 3, "dim": 64, "hidden": 64,
            "epochs": [{"epoch": 1, "train_loss": 3.83, "dev_loss": 3.38}],
            "parameters": 0, "parameters_tied": 0,
            "perplexity": 24.2, "bits_per_byte": 1.469,
            "neighbours": {" happy": [[" angry", 0.45], [" sad", 0.39]]},
        },
    },
    "chinese": {"vocab_size": 1000, "bytes_per_token": 2.48, "orders": {"...": "as above"}},
}


def read_docs(path: Path) -> list[str]:
    return [d.strip() for d in path.read_text(encoding="utf-8").split("\n\n") if d.strip()]


def byte_length(docs: list[str]) -> int:
    return sum(len(d.encode("utf-8")) for d in docs)


def score(lm: NGramLM, sequences: list[list[int]], test_bytes: int, kind: str, delta: float = 1.0) -> dict:
    """Token perplexity and bits per byte of ``sequences`` under ``lm.log2_prob(..., kind, delta)``.

    perplexity = 2 ** (-(total log2 probability) / (number of predicted tokens, EOS included))
    bits_per_byte = -(total log2 probability) / test_bytes
    Round to 2 and 4 decimals respectively.
    """
    if test_bytes <= 0:
        raise ValueError("test_bytes must be positive")
    log2p = 0.0
    n_tokens = 0
    for ids in sequences:
        sequence_log2, sequence_tokens = lm.log2_prob(ids, kind=kind, delta=delta)
        log2p += sequence_log2
        n_tokens += sequence_tokens
    if n_tokens <= 0:
        raise ValueError("sequences must contain at least one predicted token")
    return {
        "perplexity": round(2 ** (-log2p / n_tokens), 2),
        "bits_per_byte": round(-log2p / test_bytes, 4),
    }


def _history_coverage(lm: NGramLM, sequences: list[list[int]], order: int) -> dict:
    events = seen_histories = seen_continuations = 0
    for ids in sequences:
        padded = pad(ids, lm.order)
        for position in range(lm.order - 1, len(padded)):
            history = lm._history(padded[:position], order)
            token = padded[position]
            events += 1
            if lm.totals[order].get(history, 0):
                seen_histories += 1
                if lm.counts[order].get(history, {}).get(token, 0):
                    seen_continuations += 1
    return {
        "events": events,
        "unseen_history_fraction": 1.0 - seen_histories / events if events else 0.0,
        "unseen_continuation_fraction": 1.0 - seen_continuations / events if events else 0.0,
    }


def evaluate_source(data: Path, train_file: str, dev_file: str | None, test_file: str,
                    supplemental: dict | None = None, checkpoint_path: Path | None = None) -> dict:
    """Train the tokenizer and every model on train, tune on dev, report on test."""
    train_docs = read_docs(data / train_file)
    test_docs = read_docs(data / test_file)
    if dev_file is None:  # carve a dev split off the end of train
        cut = int(len(train_docs) * 0.8)
        train_docs, dev_docs = train_docs[:cut], train_docs[cut:]
    else:
        dev_docs = read_docs(data / dev_file)

    print(f"{train_file}: training {VOCAB_SIZE}-token BPE...", flush=True)
    vocab, merges = train_bpe("\n\n".join(train_docs), VOCAB_SIZE)
    print(f"{train_file}: encoding train/dev/test...", flush=True)
    enc = lambda d: encode(d, vocab, merges)  # noqa: E731
    train_ids = [enc(d) for d in train_docs]
    dev_ids = [enc(d) for d in dev_docs]
    test_ids = [enc(d) for d in test_docs]
    assert all(decode(enc(d), vocab) == d for d in test_docs[:5]), "decode(encode(x)) must equal x"
    test_bytes, dev_bytes = byte_length(test_docs), byte_length(dev_docs)
    result: dict = {
        "vocab_size": VOCAB_SIZE,
        "bytes_per_token": round(test_bytes / sum(len(x) for x in test_ids), 3),
        "orders": {},
    }
    details: dict = {"interpolation_ablation": {}, "dev_em_trace": {}, "history_coverage": {}}
    trigram_for_sampling = None
    for order in ORDERS:
        print(f"{train_file}: fitting and evaluating order {order}...", flush=True)
        lm = NGramLM(order, VOCAB_SIZE).fit(train_ids)
        best_delta = min(DELTAS, key=lambda d: score(lm, dev_ids, dev_bytes, "add", d)["bits_per_byte"])
        uniform_weights = [1.0 / (order + 1)] * (order + 1)
        lm.weights = list(uniform_weights)
        uniform_dev = score(lm, dev_ids, dev_bytes, "interp")
        uniform_test = score(lm, test_ids, test_bytes, "interp")
        raw_trace: list[dict] = []
        weights = lm.tune(dev_ids, iterations=20, trace=raw_trace)  # tuned only on dev
        dev_trace = [
            {"iteration": row["iteration"], "weights": row["weights"],
             "dev_bits_per_byte": -row["log2_likelihood"] / dev_bytes}
            for row in raw_trace
        ]
        em_dev = score(lm, dev_ids, dev_bytes, "interp")
        em_test = score(lm, test_ids, test_bytes, "interp")
        details["interpolation_ablation"][str(order)] = {
            "uniform": {"weights": uniform_weights, "dev": uniform_dev, "test": uniform_test},
            "em": {"weights": weights, "dev": em_dev, "test": em_test},
        }
        details["dev_em_trace"][str(order)] = dev_trace
        result["orders"][str(order)] = {
            "mle": score(lm, test_ids, test_bytes, "mle"),
            "add": {"delta": best_delta, **score(lm, test_ids, test_bytes, "add", best_delta)},
            "interp": {"weights": [round(w, 4) for w in weights], **score(lm, test_ids, test_bytes, "interp")},
        }
        if order == 3:
            trigram_for_sampling = lm

    # Order 4 gives a statistical model the same three preceding tokens as the neural model.
    print(f"{train_file}: fitting context-matched statistical order 4...", flush=True)
    fourgram = NGramLM(4, VOCAB_SIZE).fit(train_ids)
    raw_fourgram_trace: list[dict] = []
    fourgram.tune(dev_ids, iterations=20, trace=raw_fourgram_trace)
    fourgram_trace = [
        {"iteration": row["iteration"], "weights": row["weights"],
         "dev_bits_per_byte": -row["log2_likelihood"] / dev_bytes}
        for row in raw_fourgram_trace
    ]
    details["order4_context3"] = {
        "weights": list(fourgram.weights),
        "dev": score(fourgram, dev_ids, dev_bytes, "interp"),
        "test": score(fourgram, test_ids, test_bytes, "interp"),
        "dev_em_trace": fourgram_trace,
    }
    details["history_coverage"] = {
        str(order): _history_coverage(fourgram, dev_ids, order) for order in (3, 4)
    }
    if trigram_for_sampling is not None:
        details["interpolated_trigram_samples"] = [
            {
                "seed": seed,
                "token_ids": sample,
                "text": decode(sample, vocab),
            }
            for seed in (11, 23, 37)
            for sample in [trigram_for_sampling.sample(random.Random(seed), max_tokens=120)]
        ]

    if train_file.startswith("tinystories"):
        print(f"{train_file}: training and evaluating the neural model...", flush=True)
        torch.manual_seed(0)  # seed before construction so the initial weights are reproducible
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"{train_file}: neural device {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
        baseline = NeuralNGramLM(VOCAB_SIZE, NPLM["context"], NPLM["dim"], NPLM["hidden"]).to(device)
        baseline_history = train_nplm(
            baseline, train_ids, dev_ids, epochs=3, seed=0, evaluate_train=True,
        )
        baseline_log2p, baseline_tokens = nplm_log2_prob(baseline, test_ids)
        baseline_test = {
            "perplexity": round(2 ** (-baseline_log2p / baseline_tokens), 2),
            "bits_per_byte": round(-baseline_log2p / test_bytes, 4),
        }
        del baseline
        if device.type == "cuda":
            torch.cuda.empty_cache()
        torch.manual_seed(0)
        model = NeuralNGramLM(VOCAB_SIZE, NPLM["context"], NPLM["dim"], NPLM["hidden"]).to(device)
        # Evaluate train and dev loss on the same end-of-epoch checkpoint. Early stopping
        # selects the checkpoint using dev loss only; the test split is scored afterward.
        history = train_nplm(
            model, train_ids, dev_ids, epochs=NPLM["epochs"], seed=0,
            patience=NPLM["patience"], min_delta=NPLM["min_delta"],
            restore_best=True, evaluate_train=True,
        )
        log2p, n = nplm_log2_prob(model, test_ids)
        tied = NeuralNGramLM(VOCAB_SIZE, NPLM["context"], NPLM["dim"], NPLM["hidden"], tie_output=True)
        train_frequencies = Counter(t for ids in train_ids for t in ids)
        frequent = [t for t, _ in train_frequencies.most_common(40)][-5:]
        result["nplm"] = {
            "context": NPLM["context"], "dim": NPLM["dim"], "hidden": NPLM["hidden"],
            "epochs": [
                {key: row[key] for key in ("epoch", "train_loss", "dev_loss")}
                for row in history
            ],
            "parameters": parameter_count(model), "parameters_tied": parameter_count(tied),
            "perplexity": round(2 ** (-log2p / n), 2), "bits_per_byte": round(-log2p / test_bytes, 4),
            "neighbours": {decode([t], vocab): [(decode([i], vocab), sim) for i, sim in nearest_neighbours(model, t)]
                           for t in frequent},
        }
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "state_dict": model.state_dict(),
                "config": {"vocab_size": VOCAB_SIZE, **NPLM},
                "best_epoch": min(history, key=lambda row: row["dev_loss"])["epoch"],
            }, checkpoint_path)
        details["neural_experiment"] = {
            "baseline_three_epoch": {"history": baseline_history, "test": baseline_test},
            "early_stopping": {
                "max_epochs": NPLM["epochs"],
                "patience": NPLM["patience"],
                "min_delta_nats_per_token": NPLM["min_delta"],
                "selected_epoch": min(history, key=lambda row: row["dev_loss"])["epoch"],
                "history": history,
                "test": {"perplexity": result["nplm"]["perplexity"],
                         "bits_per_byte": result["nplm"]["bits_per_byte"]},
            },
            "parameter_counts": {
                "untied": parameter_count(model),
                "tied": parameter_count(tied),
                "shared_weight_is_same_parameter": tied.output_layer.weight is tied.embedding.weight,
            },
            "embedding_tokens": {
                str(token): {
                    "text": decode([token], vocab),
                    "utf8_bytes_hex": vocab[token].hex(),
                    "train_frequency": train_frequencies[token],
                    "nearest": [
                        {"id": neighbour, "text": decode([neighbour], vocab),
                         "utf8_bytes_hex": vocab[neighbour].hex(),
                         "train_frequency": train_frequencies[neighbour], "cosine": cosine}
                        for neighbour, cosine in nearest_neighbours(model, token)
                    ],
                }
                for token in frequent
            },
        }
    if supplemental is not None:
        supplemental["tinystories" if train_file.startswith("tinystories") else "chinese"] = details
    return result


def main(argv: list[str] | None = None) -> int:
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch permits this setting only before its inter-op pool is initialized.
        pass
    args = argv if argv is not None else sys.argv[1:]
    data = Path(args[0]) if args else Path(__file__).resolve().parents[1] / "data"
    run_dir = Path(__file__).resolve().parents[1] / "runs" / "2026-09-30"
    supplemental: dict = {}
    results = {
        name: evaluate_source(
            data, *files, supplemental=supplemental,
            checkpoint_path=run_dir / "nplm-best.pt" if name == "tinystories" else None,
        )
        for name, files in SOURCES.items()
    }
    out = Path(__file__).resolve().parents[1] / "results.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "supplemental.json").write_text(
        json.dumps(supplemental, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name, r in results.items():
        for order, row in r["orders"].items():
            print(f"{name:12s} order {order}: mle {row['mle']['bits_per_byte']:.3f}  add {row['add']['bits_per_byte']:.3f}  "
                  f"interp {row['interp']['bits_per_byte']:.3f} bits/byte")
        if "nplm" in r:
            print(f"{name:12s} nplm   : {r['nplm']['bits_per_byte']:.3f} bits/byte, {r['nplm']['parameters']:,} parameters "
                  f"({r['nplm']['parameters_tied']:,} tied), dev loss {[e['dev_loss'] for e in r['nplm']['epochs']]}")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
