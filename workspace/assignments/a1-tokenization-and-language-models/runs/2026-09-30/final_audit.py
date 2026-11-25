"""Recompute statistical metrics and verify the saved neural checkpoint.

This private run script is excluded from the submission allowlist.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from a1.bpe import decode, encode, train_bpe
from a1.evaluate import DELTAS, SOURCES, byte_length, read_docs, score
from a1.ngram import NGramLM
from a1.nplm import NeuralNGramLM, log2_prob, nearest_neighbours, parameter_count


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def close_scores(actual: dict, expected: dict, label: str) -> None:
    for metric in ("perplexity", "bits_per_byte"):
        require(actual[metric] == expected[metric], f"{label}: {metric}: {actual} != {expected}")


def main() -> None:
    start = time.perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    original = json.loads((ROOT / "results.json").read_text())
    supplement = json.loads((ROOT / "runs/2026-09-30/supplemental.json").read_text())
    updated = json.loads(json.dumps(original))
    audit = {"corpora": {}, "mle_changes": [], "data_checksums_verified": 0}
    for line in (ROOT / "data/SHA256SUMS").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        actual = hashlib.sha256((ROOT / "data" / filename.lstrip("* ")).read_bytes()).hexdigest()
        require(actual == digest, f"Data checksum mismatch: {filename}")
        audit["data_checksums_verified"] += 1

    for corpus, files in SOURCES.items():
        print(f"{corpus}: retraining BPE and checking every train/dev/test document", flush=True)
        train_docs, dev_docs, test_docs = [read_docs(ROOT / "data" / filename) for filename in files]
        vocab, merges = train_bpe("\n\n".join(train_docs), 1000)
        require(len(vocab) == 1000 and len(merges) == 744, f"{corpus}: BPE size")
        encoded_splits = []
        for docs in (train_docs, dev_docs, test_docs):
            ids = [encode(doc, vocab, merges) for doc in docs]
            require(all(decode(tokens, vocab) == doc for doc, tokens in zip(docs, ids)),
                    f"{corpus}: round trip")
            encoded_splits.append(ids)
        train_ids, dev_ids, test_ids = encoded_splits
        test_bytes, dev_bytes = byte_length(test_docs), byte_length(dev_docs)
        bytes_per_token = round(test_bytes / sum(map(len, test_ids)), 3)
        require(bytes_per_token == original[corpus]["bytes_per_token"], f"{corpus}: bytes/token")
        audit["corpora"][corpus] = {
            "round_trip_documents": sum(map(len, (train_docs, dev_docs, test_docs))),
            "test_bytes": test_bytes,
            "test_tokens_excluding_eos": sum(map(len, test_ids)),
            "test_documents": len(test_docs),
            "vocab_size": len(vocab),
            "merges": len(merges),
            "bytes_per_token": bytes_per_token,
        }

        for order in (1, 2, 3):
            print(f"{corpus}: independently rerunning order {order} scoring and dev tuning", flush=True)
            lm = NGramLM(order, 1000).fit(train_ids)
            old = original[corpus]["orders"][str(order)]
            new_mle = score(lm, test_ids, test_bytes, "mle")
            updated[corpus]["orders"][str(order)]["mle"] = new_mle
            if new_mle != old["mle"]:
                audit["mle_changes"].append({"corpus": corpus, "order": order,
                                             "before": old["mle"], "after": new_mle})
            # This scorer uses direct dictionary counts, not prob_mle/log2_prob.
            reference_log2 = 0.0
            unseen_events = 0
            n_events = 0
            for ids in test_ids:
                padded = [-1] * (order - 1) + ids + [-2]
                for position in range(order - 1, len(padded)):
                    h = tuple(padded[position - order + 1:position]) if order > 1 else ()
                    total = lm.totals[order].get(h, 0)
                    if total:
                        count = lm.counts[order][h].get(padded[position], 0)
                        probability = (1 - 1e-6) * count / total + 1e-6 / 1001
                    else:
                        probability = 1 / 1001
                        unseen_events += 1
                    reference_log2 += math.log2(probability)
                    n_events += 1
            close_scores(new_mle, {"perplexity": round(2 ** (-reference_log2 / n_events), 2),
                                   "bits_per_byte": round(-reference_log2 / test_bytes, 4)},
                         f"{corpus} order {order} independent MLE")
            audit["corpora"][corpus][f"mle_order{order}_unseen_history_events"] = unseen_events
            delta = min(DELTAS, key=lambda d: score(lm, dev_ids, dev_bytes, "add", d)["bits_per_byte"])
            require(delta == old["add"]["delta"], f"{corpus} order {order}: dev delta")
            close_scores(score(lm, test_ids, test_bytes, "add", delta), old["add"], "add-delta")
            expected_ablation = supplement[corpus]["interpolation_ablation"][str(order)]
            close_scores(score(lm, dev_ids, dev_bytes, "interp"), expected_ablation["uniform"]["dev"], "uniform dev")
            close_scores(score(lm, test_ids, test_bytes, "interp"), expected_ablation["uniform"]["test"], "uniform test")
            trace = []
            weights = lm.tune(dev_ids, iterations=20, trace=trace)
            require(all(b["log2_likelihood"] >= a["log2_likelihood"] - 1e-7
                        for a, b in zip(trace, trace[1:])), "EM monotonicity")
            require([round(w, 4) for w in weights] == old["interp"]["weights"], "EM weights")
            close_scores(score(lm, dev_ids, dev_bytes, "interp"), expected_ablation["em"]["dev"], "EM dev")
            close_scores(score(lm, test_ids, test_bytes, "interp"), old["interp"], "EM test")
            if order == 3:
                for sample in supplement[corpus]["interpolated_trigram_samples"]:
                    tokens = lm.sample(random.Random(sample["seed"]), max_tokens=120)
                    require(tokens == sample["token_ids"] and decode(tokens, vocab) == sample["text"], "sample reproduction")

        print(f"{corpus}: verifying context-matched four-gram", flush=True)
        lm = NGramLM(4, 1000).fit(train_ids)
        lm.tune(dev_ids, iterations=20)
        for ids, count_bytes, split in ((dev_ids, dev_bytes, "dev"), (test_ids, test_bytes, "test")):
            close_scores(score(lm, ids, count_bytes, "interp"),
                         supplement[corpus]["order4_context3"][split], "four-gram")
        del lm

        if corpus == "tinystories":
            print("tinystories: re-evaluating saved best neural checkpoint without training", flush=True)
            checkpoint = torch.load(ROOT / "runs/2026-09-30/nplm-best.pt", map_location="cpu", weights_only=True)
            config = checkpoint["config"]
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = NeuralNGramLM(config["vocab_size"], config["context"], config["dim"], config["hidden"]).to(device)
            model.load_state_dict(checkpoint["state_dict"])
            logp, count = log2_prob(model, test_ids)
            nplm = original[corpus]["nplm"]
            close_scores({"perplexity": round(2 ** (-logp / count), 2),
                          "bits_per_byte": round(-logp / test_bytes, 4)}, nplm, "saved neural checkpoint")
            require(checkpoint["best_epoch"] == min(nplm["epochs"], key=lambda row: row["dev_loss"])["epoch"], "best epoch")
            require(parameter_count(model) == nplm["parameters"], "untied count")
            tied = NeuralNGramLM(1000, 3, 64, 64, tie_output=True)
            require(parameter_count(tied) == nplm["parameters_tied"], "tied count")
            require(tied.output_layer.weight is tied.embedding.weight, "shared parameter")
            for token, info in supplement[corpus]["neural_experiment"]["embedding_tokens"].items():
                actual = nearest_neighbours(model, int(token))
                expected = info["nearest"]
                require([i for i, _ in actual] == [x["id"] for x in expected], "neighbour IDs")
                require(all(math.isclose(sim, x["cosine"], abs_tol=2e-5)
                            for (_, sim), x in zip(actual, expected)), "neighbour cosine")
            audit["neural"] = {"checkpoint_epoch": checkpoint["best_epoch"], "test_predictions": count,
                               "device": str(device), "test_metrics": {k: nplm[k] for k in ("perplexity", "bits_per_byte")},
                               "parameter_counts_and_neighbours": "verified"}
            del model, tied
        print(f"{corpus}: all checks passed", flush=True)

    (ROOT / "results.json").write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    audit["elapsed_seconds"] = round(time.perf_counter() - start, 2)
    audit["status"] = "passed"
    audit["code_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (ROOT / "a1").glob("*.py")}
    (ROOT / "runs/2026-09-30/final-audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
