"""A1 Part 2: n-gram language models over token ids with MLE, add-delta, and interpolation.

BOS = -1 and EOS = -2 are reserved. Every sequence is padded with order-1 BOS
tokens and one EOS. Standard library only.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

BOS = -1
EOS = -2


def pad(ids: list[int], order: int) -> list[int]:
    return [BOS] * (order - 1) + list(ids) + [EOS]


class NGramLM:
    def __init__(self, order: int, vocab_size: int):
        self.order = order
        self.vocab_size = vocab_size  # ids 0..vocab_size-1 plus EOS are the possible next tokens
        self.counts: list[dict] = [defaultdict(Counter) for _ in range(order + 1)]  # counts[k][history] -> Counter
        self.totals: list[dict] = [defaultdict(int) for _ in range(order + 1)]  # totals[k][history] -> int
        self.weights: list[float] = [1.0 / (order + 1)] * (order + 1)  # weights[0] = uniform floor

    # ------------------------------------------------------------------ counts
    def fit(self, sequences: list[list[int]]) -> "NGramLM":
        """Count n-grams of every order 1..self.order over padded sequences."""
        if self.order < 1:
            raise ValueError("order must be at least 1")
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be positive")
        self.counts = [defaultdict(Counter) for _ in range(self.order + 1)]
        self.totals = [defaultdict(int) for _ in range(self.order + 1)]
        self.weights = [1.0 / (self.order + 1)] * (self.order + 1)

        for ids in sequences:
            padded = pad(ids, self.order)
            for position in range(self.order - 1, len(padded)):
                token = padded[position]
                prefix = padded[:position]
                for k in range(1, self.order + 1):
                    history = tuple(prefix[-(k - 1) :]) if k > 1 else ()
                    self.counts[k][history][token] += 1
                    self.totals[k][history] += 1
        return self

    def _history(self, history: list[int], k: int) -> tuple:
        h = tuple(history[-(k - 1) :]) if k > 1 else ()
        return h

    # ------------------------------------------------------------ estimators
    def prob_mle(self, history: list[int], token: int) -> float:
        """C(history, token) / C(history) at the model's full order; 0.0 if unseen."""
        h = self._history(history, self.order)
        total = self.totals[self.order].get(h, 0)
        return self.counts[self.order].get(h, {}).get(token, 0) / total if total else 0.0

    def prob_add(self, history: list[int], token: int, delta: float) -> float:
        """(C(history, token) + delta) / (C(history) + delta * (vocab_size + 1)); the +1 is EOS."""
        if delta <= 0:
            raise ValueError("delta must be positive")
        h = self._history(history, self.order)
        count = self.counts[self.order].get(h, {}).get(token, 0)
        total = self.totals[self.order].get(h, 0)
        return (count + delta) / (total + delta * (self.vocab_size + 1))

    def _order_probs(self, history: list[int], token: int) -> list[float]:
        """Probability of ``token`` under each order 0..N; every entry is a proper distribution over
        the vocab_size + 1 outcomes (ids plus EOS).

        Order 0 is uniform. If the history was never seen at order k, that order's
        estimate is the order k-1 estimate (back-off inside the mixture); otherwise
        the mixture would lose the weight of that order and stop summing to one.
        """
        probs = [1.0 / (self.vocab_size + 1)]
        for k in range(1, self.order + 1):
            h = self._history(history, k)
            total = self.totals[k].get(h, 0)
            count = self.counts[k].get(h, {}).get(token, 0)
            probs.append(count / total if total else probs[-1])
        return probs

    def prob_interp(self, history: list[int], token: int) -> float:
        """Sum_k weights[k] * P_k(token | history), with the uniform floor at k = 0."""
        if len(self.weights) != self.order + 1:
            raise ValueError("interpolation weights have the wrong length")
        return math.fsum(weight * probability for weight, probability in zip(
            self.weights, self._order_probs(history, token)
        ))

    def tune(self, dev_sequences: list[list[int]], iterations: int = 20,
             trace: list[dict] | None = None) -> list[float]:
        """EM for the interpolation weights on held-out data; returns the weights."""
        if iterations < 0:
            raise ValueError("iterations must be nonnegative")
        if not self.weights or len(self.weights) != self.order + 1:
            self.weights = [1.0 / (self.order + 1)] * (self.order + 1)
        weight_sum = math.fsum(self.weights)
        if weight_sum <= 0:
            self.weights = [1.0 / (self.order + 1)] * (self.order + 1)
        else:
            self.weights = [weight / weight_sum for weight in self.weights]

        events: list[list[float]] = []
        for ids in dev_sequences:
            padded = pad(ids, self.order)
            for position in range(self.order - 1, len(padded)):
                events.append(self._order_probs(padded[:position], padded[position]))

        if not events:
            if trace is not None:
                trace.append({"iteration": 0, "weights": list(self.weights), "log2_likelihood": 0.0})
            return self.weights
        if trace is not None:
            trace.append({
                "iteration": 0,
                "weights": list(self.weights),
                "log2_likelihood": self._mixture_log2_likelihood(events, self.weights),
            })
        for iteration in range(1, iterations + 1):
            responsibilities = [0.0] * (self.order + 1)
            for probabilities in events:
                denominator = math.fsum(
                    weight * probability for weight, probability in zip(self.weights, probabilities)
                )
                if denominator <= 0:
                    continue
                for k, (weight, probability) in enumerate(zip(self.weights, probabilities)):
                    responsibilities[k] += weight * probability / denominator
            self.weights = [value / len(events) for value in responsibilities]
            total = math.fsum(self.weights)
            if total:
                self.weights = [weight / total for weight in self.weights]
            if trace is not None:
                trace.append({
                    "iteration": iteration,
                    "weights": list(self.weights),
                    "log2_likelihood": self._mixture_log2_likelihood(events, self.weights),
                })
        return self.weights

    @staticmethod
    def _mixture_log2_likelihood(events: list[list[float]], weights: list[float]) -> float:
        return math.fsum(math.log2(math.fsum(w * p for w, p in zip(weights, probabilities)))
                         for probabilities in events)

    # ------------------------------------------------------------- scoring
    def log2_prob(self, ids: list[int], kind: str = "interp", delta: float = 1.0) -> tuple[float, int]:
        """Total log2 probability of a padded sequence and the number of predicted tokens.

        kind: "mle" (with a 1e-6 uniform floor so nothing is -inf), "add", or "interp".
        An entirely unseen MLE history uses the uniform distribution: normalizing
        the floor-only row cancels its 1e-6 factor. Raw ``prob_mle`` still returns 0.
        """
        if kind not in {"mle", "add", "interp"}:
            raise ValueError("kind must be 'mle', 'add', or 'interp'")
        padded = pad(ids, self.order)
        total_log2 = 0.0
        n_tokens = 0
        uniform_floor = 1e-6 / (self.vocab_size + 1)
        for position in range(self.order - 1, len(padded)):
            history = padded[:position]
            token = padded[position]
            if kind == "mle":
                h = self._history(history, self.order)
                if self.totals[self.order].get(h, 0):
                    probability = (1.0 - 1e-6) * self.prob_mle(history, token) + uniform_floor
                else:
                    probability = 1.0 / (self.vocab_size + 1)
            elif kind == "add":
                probability = self.prob_add(history, token, delta)
            else:
                probability = self.prob_interp(history, token)
            if probability <= 0:
                return -math.inf, n_tokens + 1
            total_log2 += math.log2(probability)
            n_tokens += 1
        return total_log2, n_tokens

    # ------------------------------------------------------------- sampling
    def sample(self, rng: random.Random, max_tokens: int = 60) -> list[int]:
        """Draw one sequence from the interpolated model, BOS to EOS (EOS not included in the output).

        Sample the mixture exactly as ``prob_interp`` defines it: pick an order k
        with probability weights[k], then draw from that order's conditional
        counts; if the history was never seen at that order, fall back to the
        next lower order (the same rule ``_order_probs`` uses); order 0 draws
        uniformly from the vocab_size ids plus EOS.
        """
        history = [BOS] * (self.order - 1)
        out: list[int] = []
        if max_tokens <= 0:
            return out
        weights = list(self.weights)
        weight_sum = math.fsum(weights)
        if weight_sum <= 0:
            raise ValueError("at least one interpolation weight must be positive")
        weights = [weight / weight_sum for weight in weights]

        for _ in range(max_tokens):
            threshold = rng.random()
            cumulative = 0.0
            chosen_order = self.order
            for k, weight in enumerate(weights):
                cumulative += weight
                if threshold < cumulative:
                    chosen_order = k
                    break

            distribution: Counter | None = None
            total = 0
            for k in range(chosen_order, 0, -1):
                h = self._history(history, k)
                candidate_total = self.totals[k].get(h, 0)
                if candidate_total:
                    distribution = self.counts[k].get(h, Counter())
                    total = candidate_total
                    break

            if distribution is None:
                draw = rng.randrange(self.vocab_size + 1)
                token = EOS if draw == self.vocab_size else draw
            else:
                draw = rng.random() * total
                cumulative_count = 0
                token = EOS
                for candidate in range(self.vocab_size):
                    cumulative_count += distribution.get(candidate, 0)
                    if draw < cumulative_count:
                        token = candidate
                        break
                else:
                    token = EOS

            if token == EOS:
                break
            out.append(token)
            history.append(token)
        return out
