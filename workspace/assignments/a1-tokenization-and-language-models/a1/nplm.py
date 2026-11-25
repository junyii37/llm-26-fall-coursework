"""A1 Part 3: a neural n-gram language model with embeddings (Bengio et al., 2003) in PyTorch.

The model predicts the next token id from the last ``context`` ids:
    e = concat(E[x_{t-3}], E[x_{t-2}], E[x_{t-1}])     embedding lookup
    h = tanh(W e + b)                                   hidden layer
    logits = U h + c                                    unembedding
    loss = cross-entropy(logits, x_t)

Training on the BPE ids of ``tinystories-train.txt`` takes a few minutes on a
laptop CPU with the default sizes. torch only; no other packages.
"""

from __future__ import annotations

import math
import random
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn

BOS = -1  # mapped to the extra id vocab_size inside the model
EOS = -2  # mapped to vocab_size + 1


class NeuralNGramLM(nn.Module):
    def __init__(self, vocab_size: int, context: int = 3, dim: int = 64, hidden: int = 64,
                 tie_output: bool = False):
        """``tie_output=True`` shares the output projection's weight with the embedding table
        (requires ``hidden == dim``), the weight tying used by many LLMs; it removes
        n_ids * dim parameters. The bias of the output layer stays separate."""
        super().__init__()
        if vocab_size < 1 or context < 1 or dim < 1 or hidden < 1:
            raise ValueError("vocab_size, context, dim, and hidden must be positive")
        self.vocab_size = vocab_size
        self.context = context
        self.n_ids = vocab_size + 2  # ids 0..vocab_size-1, then BOS, then EOS
        self.tie_output = tie_output
        if tie_output and hidden != dim:
            raise ValueError("weight tying needs hidden == dim")
        self.embedding = nn.Embedding(self.n_ids, dim)
        self.hidden_layer = nn.Linear(context * dim, hidden)
        self.output_layer = nn.Linear(hidden, self.n_ids)
        if tie_output:
            self.output_layer.weight = self.embedding.weight

    def map_id(self, token: int) -> int:
        """Map a token id, BOS, or EOS to a row of the embedding table."""
        if token == BOS:
            return self.vocab_size
        if token == EOS:
            return self.vocab_size + 1
        if not 0 <= token < self.vocab_size:
            raise ValueError(f"token id {token} is outside the vocabulary")
        return token

    def forward(self, contexts: torch.Tensor) -> torch.Tensor:
        """contexts: (batch, context) long tensor of mapped ids -> (batch, n_ids) logits."""
        if contexts.ndim != 2 or contexts.shape[1] != self.context:
            raise ValueError(f"contexts must have shape (batch, {self.context})")
        embeddings = self.embedding(contexts).reshape(contexts.shape[0], -1)
        hidden = torch.tanh(self.hidden_layer(embeddings))
        return self.output_layer(hidden)


def make_examples(sequences: list[list[int]], model: NeuralNGramLM) -> tuple[torch.Tensor, torch.Tensor]:
    """Every (context window, next token) pair from padded sequences, as mapped ids."""
    bos_id = model.vocab_size
    eos_id = model.vocab_size + 1
    windows: list[torch.Tensor] = []
    for sequence in sequences:
        mapped = [model.map_id(token) for token in sequence]
        padded = torch.tensor([bos_id] * model.context + mapped + [eos_id], dtype=torch.long)
        windows.append(padded.unfold(0, model.context + 1, 1))
    if not windows:
        return torch.empty((0, model.context), dtype=torch.long), torch.empty((0,), dtype=torch.long)
    examples = torch.cat(windows, dim=0)
    return examples[:, : model.context].contiguous(), examples[:, model.context].contiguous()


def train(model: NeuralNGramLM, sequences: list[list[int]], dev_sequences: list[list[int]],
          epochs: int = 3, batch_size: int = 256, lr: float = 3e-3, seed: int = 0,
          patience: int | None = None, min_delta: float = 0.0,
          restore_best: bool = False, evaluate_train: bool = False) -> list[dict]:
    """Minibatch Adam on cross-entropy; returns one dict per epoch with train and dev loss (nats per token)."""
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    history: list[dict] = []
    if epochs < 0 or batch_size < 1 or lr <= 0 or min_delta < 0:
        raise ValueError("epochs/min_delta must be nonnegative, batch_size/lr must be positive")
    if patience is not None and patience < 1:
        raise ValueError("patience must be positive or None")
    train_x, train_y = make_examples(sequences, model)
    dev_x, dev_y = make_examples(dev_sequences, model)
    if train_y.numel() == 0:
        raise ValueError("training sequences must contain at least one prediction")
    if epochs and dev_y.numel() == 0:
        raise ValueError("development sequences must contain at least one prediction")
    device = next(model.parameters()).device
    train_x, train_y = train_x.to(device), train_y.to(device)
    dev_x, dev_y = dev_x.to(device), dev_y.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_state = None
    best_dev = math.inf
    best_for_patience = math.inf
    epochs_without_improvement = 0

    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(train_y.numel(), device=device)
        train_loss_sum = 0.0
        for start in range(0, train_y.numel(), batch_size):
            indices = permutation[start : start + batch_size]
            logits = model(train_x.index_select(0, indices))
            loss = F.cross_entropy(logits, train_y.index_select(0, indices))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.detach().item() * indices.numel()

        model.eval()
        dev_loss_sum = 0.0
        train_eval_loss_sum = 0.0
        with torch.no_grad():
            if evaluate_train:
                for start in range(0, train_y.numel(), batch_size):
                    x_batch = train_x[start : start + batch_size]
                    y_batch = train_y[start : start + batch_size]
                    loss = F.cross_entropy(model(x_batch), y_batch)
                    train_eval_loss_sum += loss.item() * y_batch.numel()
            for start in range(0, dev_y.numel(), batch_size):
                x_batch = dev_x[start : start + batch_size]
                y_batch = dev_y[start : start + batch_size]
                if y_batch.numel():
                    loss = F.cross_entropy(model(x_batch), y_batch)
                    dev_loss_sum += loss.item() * y_batch.numel()
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss_sum / train_y.numel(),
            "dev_loss": dev_loss_sum / dev_y.numel() if dev_y.numel() else 0.0,
        }
        if evaluate_train:
            row["train_eval_loss"] = train_eval_loss_sum / train_y.numel()
        history.append(row)
        current_dev = history[-1]["dev_loss"]
        if current_dev < best_dev:
            best_dev = current_dev
            best_state = deepcopy(model.state_dict())
        if current_dev < best_for_patience - min_delta:
            best_for_patience = current_dev
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if patience is not None and epochs_without_improvement >= patience:
            break
    if restore_best and best_state is not None:
        model.load_state_dict(best_state)
    return history


def log2_prob(model: NeuralNGramLM, sequences: list[list[int]], batch_size: int = 1024) -> tuple[float, int]:
    """Total log2 probability (with EOS), evaluated in bounded batches to limit memory."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    contexts, targets = make_examples(sequences, model)
    device = next(model.parameters()).device
    contexts, targets = contexts.to(device), targets.to(device)
    was_training = model.training
    model.eval()
    total_log2 = 0.0
    with torch.no_grad():
        for start in range(0, targets.numel(), batch_size):
            x_batch = contexts[start : start + batch_size]
            y_batch = targets[start : start + batch_size]
            log_probs = F.log_softmax(model(x_batch), dim=-1)
            total_log2 += log_probs.gather(1, y_batch[:, None]).sum().item() / math.log(2)
    if was_training:
        model.train()
    return total_log2, targets.numel()


def parameter_count(model: nn.Module) -> int:
    """Number of distinct trainable parameters (shared weights are counted once)."""
    return sum(p.numel() for p in model.parameters())


def nearest_neighbours(model: NeuralNGramLM, token: int, k: int = 5) -> list[tuple[int, float]]:
    """The k token ids whose embeddings have the highest cosine similarity to ``token``'s (excluding itself)."""
    if not 0 <= token < model.vocab_size:
        raise ValueError("token must be a vocabulary id")
    if k <= 0:
        return []
    embeddings = model.embedding.weight[: model.vocab_size].detach()
    normalized = F.normalize(embeddings, p=2, dim=1)
    similarities = (normalized @ normalized[token]).cpu().tolist()
    candidates = [i for i in range(model.vocab_size) if i != token]
    candidates.sort(key=lambda i: (-similarities[i], i))
    return [(i, float(similarities[i])) for i in candidates[: min(k, len(candidates))]]
