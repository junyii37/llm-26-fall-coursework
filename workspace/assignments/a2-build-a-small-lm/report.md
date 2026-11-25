# A2 report

Student ID: 26210980043

All numbers are my own measurements stored in `results.json`; extra checks and
exploratory development-only probes are in its labelled `supplementary`
section. Instructor traces were not used. Training ran on a Linux x86_64 server
CPU (float32, 2 threads, Python 3.11.17, PyTorch 2.14.0), final evaluation on a
macOS arm64 CPU. Each required condition took about 50 s; sampled peak process
RSS (psutil, between updates, so peaks may be missed) was 0.79–0.80 GiB.

## 1. Architecture and causal checks

With Q = K = 0 (D = 3), V = [[2], [8]] and a causal mask, all scores are 0, so
row 0 returns 2 and row 1 averages both keys to 5. My function returns
[[2], [5]]. On batched multi-head inputs with a broadcast mask it matched
`F.scaled_dot_product_attention` (error 1.2e-7), and my self-attention matched
`nn.MultiheadAttention` with copied weights (8.9e-8).

The supplied diagnostics give a prefix error of 0.0 (changing tokens at
positions ≥ 2 leaves logits 0–1 unchanged) and a future gradient of 0.0.
Masked scores become −∞ before the softmax, so weights on keys j > t are
exactly 0; FFN and LayerNorm act per position, so nothing carries later
positions into position t, and the derivative through a zero weight vanishes.
The unmasked control leaks (prefix error 0.0088), so the test can fail.
Position t may see input t because its target is token t+1.

## 2. Training and normalization

On the tiny fixture, loss fell from 1.954 to 0.1744 in 200 updates, just above
the floor ln(2)/4 = 0.1733: the first target after BOS is a coin flip, so zero
is unattainable, while the other three targets are nearly learned.

The baseline's first loss was 8.337 ≈ ln 4096 (uniform). Dev loss reached
5.275, 4.336, 3.967 and 3.703 at updates 64, 128, 256 and 512, below a smoothed
training-bigram model's 3.915, so the model uses more than the previous token.
The learning rate peaked at 1e-3 on update index 31 and ended at 1e-4;
unclipped gradient norms ranged 0.64–1.60, with 99 of 512 updates clipped.
Each run processed 1,048,576 tokens.
[Figure](evidence/comparison.png): development loss, unclipped gradient
norm and learning rate of all three runs, plotted from `runs.<condition>.dev`
and `runs.<condition>.history`.

Restarting (50 updates, checkpoint, fresh process, 50 more) matched 100
continuous updates exactly (loss and parameter error 0.0; tolerance 1e-7). The
weights-only control, with the same batches but no AdamW state, differed by
0.086, so the check detects missing optimizer state.

Post-norm used the same initial weights, batches and budget, yet reached 4.707
versus 3.703. Its dev loss sat at 5.92–5.95 from update 64 to 256, matching a
training-unigram model (5.907): it predicted word frequencies only.
Exploratory probes show why: during the plateau, last-block outputs had mean
pairwise cosine 1.000 across positions, and the current token alone gave the
same loss (5.94), so token identity was erased. Post-norm normalizes after each
residual addition, so once a component shared by all positions dominates, no
token signal survives; pre-norm keeps an unnormalized residual path carrying
the embeddings. A 128-update warmup ended the plateau by about update 144.
These probes explain, but do not replace, the required comparison. With one
required seed the gap size is uncertain: two extra development seeds gave
post-norm 5.380 and 5.136 versus baseline 3.704 and 3.708.

## 3. Decoding

Greedy decoding loops ("The bird was very happy." repeats four times), with
repeated-bigram fractions 0.46, 0.62 and 0.52. Temperature 0.7 with p = 0.9
sharpens the distribution and drops the tail: text is locally fluent but
switches characters ("a little girl named Max. Tim was very happy.") and loses
the plot (0.10–0.22). Temperature 1.0 with p = 1.0 samples the full
distribution, giving the least repetition (0.03–0.08) but broken phrases such
as "there got a littleThe dirt". All nine stopped at the length limit. This is
truncation: training stories average 205 tokens, the model gives EOS mean
probability 0.33 at true dev story ends versus 0.004 elsewhere, and an
exploratory 400-token rerun ended all nine with EOS after 75–260 tokens. Weak
plot coherence reflects a 0.9M-parameter model trained on 1M tokens; the
repetition–incoherence trade-off reflects the sampling settings.

## 4. Data policy

| Example ID | Status | Note |
| --- | --- | --- |
| `ts-train-0000562-repeat-1` | removed → `ts-train-0000562` | byte-identical copy |
| `ts-train-0001477-repeat-2` | removed → `ts-train-0001477` | byte-identical copy |
| `ts-train-0001488-repeat-3` | removed → `ts-train-0001488` | byte-identical copy |
| `ts-train-0000562` | retained | smallest ID in its group |
| `ts-train-1301512` | retained | same first 8 words as 0001477, different story |
| `ts-train-1787220` | retained | same opening again, different story |

All 768 removed records were byte-identical copies (256 stories × 3);
formulaic openings such as "Lily and Tom are friends. They like to play..."
stay distinct. Deduplication kept 2,048 of 2,816 records; corpus tokens fell
from 577,449 to 419,874 (27.3% were duplicates). At 1,048,576 processed tokens,
passes over the corpus rose from 1.82 to 2.50. Both conditions shared the
tokenizer, initial weights and evaluation text.

On development data deduplication was slightly better (3.695 vs 3.703), and two
extra seeds agreed (3.688 vs 3.704; 3.695 vs 3.708). On the final split,
evaluated once after the comparison was fixed, they were indistinguishable:
baseline 3.7090, deduplicated 3.7103. The development advantage did not
transfer, and the final difference (0.001) is below the baseline's development
seed spread (about 0.005), so the result is inconclusive: removing these copies
neither clearly helps nor hurts held-out loss at this budget. The baseline's
loss on the 256 repeated stories was 0.23–0.24 lower than on unique training
stories (deduplicated: 0.03–0.04), so it spent budget memorizing copies,
without measurable cost to generalization. Repetition could help for important
or rare documents, or when evaluation text overlaps repeated material. This
duplication is a teaching construction and may not transfer to natural data.

## AI-use disclosure

- Tools used: OpenAI Codex with GPT-6.1 Sol; Claude Code (Anthropic).
- How they helped: GPT-6.1 Sol implemented the four modules and wrote private
  local contract tests on October 12. Claude reviewed the modules against the
  handout, added reference checks, ran the experiments, probes and final
  evaluation, and drafted this report. Code and report prose were
  substantially AI-assisted.
- What I checked myself: I read the handout requirements, inspected the data
  examples, generations and saved run records, and reviewed test and
  validation results with AI assistance; the AI tools executed the tests and
  numerical checks. I take responsibility for the submitted conclusions.
- Adopted, changed, or rejected: exploratory probes are labelled as such; they
  did not change the required configuration, and final scores guided no
  decision.
- Every number in this report was measured by this submission's code: Yes.
  Samples are actual model outputs, not invented examples.
