# A1 report

Student ID: 26210980043

All reported metrics come from this submission's `results.json` or saved
experiment runs. Sections 2 to 4 summarize the samples, design choice, and
embedding analysis.

## 1. Results table (Part 4)

Orders 1 to 3 with MLE plus floor, add-δ, and interpolation on both test sets,
and the neural model on TinyStories. Perplexity and bits per byte for each.

| Corpus | Vocabulary size | Bytes per token |
| --- | ---: | ---: |
| TinyStories | 1000 | 3.167 |
| Chinese web | 1000 | 2.462 |

All seven BPE tests passed, covering the supplied pretokenization examples,
round-trip recovery of empty, ASCII, Chinese, accented, and emoji text,
lexicographic tie-breaking, overlapping pair counts, and merge-order encoding.
On 40 random corpora, the incremental trainer produced exactly the same merge
sequences and vocabularies as an independent full-recount implementation using
the same pretokenizer. These checks support correctness on the tested inputs;
the instructor's hidden tests were unavailable.

| Corpus | Order | Model | Perplexity | Bits per byte |
| --- | ---: | --- | ---: | ---: |
| TinyStories | 1 | MLE + floor | 307.84 | 2.6202 |
| TinyStories | 1 | add-δ | 307.85 | 2.6202 |
| TinyStories | 1 | interpolation | 307.95 | 2.6204 |
| TinyStories | 2 | MLE + floor | 31.29 | 1.5746 |
| TinyStories | 2 | add-δ | 28.92 | 1.5387 |
| TinyStories | 2 | interpolation | 28.87 | 1.5378 |
| TinyStories | 3 | MLE + floor | 46.45 | 1.7553 |
| TinyStories | 3 | add-δ | 16.97 | 1.2950 |
| TinyStories | 3 | interpolation | 14.40 | 1.2197 |
| TinyStories | neural (context 3) | untied | 16.70 | 1.2876 |
| Chinese web | 1 | MLE + floor | 571.86 | 3.7229 |
| Chinese web | 1 | add-δ | 571.86 | 3.7229 |
| Chinese web | 1 | interpolation | 572.64 | 3.7237 |
| Chinese web | 2 | MLE + floor | 118.23 | 2.7986 |
| Chinese web | 2 | add-δ | 88.82 | 2.6309 |
| Chinese web | 2 | interpolation | 88.16 | 2.6265 |
| Chinese web | 3 | MLE + floor | 3651.25 | 4.8100 |
| Chinese web | 3 | add-δ | 91.71 | 2.6496 |
| Chinese web | 3 | interpolation | 52.39 | 2.3214 |

For orders 1, 2, and 3, the development-selected δ values were 0.5, 0.1,
and 0.01 on TinyStories, and 0.01, 0.1, and 0.01 on Chinese web.
N-gram checks passed for BOS/EOS counts, normalization on unseen histories,
the MLE scoring floor, EM monotonicity, and sampling from the scoring mixture.

The neural model used context 3, 64-dimensional embeddings, a 64-unit tanh
hidden layer, and an untied output projection. Adam used learning rate 0.003,
batch size 256, and seed 0. With a 30-epoch limit, patience 5, and minimum
development-loss improvement of 0.001 nats/token, training stopped at epoch
26 and restored epoch 21, the checkpoint with the lowest development loss.
Development loss fell from 2.8915 at epoch 3 to 2.8369 at epoch 21; test BPB
improved from 1.3114 to 1.2876. It remained above the interpolated trigram's
1.2197 and the context-matched interpolated four-gram's 1.1549. This shows
that three epochs were insufficient, but longer training alone did not close
the gap for this configuration. Neural checks passed for example construction,
tensor shapes, shared parameters, CPU/GPU training, and checkpoint restoration.
Training history and the additional comparisons are in
`runs/2026-09-30/supplemental.json`.

## 2. Samples

Three TinyStories samples from the interpolated trigram, with random seeds
11, 23, and 37 respectively. Each reached the 120-token generation limit;
the decoded outputs below are unchanged.

```text
Once upon a time, "Can I stay heavy was scared and ran to open it.
Sam smiled�, Lily saw the r Spe and cooler and our party aded shred, "You're welong to him, you mean to hurt the other side, and beautiful!"
When with a he saw a cat walked, and oran friends, the yard. He could bike with John saw a little boy named Tom. One day, Timmy's help
```

```text
Lily and Max was very happy. They put the scarf. She was looking for the samirew the ball. Let goes or distant place came to the barrel. Can you help me fix their shoes were good friends.
One day, ” he saw a big tree and us?" Tim asked.
As they walked thred picked up the stars out for cand you landed safe. She put on his favocols and grateful was important.
```

```text
One day, the lumber to stay a big swinging in the button. It was so shiny and new friends.
"Mary. The bird wanted to help put to sing terries to a brush and found a leap sheeper thanked her help. It smell her dad.
The little fish! He got very wise words and hated the truck and pushed the city. They all came up. She reading it!"
Jamie.
"Let's happiness
```

The samples reproduce story openings, dialogue, and familiar local phrases.
Their two-token context does not maintain a coherent plot or consistent
grammar, and sampled byte fragments can produce malformed words or a
replacement character such as "�".

## 3. One design choice

Choice: uniform interpolation weights versus 20 development-set EM updates,
with training data, vocabulary, and trigram counts fixed.

Claim: learning the weights improves prediction on both supplied corpora.

Evidence: TinyStories test BPB fell from 1.4957 to 1.2197, and Chinese web
from 2.4942 to 2.3214; development BPB fell from 1.5099 to 1.2329 and
2.5317 to 2.3579, respectively. Development likelihood never decreased
across EM updates. The ablation is in `runs/2026-09-30/supplemental.json`.

Limitation: two corpora with one vocabulary size cannot establish whether
the learned weights or improvement transfer to other data or tokenizers.

## 4. Embeddings

Five nearest neighbours by embedding cosine similarity, from `results.json`;
␠ denotes a leading space.

| Token | Five nearest neighbours |
| --- | --- |
| `␠be` | `␠re`, `␠was`, `␠is`, `␠became`, `␠were` |
| `␠on` | `lew`, `On`, `␠under`, `side`, `␠down` |
| `␠of` | `␠with`, `␠by`, `␠into`, `␠eat`, `␠about` |
| `t` | `be`, `ap`, `�`, `ht`, `ex` |

Verb and preposition neighbours suggest shared contexts, although several
fragments lack an obvious semantic relationship. The "�" neighbour is byte
0x8c with zero training occurrences, so its embedding provides no evidence
of learned meaning.

Parameter counts: untied 141,610; tied 77,482, removing 64,128
(1002 × 64). Weight sharing was verified; the tied model was not trained
for a performance comparison.

Embeddings share learned features across different contexts, whereas raw
counts estimate each observed token combination separately.

## AI-use disclosure

- Tools used (name, version if known): OpenAI Codex in the desktop app, using GPT-6.1 Sol and GPT-6 Luna; the app version was not recorded.
- What you used them for (ideas, explanations, debugging, code, prose): GPT-6.1 Sol discussed experiment plans with me, analyzed experimental results, filled in the report, and performed the final checks. GPT-6 Luna implemented the experiment plans, handled implementation and execution details, and carried out the long-running experiments. Across this workflow, Codex substantially implemented the BPE, statistical and neural language models, evaluation code, and supplementary tests; debugged the implementation; and ran training and checks on a remote GPU server provided by Fudan CFFF (Qizhi platform). The implementation and prose are materially AI-assisted.
- What you checked yourself, and how (tests you ran, numbers you recomputed): I reviewed the explanations and reported results for P1–P3, discussed the experiment plan, and questioned whether three neural-training epochs were sufficient. Codex executed the 22 passing tests, compared BPE merges and vocabularies with an independent full-recount implementation, checked probability normalization and EM traces, and matched report values and samples to saved outputs. I did not independently run these tests or manually recompute the metrics; those numerical checks were performed by Codex.
- What you adopted, changed, or rejected, and why: I adopted the additional correctness checks and uniform-versus-EM comparison. I requested longer neural training with early stopping because loss was still improving after three epochs. The final report retains the observed performance gap and imperfect neighbours rather than claiming that neural models always win or that every neighbour has semantic meaning. Supplementary tokenizer cases used [Stanford CS336's public tokenizer tests](https://github.com/stanford-cs336/assignment1-basics/blob/main/tests/test_tokenizer.py) and [BPE-training tests](https://github.com/stanford-cs336/assignment1-basics/blob/main/tests/test_train_bpe.py) as edge-case references, adapted to this assignment's interface.
- I confirm that every number in this report was measured by my own code: Yes for all experimental scores, losses, parameter counts, and test results: they came from the submitted AI-assisted implementation and associated checks run on that remote GPU server. Hyperparameters are specified settings; the parameter reduction is derived from the measured counts. No experimental score was invented or copied from another submission. I take responsibility for the submitted conclusions.
