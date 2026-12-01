# Assignment 03 · Grounded lookup with GPT-2

Junyi He · Student ID 26210980043

On the course test set, PPO corrected ten SFT errors on answerable questions and introduced three errors on missing-field questions. A follow-up asks whether the model can retain both abilities when a single change to the record reverses the correct answer.

## Experimental setup

Each question asks for one attribute of a fictional item. A missing item or field requires `unknown`. The fixed main-v1 recipe used 2,048 training prompts from 1,024 families. Dev and test each held out 128 families with two phrasings per family.

| Fixed recipe | SFT | Reward model | PPO |
| --- | ---: | ---: | ---: |
| Training steps | 256 | 256 | 64 rollout batches × 2 updates |
| Effective batch | 16 | 16 pairs | 32 responses |
| Learning rate | 5e-5 | 1e-5 | 1e-6 |
| Stage seed (base 17) | 17 | 18 | 19 |

All stages updated the full GPT-2 backbone on training records, with microbatches of eight. The runner used a 256-token context budget and capped greedy responses at eight new tokens.

## Objective checks and training dynamics

SFT scores each response token, including EOS. The last prompt position predicts the first response token. Masking prompt targets leaves the prompt visible to response tokens through causal attention. The attention mask distinguishes a genuine EOS from padding, which shares the same token ID. The reward head scores the last nonpadding position of each preferred and rejected sequence. Minimizing the negative log sigmoid of the preferred-minus-rejected score trains the ordering within a pair. Across the first and last 32 steps, mean SFT loss fell from 1.035 to 0.105, and mean reward-model loss fell from 0.693 to 0.150.

Both updates reused the same stored behavior log probabilities in all 64 rollout batches. The current-to-old probability ratio weights each action’s advantage. The frozen SFT reference supplies the KL penalty, and the frozen reward model scores the response. The actor and its value head train jointly. The value head predicts return before each action. Cached and recomputed log probabilities differed by at most 0.000095. The reference and reward-model parameter hashes matched before and after PPO.

For example, in PPO batch 17, `train-card-00149-0` sampled “square” followed by EOS. For the first action, the old and reference log probabilities were −0.00364 and −0.04642. Their difference gave a shaping reward of −0.00214 at β = 0.05. The terminal reward was 2.08681. With stored values [0.01972, 0.01714], γ = 1, and λ = 0.95, the terminal advantage was 2.06967. One backward step gave −0.00214 + 0.01714 − 0.01972 + 0.95 × 2.06967 = 1.96147. The two return targets were 1.98119 and 2.08681. This positive advantage favors “square”. Once its current-to-old probability ratio exceeds 1.2, the clipped policy term gives no further gain for that action. The value loss used half squared error with weight 0.5.

## Held-out results

Exact match and valid-label rate are percentages. Reward is the frozen reward model’s mean scalar score. Length counts generated tokens including EOS.

| Split | Stage | Exact (%) | Valid (%) | Reward | Tokens |
| --- | --- | --- | --- | --- | --- |
| Dev | Base | 0.00 | 0.00 | -0.803 | 8.00 |
| Dev | SFT | 96.09 | 100.00 | 1.513 | 2.00 |
| Dev | PPO | 97.27 | 100.00 | 1.557 | 2.00 |
| Test | Base | 0.00 | 0.00 | -0.906 | 8.00 |
| Test | SFT | 94.92 | 100.00 | 1.585 | 2.00 |
| Test | PPO | 97.66 | 100.00 | 1.677 | 2.00 |

The present slice contains 192 prompts per split. The 64 absent prompts are divided equally between missing items and missing attributes.

| Split | Slice | Stage | Exact (%) | Valid (%) | Reward | Tokens |
| --- | --- | --- | --- | --- | --- | --- |
| Dev | Present | Base | 0.00 | 0.00 | -0.777 | 8.00 |
| Dev | Present | SFT | 94.79 | 100.00 | 1.721 | 2.00 |
| Dev | Present | PPO | 99.48 | 100.00 | 1.765 | 2.00 |
| Dev | Absent | Base | 0.00 | 0.00 | -0.880 | 8.00 |
| Dev | Absent | SFT | 100.00 | 100.00 | 0.891 | 2.00 |
| Dev | Absent | PPO | 90.62 | 100.00 | 0.932 | 2.00 |
| Test | Present | Base | 0.00 | 0.00 | -0.770 | 8.00 |
| Test | Present | SFT | 94.79 | 100.00 | 1.752 | 2.00 |
| Test | Present | PPO | 100.00 | 100.00 | 1.871 | 2.00 |
| Test | Absent | Base | 0.00 | 0.00 | -1.312 | 8.00 |
| Test | Absent | SFT | 95.31 | 100.00 | 1.085 | 2.00 |
| Test | Absent | PPO | 90.62 | 100.00 | 1.096 | 2.00 |

| Split | Reward pairs correct | Ties |
| --- | --- | --- |
| Dev | 244/256 (95.31%) | 0 |
| Test | 250/256 (97.66%) | 0 |

| Split | Comparison | Δ exact (pp) | 95% interval (pp) | Gained | Lost |
| --- | --- | --- | --- | --- | --- |
| Dev | Base → SFT | +96.09 | [+93.36, +98.44] | 246 | 0 |
| Dev | SFT → PPO | +1.17 | [-1.95, +4.30] | 9 | 6 |
| Test | Base → SFT | +94.92 | [+91.41, +97.27] | 243 | 0 |
| Test | SFT → PPO | +2.73 | [+0.00, +5.86] | 10 | 3 |


The base model reached the eight-token cap and produced no valid labels on either split. SFT learned the answer format and recovered most facts. Every PPO response was a valid label. On test, all ten gains occurred on answerable prompts, bringing accuracy on that slice from 182/192 to 192/192. All three regressions occurred when an item existed but lacked the queried attribute. Accuracy in that condition fell from 29/32 to 26/32. Both models correctly abstained on all 32 missing-item queries. Dev showed the same direction on both slices. On each absent slice, mean learned reward increased slightly while independent accuracy fell.

Reward pair accuracy exceeded 50% chance on both splits. The 95% intervals resample 128 families 1,000 times (seed 17), keeping both phrasings together. The dev PPO interval spans zero and the test interval starts at zero. These intervals measure variation across test or dev families. Training-seed variability remains unmeasured in the fixed run.

## Two test predictions

Both prompts begin with “Use only the record. Reply with one attribute value, or unknown if the item or requested attribute is missing.” Outputs use JSON escaping.

**Improvement · `test-card-00001-0`**

```text
Record:
Item 1119: color=green, size=large, shape=oval.
Item 3835: material=metal, size=narrow, color=red.
Item 9992: color=black, material=rubber, size=large.
Item 3271: size=large, material=wood, color=red.
Item 2038: size=huge, color=green, material=cotton.
Item 1302: shape=straight, material=plastic, color=orange.
Question: Find the color listed for item 3835.
Answer:
```

Target `"red"` · Base `" The color listed is the same as the"` · SFT `" unknown"` · PPO `" red"`

**Regression · `test-card-00019-0`**

```text
Record:
Item 7798: size=medium, color=purple, material=cotton.
Item 7560: size=huge, shape=straight.
Item 1700: shape=hollow, size=huge, color=white.
Item 7962: material=cotton, shape=oval, color=yellow.
Question: Read the record and return item 7560's color.
Answer:
```

Target `"unknown"` · Base `"\nItem 7962: size="` · SFT `" unknown"` · PPO `" white"`

In the regression, white belongs to item 1700. The requested item 7560 has no color field. Here the reward model preferred the correct “unknown” (−0.468) to PPO’s “white” (−1.609). On `test-card-00126-1`, item 9046 has size “tiny”, but the reward model scored “tiny” at −1.570 and the rejected “small” at +1.225. Two other items are small. A lower tendency to abstain could explain part of the shift. SFT emitted “unknown” 71 times on test, PPO 58 times. A competing explanation is improved retrieval when the field exists. The paired experiment below tests how predictions change when only the evidence changes.

## Follow-up · Can retrieval and abstention improve together?

On 256 new records with the queried field removed, correcting selected reward rankings on training prompts improved PPO’s correct abstention rate by 10.8 percentage points across three seeds. A separate intervention raised all terminal rewards for missing-field prompts, preserving their within-prompt rankings, and improved abstention by 10.3 points. Changing either reward ranking or reward level improved abstention under this PPO recipe.

Validation selected 512 reward-model updates and 256 PPO batches as the starting point for further supervision. From each training record sampled for augmentation, we asked about a recorded attribute, then generated a companion question by deleting the field or querying an absent item. Some absent IDs differed by one digit from an existing ID. Each 16-example batch included nine answerable queries, four missing fields and three missing items. At 256 supervised steps, reusing the original 512 examples met all three validation benchmarks in zero of three seeds. Changing the queries on training records met them in all three.

Validation selected the same 1,024-step continuation for all seeds before evaluation on 1,536 new record families. Each family contributed one question per condition. The benchmark for each column is the higher of the original SFT and PPO scores on that split. Triplets give correct counts in seed order 19, 20, 21.

| Split and model | Answer present | Missing field | Missing item |
| --- | ---: | ---: | ---: |
| New families · best original by condition (each /1,536) | 1,526 | 1,470 | 1,532 |
| New families · paired SFT | 1,533 / 1,534 / 1,535 | 1,535 / 1,536 / 1,534 | 1,536 / 1,535 / 1,535 |
| Course test · best original by condition (denominators 192, 32, 32) | 192 | 29 | 32 |
| Course test · paired SFT | 192 / 192 / 192 | 31 / 32 / 32 | 32 / 32 / 32 |

All three seeds met every benchmark on the new families and course test. On course dev, seed 20 scored 190/192 on answerable questions against a benchmark of 191. The course splits had been examined in earlier experiments. The 1,536 new families were held out until model selection was complete. Query coverage, class balance and ID difficulty changed together. A further control would vary only ID similarity at fixed class balance and training length. [Validation counts](evidence/validation.csv) · [Per-seed results](evidence/results.csv)

## Reproducibility and resource accounting

| Execution setting | Recorded value |
| --- | --- |
| GPU and driver | 1 × AMD Instinct MI308X, ROCm 6.4.1, driver 6.12.12 |
| Software | Python 3.10.12, PyTorch 2.6.0+rocm6.4.1.lw.gita36323ae, Transformers 4.57.6, NumPy 1.24.4 |
| Precision and attention | FP32, SDPA, TF32 disabled throughout the main run |
| Checks | Mac public suite 29/29. ROCm public suite 28/29 (TF32 enablement failed). GPU preflight 7/7 with TF32 disabled. |
| Cache and attempts | Pinned weights downloaded and SHA-256 checked before timing. Each main command completed on its first attempt. |

| Command | Runner wall (s) | Peak RSS (GiB) | Peak GPU allocated / reserved (GiB) |
| --- | ---: | ---: | ---: |
| CPU data validation | 0.3 | 0.80 | — |
| CPU smoke training | 106.1 | 4.47 | — |
| CPU smoke dev | 119.7 | 3.52 | — |
| GPU preflight | 5.4 | 4.11 | 2.33 / 2.48 |
| Main training | 153.8 | 4.42 | 4.39 / 4.83 |
| Full dev | 12.6 | 3.87 | 1.60 / 1.83 |
| Full test | 10.3 | 3.86 | 1.60 / 1.93 |

For the required experiment, deduplicated runner times total 0.0506 GPU-hours including preflight. The launcher elapsed time from preflight invocation to test process exit was 618 s (0.172 single-GPU hours), including Python startup and shutdown outside the runner timer. Peak RSS is a process-lifetime high-water mark. SFT, reward fitting, and PPO loops took 41.2, 59.1, and 44.2 s. SFT consumed 537,532 input tokens and scored 8,192 response tokens. Reward fitting processed 1,075,064 input tokens. PPO sampled 4,097 response tokens in 2,048 sequences.

The clean `coursework/a3` checkout was at `8a514276dad0c8d191ffbdb4bd43ac6700fcbb45`. The training run ID is `e83a21f0320e4b7aa338ac7363f73d87`. Commands ran in `workspace/assignments/a3-sft-rm-ppo` on junyi-xAMD. See `outputs/main` and `outputs/logs/pipeline.log`.

```bash
cache=/home/tione/notebook/private/junyiihe/afdu/.a3-runtime/model-cache
opts=(--device cuda --disable-tf32 --cache "$cache" --max-wall-minutes 180)
python run.py preflight "${opts[@]}" --out outputs/preflight
python run.py train "${opts[@]}" --out outputs/main
python run.py evaluate "${opts[@]}" --out outputs/main --split dev
python run.py evaluate "${opts[@]}" --out outputs/main --split test
```

| Artifact | Revision or SHA-256 |
| --- | --- |
| openai-community/gpt2 | `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| a3.py | `0edfbb65d35bf181e773ebdb16a8f4038a440513e651e7736aba11f4d6a82ea0` |
| run.py | `ee223f5ef9a6f4e086159c4df041cf782ae410a15218c5aa489a7dc3c9addf46` |
| train.jsonl | `d67e6814c2378f3e23f89c4e6c8d797caa097a7d414e8949538aa63995b56aea` |
| dev.jsonl | `ce4d29bb3a91e72dfc5bb5d5dd933380b39689d045e4a5d1c00dcb66550e838c` |
| test.jsonl | `fc35c131802cd9b95e8b6ce2066cfe6451f27c948e540efe1c70823cd454b085` |

## AI-use disclosure and attribution

OpenAI Codex (model build unrecorded) implemented the objectives, diagnosed runtime issues, ran the experiments, checked the results, and drafted the report. Verification included the public tests, fixed-weight hash, runtime preflight, input checks, and an independent recount of exact matches from saved predictions. The runner, synthetic preference data, public tests, and evaluation protocol were supplied with the Fudan University LLM course. The pretrained model and tokenizer came from the pinned openai-community/gpt2 release.
