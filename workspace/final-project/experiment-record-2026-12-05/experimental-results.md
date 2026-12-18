# Shorter Math Solutions Help a Small Model Finish Its Answers

## Experimental results

At a fixed budget of approximately 1.47 million training response tokens per epoch, Qwen3-0.6B-Base performed best on MATH-500 after learning from public short solutions (50.87%). Rewriting the original long solutions with Qwen3-8B also improved accuracy, from 29.60% to 44.93%. The benefit persisted when the student saw exactly the same 5,180 questions. The evidence supports using concise worked solutions for this student. Both the content of a solution and the way its steps are expressed can change during compression.

### Main comparison

Each trained condition used two epochs of response-only LoRA SFT and seeds 1, 2 and 3. The public long and short solutions came from QwQ-32B-Preview and Qwen2.5-32B-Instruct, respectively. Our rewriter received the problem and the long solution. We checked completion, final-answer equivalence and reduction in length. At equal tokens we kept whole solutions, so the student saw 1,061–1,108 long solutions, 3,371–3,420 public short solutions, or 5,180 rewrites. This controls supervised response tokens per epoch. It permits variation in prompt tokens, optimizer steps and problem coverage.

| Supervision | Same 5,180 records | Same response-token budget |
|---|---:|---:|
| Public short solution | 50.33% | 50.87% |
| Our rewrite of the long solution | 44.93% | 44.93% |
| Original long solution | 28.87% | 29.60% |
| Final answer only | 13.00% | — |
| Untuned student | 19.40% | 19.40% |

Scores are three-seed mean final-answer accuracies under greedy decoding, except for the single untuned evaluation. The full rewrite dataset defines the token budget, so its scores in the two columns come from the same models. A held-out 200-question development set selected the common 3,072-token scoring limit before the main test evaluation. Compared on the same questions, rewriting gained 16.07 percentage points over long solutions (paired 95% interval 13.00 to 19.13). At equal tokens the gain was 15.33 points (12.40 to 18.27). Answer-only training scored below the untuned model despite having the same training questions as the worked-solution conditions.

![MATH-500 accuracy versus supervised response tokens over two epochs](acc_vs_tokens.png)

Each point represents a training condition. Error bars show the standard deviation across seeds. The dashed line is untuned accuracy.

### Paired length control

A follow-up experiment tested whether the public short solution retained its advantage when we approximately matched each rewrite to its length. The rewriter saw the public solution's token count and could revise its draft up to four times. Acceptance required a finished response, a correct final answer, a length within 15% of the target and a reduction from the original long solution. Both arms trained on the same retained questions, in the same order before seeded training shuffles. We reused the frozen evaluation protocol.

Of 5,180 candidate pairs, 4,051 passed (78.2%). The resulting public and rewrite sets contained 1,756,667 and 1,751,144 supervised tokens per epoch, a 0.31% difference. The median absolute per-question relative length error was 7.62%. Retained and excluded questions had median target lengths of 375 and 378 tokens. Retention by ascending target-length quartile was 997, 1,035, 1,005 and 1,014 of 1,295. Selection on mathematical difficulty or ease of rewriting remains possible.

| At 3,072 tokens | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---:|---:|---:|---:|
| Public short, MATH-500 | 50.0% | 49.0% | 51.2% | 50.07% |
| Length-matched rewrite, MATH-500 | 48.8% | 45.8% | 48.6% | 47.73% |
| Public short, development | 67.5% | 69.5% | 68.0% | 68.33% |
| Length-matched rewrite, development | 62.5% | 64.5% | 63.5% | 63.50% |

Public short led by 2.33 points on MATH-500. The paired question-bootstrap 95% interval was −0.27 to 4.93 points (10,000 resamples, conditional on the three seeds). Thus the data allow both a near tie and a practically relevant public-short advantage. At 8,192 tokens the lead was 2.27 points. The initial same-question gap was 5.40 points, but this follow-up changed the rewrite instructions and selected a new training subset. The difference between the two gaps cannot be assigned to length alone. This follow-up was designed after seeing the primary results.

### Paired errors in the length-matched comparison

Across the 500 test questions and three paired seeds, both models answered correctly 583 times and both missed 616 times. Public short alone answered correctly 168 times, and the matched rewrite alone answered correctly 133 times. The net difference of 35 out of 1,500 reproduces the 2.33-point lead. These observations share questions across seeds. Counting each question once and requiring at least two correct seeds per arm gives 197 both-correct, 222 both-incorrect, 45 public-only and 36 rewrite-only questions.

At the primary cap the public arm produced 647 completed wrong answers, 101 truncations and one malformed answer. The rewrite arm produced 692 completed wrong answers and 92 truncations. Its score deficit therefore came from more completed wrong answers, even though it suffered fewer truncations.

We inspected seed 1 for three questions in each direction. To avoid choosing examples by topic or how cleanly a model solved them, we restricted the sample to questions where all three seeds in one arm succeeded and all three in the other missed. There were five such public-only and six rewrite-only questions. Within each direction we selected three by a fixed hash of the question ID. The cases illustrate failure modes. Their frequencies in this selected sample do not estimate prevalence.

| MATH-500 item | Credited arm | What happened in the seed-1 responses |
|---|---|---|
| Geometry 226 | Public short | The tangent radii give two right angles in the quadrilateral, leaving 180° for the other two. The rewrite called a chord a radius and returned 135°. The public output received credit for 180° despite putting right angles at the wrong vertices and contradicting itself. |
| Algebra 668 | Public short | For the arithmetic sequence 9, x, 81, public short set the two gaps equal and obtained 45. The rewrite treated the full span of 72 as a single step and returned 81. |
| Number theory 533 | Public short | Public short recognized the four-digit period 1331, used a denominator of 9,999 and obtained 1,030 for the requested sum. The rewrite treated it as a three-digit period and returned 2,330. |
| Algebra 1143 | Matched rewrite | Public short assumed the point closest to the origin was the parabola's vertex and obtained a squared distance of 81. The rewrite minimized the squared distance in the variable x², giving 17. |
| Number theory 914 | Matched rewrite | Public short omitted 29 when listing odd primes under 30 and counted eight. The rewrite included 29 and counted nine. |
| Counting and probability 377 | Matched rewrite | Both set up the binomial probability correctly and reached 2,240/78,125. Public short changed its value in the final simplification. The rewrite divided both numerator and denominator by five, giving 448/15,625. |

### Long outputs and the scoring limit

On the same 5,180 training records, the long arm scored 433/1,500 at 3,072 tokens and 436/1,500 at 8,192 tokens. The additional 5,120 tokens recovered three correct answers. At 8,192, 886 outputs still ended at the cap. We screened for exact repetition by counting any stripped line at least 40 characters long that appeared at least five times in a response. This exploratory screen flagged **768/886 truncated outputs (86.7%)** and **3/614 finished outputs (0.5%)**. Longer outputs have more opportunity to repeat a line, and some legitimate derivations reuse formulas. This measure describes an association with truncation.

We read three seed-1 capped outputs selected by a fixed hash. In Precalculus 1082 the student repeatedly expanded the same area expression and retained an extra squared term after substitution. In Counting and Probability 731 it repeated the same assertion that a region in a rectangle could be characterized by a fixed distance from its center. In Intermediate Algebra 1063 it repeatedly restarted a fractional-linear iteration from an incorrect first iterate. These cases help explain why extending generation so rarely recovered a correct answer.

### Completion and selection across training seeds

On the same training records, the rewrite gained 286 correct answers among pairs where only one model finished and lost 45 among jointly completed pairs. This gives a net gain of 241. At 8,192 the net gain was 238. Of 285 pairs where the long model failed to finish and the rewrite was correct at 8,192, 244 met the repeated-line criterion in the long response. Selection on the current outputs can distort the comparison. When selecting questions on both other seeds and scoring the held-out seed, the rewrite answered 270/378 correctly versus 216/378 for the long model. See the [experiment record](../final-report/experiment-record.md) for the exploratory analysis and uncertainty checks.

### Changes to the training solutions

Two retained training problems were selected by the same deterministic procedure with a separate sampling label. We compared each long source, public short solution, original rewrite and length-matched rewrite. In the basement-pump problem (train-01003), the source made and later corrected an arithmetic slip while converting cubic feet to gallons. Both rewrites retained the unit conversion, combined pumping rate and division that give 360 minutes. In the spinner problem (train-04596), both rewrites preserved all five cases and their counts of 10, 10, 9, 7 and 5. They dispensed with the source's second derivation by counting the complement. These examples show how self-correction and duplicate verification can be removed while the decisive steps survive. They cannot establish step preservation across the training pool or explain an individual test error.

### Scope and reproducibility

The comparisons concern one 0.6B student, one mathematics benchmark, the specified LoRA setup and three seeds. They support concise worked solutions under both budget controls. Final-answer grading measures a different property from the validity of every intermediate step, as Geometry 226 illustrates. Neither the matched-length control nor the case review identifies a unique causal contribution of teacher style.

The [primary comparison](main_paired_results.json), [length-matched comparison](length_matched_results.json) and [error audit](error_audit.json) contain the measured values. To reproduce the audit, run `python3 analyze_errors.py <dec03-runtime-directory> <final-project/data> <output.json>` with the archived evaluation shards and paired training manifest files in place. The script checks ordered test IDs and reference answers, reproduces the reported seed scores of the follow-up, and records the sample IDs, failure counts and selection rule.
