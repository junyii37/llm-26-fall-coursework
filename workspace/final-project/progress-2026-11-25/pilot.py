"""Small untrained-student development pilot for the November progress report."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fp"))
from common import DATA, STOP_STRINGS, grade, last_boxed, prompt, read_jsonl, write_jsonl
from gen import cut_at_stop

MODEL = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
SEED = 20261125
CAP = 512
LI_TASK_URL = (
    "https://github.com/Small-Model-Gap/Small-Model-Learnability-Gap/blob/"
    "1863f15a7c58b8a69fb1d18235ea85bca26d0484/lm-evaluation-harness/"
    "lm_eval/tasks/hendrycks_math_500/hendrycks_math_500.yaml"
)


def li_prompt(problem):
    return (
        r"Solve the following math problem. Present the final answer in the format: Final Answer: \boxed{your_answer}."
        f"\nProblem: {problem}\nAnswer:"
    )


class NextProblem(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        # The stop marker is ASCII; the final 16 tokens cover any split of it.
        start = max(self.prompt_length, input_ids.shape[1] - 16)
        tail = self.tokenizer.decode(input_ids[0, start:].tolist(), skip_special_tokens=False)
        return any(marker in tail for marker in STOP_STRINGS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=16, choices=range(1, 17))
    parser.add_argument("--prompt", choices=("original", "li"), default="original")
    parser.add_argument("--extend-truncated-to", type=int, metavar="TOKENS",
                        help="rerun only outputs that hit the previous cap")
    parser.add_argument("--from-cap", type=int, default=CAP,
                        help="cap of the completed parent run (default: 512)")
    args = parser.parse_args()
    if args.from_cap < CAP or (args.from_cap != CAP and not args.extend_truncated_to):
        parser.error("--from-cap must identify a saved run to extend")
    if args.extend_truncated_to is not None and args.extend_truncated_to <= args.from_cap:
        parser.error("--extend-truncated-to must exceed the parent cap")
    render_prompt = li_prompt if args.prompt == "li" else prompt
    dev = sorted((r for r in read_jsonl(DATA / "problems.jsonl") if r["split"] == "dev"),
                 key=lambda r: r["id"])
    sample = random.Random(SEED).sample(dev, 16)
    protocol = dict(model=MODEL, revision=REVISION, seed=SEED, cap=CAP,
                    dtype="bfloat16", device="mps", torch=torch.__version__,
                    transformers=transformers.__version__, ids=[r["id"] for r in sample],
                    prompt_template=render_prompt("{problem}"), stop=STOP_STRINGS, greedy=True)
    evidence = HERE / "evidence"
    if args.prompt == "li":
        evidence = evidence / "li_prompt"
        protocol["prompt_source"] = LI_TASK_URL
    parents = {}
    if args.extend_truncated_to:
        if json.loads((evidence / "protocol.json").read_text()) != protocol:
            raise RuntimeError("The model, prompt, sample, or runtime differs from the original run.")
        parent_dir = evidence if args.from_cap == CAP else evidence / f"cap_{args.from_cap}"
        parent_protocol = json.loads((parent_dir / "protocol.json").read_text())
        if (parent_protocol["cap"] != args.from_cap or
                any(parent_protocol[k] != v for k, v in protocol.items() if k not in ("ids", "cap"))):
            raise RuntimeError("The parent run settings differ from the original.")
        prior = read_jsonl(parent_dir / "baseline.jsonl")
        if [r["id"] for r in prior] != parent_protocol["ids"]:
            raise RuntimeError("The parent sample is incomplete or out of order.")
        parents = {r["id"]: r for r in prior if r["stop_reason"] == "limit"}
        sample = [r for r in sample if r["id"] in parents]
        for r in sample:
            old = parents[r["id"]]
            if (old["problem"], old["gold"], old["generated_tokens"]) != (r["problem"], r["answer"], args.from_cap):
                raise RuntimeError(f"Original input or length mismatch for {r['id']}.")
        protocol.update(parent_cap=args.from_cap, cap=args.extend_truncated_to, ids=[r["id"] for r in sample],
                        selection="all parent outputs that hit the cap; regenerate from the original prompt")
        evidence = evidence / f"cap_{args.extend_truncated_to}"
    evidence.mkdir(parents=True, exist_ok=True)
    config_path = evidence / "protocol.json"
    if config_path.exists() and json.loads(config_path.read_text()) != protocol:
        raise RuntimeError("Existing evidence uses a different protocol.")
    config_path.write_text(json.dumps(protocol, indent=2) + "\n")
    path = evidence / "baseline.jsonl"
    results = read_jsonl(path) if path.exists() else []
    if [r["id"] for r in results] != protocol["ids"][:len(results)]:
        raise RuntimeError("Saved problem IDs differ from the fixed sample.")
    if not sample and not path.exists():
        write_jsonl(path, [])
    if len(results) >= min(args.count, len(sample)):
        return
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    if not torch.backends.mps.is_available():
        raise RuntimeError("This pilot requires the Apple GPU.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": "mps"}, attn_implementation="sdpa",
    ).eval()
    for row in sample[len(results):args.count]:
        input_ids = tokenizer(render_prompt(row["problem"]), return_tensors="pt").input_ids.to("mps")
        stop = NextProblem(tokenizer, input_ids.shape[1])
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(input_ids, attention_mask=torch.ones_like(input_ids),
                                    max_new_tokens=protocol["cap"], do_sample=False, use_cache=True,
                                    pad_token_id=tokenizer.eos_token_id, stopping_criteria=[stop])
        ids = output[0, input_ids.shape[1]:].tolist()
        seconds = time.perf_counter() - start
        if parents:
            prefix = tokenizer.decode(ids[:args.from_cap], skip_special_tokens=True)
            if len(ids) <= args.from_cap or prefix != parents[row["id"]]["output"]:
                raise RuntimeError(f"Regenerated prefix differs for {row['id']}.")
        text, stopped = cut_at_stop(tokenizer.decode(ids, skip_special_tokens=True), STOP_STRINGS)
        reason = "next_problem" if stopped else "eos" if tokenizer.eos_token_id in ids else "limit"
        label = grade(row["answer"], text, reason != "limit")
        result = dict(id=row["id"], problem=row["problem"], gold=row["answer"], output=text,
                      boxed=last_boxed(text), stop_reason=reason, grade=label,
                      generated_tokens=len(ids), seconds=round(seconds, 3),
                      mps_driver_mib=round(torch.mps.driver_allocated_memory()/2**20))
        if parents:
            result["verified_parent_prefix_tokens"] = args.from_cap
        results.append(result)
        write_jsonl(path, results)
        print(f"{len(results)}/{len(sample)} {row['id']} {reason} {label} {len(ids)} tokens "
              f"in {seconds:.1f}s, MPS driver {result['mps_driver_mib']} MiB", flush=True)


if __name__ == "__main__":
    main()
