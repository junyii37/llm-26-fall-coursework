"""ROCm Transformers generation for the existing final-project CLI."""
import os
import runpy
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
from gen import cut_at_stop
import gen

class StopOnMarker(StoppingCriteria):
    def __init__(self, tokenizer, start, markers):
        self.tokenizer, self.start, self.markers = tokenizer, start, markers

    def __call__(self, input_ids, scores, **kwargs):
        tails = self.tokenizer.batch_decode(input_ids[:, max(self.start, input_ids.size(1) - 16):], skip_special_tokens=True)
        return torch.tensor([any(marker in tail for marker in self.markers) for tail in tails], device=input_ids.device)

class ROCmGenerator:
    def __init__(self, backend, model, **kwargs):
        assert torch.cuda.is_available() and torch.version.hip
        self.tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        self.base = self.model
        self.adapter = None
        print("GPU", torch.cuda.get_device_name(0), "model", model, "torch",torch.__version__, flush=True)

    @torch.inference_mode()
    def generate(self, prompts, max_tokens, stop=(), temperature=0.0, adapter=None, chat=False, seed=0):
        if adapter != self.adapter:
            from peft import PeftModel
            if self.adapter: self.base=self.model.unload()
            self.model = PeftModel.from_pretrained(self.base, adapter).eval() if adapter else self.base
            self.adapter = adapter
        torch.manual_seed(seed)
        tok=self.tokenizer
        if chat:
            prompts=[tok.apply_chat_template([{"role":"user","content":p}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts]
        batch_size = int(os.environ.get("FP_BATCH_SIZE","8"))
        eos = self.model.generation_config.eos_token_id
        ends = {eos} if isinstance(eos,int) else set(eos or [tok.eos_token_id])
        result=[]
        for start in range(0,len(prompts),batch_size):
            t0=time.monotonic()
            enc=tok(prompts[start:start+batch_size],return_tensors="pt",padding=True).to("cuda")
            width=enc.input_ids.size(1)
            criteria=StoppingCriteriaList([StopOnMarker(tok,width,stop)]) if stop else None
            options={"temperature":temperature} if temperature else {"temperature":None,"top_p":None,"top_k":None}
            seq=self.model.generate(**enc,do_sample=bool(temperature),max_new_tokens=max_tokens,stopping_criteria=criteria,pad_token_id=tok.pad_token_id,**options)
            for row in seq[:,width:].tolist():
                end=next((i for i,v in enumerate(row) if v in ends),len(row))
                text,hit=cut_at_stop(tok.decode(row[:end],skip_special_tokens=True),stop)
                n=len(tok(text,add_special_tokens=False).input_ids) if hit else end
                result.append(dict(text=text,n_tokens=n,finished=hit or end<len(row)))
            print(f"generated {len(result)}/{len(prompts)} in {time.monotonic()-t0:.1f}s (last batch)",flush=True)
        return result

if __name__ == "__main__":
    gen.make_generator=ROCmGenerator
    entry=sys.argv.pop(1)
    if entry not in ("rewrite","evaluate"): raise ValueError(entry)
    runpy.run_module(entry,run_name="__main__")
