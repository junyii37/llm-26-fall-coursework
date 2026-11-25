"""Text generation with vLLM (server) or plain transformers (Mac smoke tests).

Each result is {"text", "n_tokens", "finished"}; finished is False only when the
generation hit max_tokens without EOS or a stop string.
"""


def cut_at_stop(text, stop):
    cuts = [text.find(s) for s in stop if s in text]
    return (text[: min(cuts)], True) if cuts else (text, False)


class VLLMGenerator:
    def __init__(self, model, max_model_len, lora_rank=0, gpu_memory_utilization=0.85, seed=0):
        from vllm import LLM

        kw = dict(enable_lora=True, max_lora_rank=lora_rank, max_loras=1) if lora_rank else {}
        self.llm = LLM(model=model, dtype="bfloat16", max_model_len=max_model_len, seed=seed,
                       gpu_memory_utilization=gpu_memory_utilization, enable_prefix_caching=True, **kw)
        self._lora_ids = {}

    def _lora(self, adapter):
        if adapter is None:
            return None
        from vllm.lora.request import LoRARequest

        idx = self._lora_ids.setdefault(adapter, len(self._lora_ids) + 1)
        return LoRARequest(f"a{idx}", idx, adapter)

    def generate(self, prompts, max_tokens, stop=(), temperature=0.0, adapter=None, chat=False, seed=0):
        from vllm import SamplingParams

        sp = SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=list(stop), seed=seed)
        if chat:
            msgs = [[{"role": "user", "content": p}] for p in prompts]
            outs = self.llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False})
        else:
            outs = self.llm.generate(prompts, sp, lora_request=self._lora(adapter))
        res = []
        for o in outs:
            c = o.outputs[0]
            res.append({"text": c.text, "n_tokens": len(c.token_ids), "finished": c.finish_reason != "length"})
        return res


class HFGenerator:
    """Slow, unbatched; only for checking the pipeline on a laptop."""

    def __init__(self, model, max_model_len=None, lora_rank=0, seed=0, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(seed)
        self.tok = AutoTokenizer.from_pretrained(model)
        self.base = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32)
        self.base.eval()
        self._adapter, self.model = None, self.base

    def _set_adapter(self, adapter):
        if adapter == self._adapter:
            return
        from peft import PeftModel

        if self._adapter is not None:
            self.base = self.model.unload()
        self.model = PeftModel.from_pretrained(self.base, adapter) if adapter else self.base
        self.model.eval()
        self._adapter = adapter

    def generate(self, prompts, max_tokens, stop=(), temperature=0.0, adapter=None, chat=False, seed=0):
        import torch

        self._set_adapter(adapter)
        res = []
        for p in prompts:
            if chat:
                p = self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
            ids = self.tok(p, return_tensors="pt").input_ids
            with torch.no_grad():
                out = self.model.generate(ids, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                          temperature=temperature or None, top_p=None, top_k=None,
                                          pad_token_id=self.tok.eos_token_id)
            new = out[0, ids.shape[1]:].tolist()
            hit_eos = self.tok.eos_token_id in new
            if hit_eos:
                new = new[: new.index(self.tok.eos_token_id)]
            text, hit_stop = cut_at_stop(self.tok.decode(new, skip_special_tokens=True), stop)
            n = len(self.tok(text).input_ids) if hit_stop else len(new)
            res.append({"text": text, "n_tokens": n, "finished": hit_eos or hit_stop})
        return res


def make_generator(backend, model, **kw):
    return (VLLMGenerator if backend == "vllm" else HFGenerator)(model, **kw)
