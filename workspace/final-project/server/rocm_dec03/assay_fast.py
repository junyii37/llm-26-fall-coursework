"""Use the verified KV storage optimization. Model forwards, decoding and scoring use the original runner."""
import os,sys
from pathlib import Path
from transformers.cache_utils import DynamicLayer
from eval_kv_heads import configure,store_heads
import gpu
import assay
from common import prompt,STOP_STRINGS,STUDENT,OUT,read_jsonl
class FastGenerator(gpu.ROCmGenerator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        configure(self.model,True)
        DynamicLayer.update=store_heads

gpu.ROCmGenerator=FastGenerator
action=sys.argv[1]
if action=="verify":
    rows=assay.questions("dev")[192:200]
    g=FastGenerator("rocm",STUDENT)
    name="eqex-long-s1"
    got=g.generate([prompt(r["problem"]) for r in rows],8192,stop=STOP_STRINGS,adapter=str((OUT/"runs"/name/"adapter").resolve()))
    old=read_jsonl(assay.part("dev",name,192))
    for ref,new in zip(old,got):
        for k in ("text","finished","n_tokens"): assert ref[k]==new[k],(ref["id"],k)
    print("All eight full-length greedy outputs match",flush=True)
elif action=="worker": assay.worker(sys.argv[2])
