from eval_cache import update_cache
from transformers.cache_utils import DynamicLayer

def store_heads(self, key, value, cache_kwargs=None):
    if key.shape[1]!=8 or value.shape[1]!=8:
        raise ValueError("The evaluation cache expects eight Qwen3-0.6B key/value heads")
    return update_cache(self,key.repeat_interleave(2,dim=1),value.repeat_interleave(2,dim=1),cache_kwargs)

def configure(model,expanded):
    for layer in model.modules():
        if type(layer).__name__ == "Qwen3Attention":
            layer.num_key_value_groups=1 if expanded else 2
