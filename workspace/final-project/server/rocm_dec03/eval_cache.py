"""Grow the Transformers greedy attention cache by capacity, retaining the logical KV prefix."""
from transformers.cache_utils import DynamicLayer
import torch

def update_cache(self, key_states, value_states, cache_kwargs=None):
    if not self.is_initialized:
        self.lazy_initialization(key_states)
    previous = self.get_seq_length()
    length = previous + key_states.shape[-2]
    capacity = getattr(self, "_capacity", 0)
    if length > capacity:
        # Round up in 512-token blocks. No arithmetic on the stored activations.
        capacity = ((length + 511) // 512) * 512
        shape = (*key_states.shape[:-2], capacity, key_states.shape[-1])
        key_buffer = key_states.new_empty(shape)
        val_buffer = value_states.new_empty(shape)
        if previous:
            key_buffer[..., :previous, :].copy_(self.keys)
            val_buffer[..., :previous, :].copy_(self.values)
        self._key_buffer, self._val_buffer, self._capacity = key_buffer, val_buffer, capacity
    self._key_buffer[..., previous:length, :].copy_(key_states)
    self._val_buffer[..., previous:length, :].copy_(value_states)
    self.keys = self._key_buffer[..., :length, :]
    self.values = self._val_buffer[..., :length, :]
    return self.keys, self.values

def enable():
    DynamicLayer.update = update_cache
