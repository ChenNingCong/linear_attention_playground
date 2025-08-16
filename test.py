#!/usr/bin/env python
# coding: utf-8

# In[2]:


#!/usr/bin/env python3
import sys
from pathlib import Path

import numpy as np
import os
from gguf import GGUFWriter  # noqa: E402


# Example usage:
def writer_example() -> None:
    # Example usage with a file
    gguf_writer = GGUFWriter("example.gguf", "llama")

    gguf_writer.add_block_count(12)
    gguf_writer.add_uint32("answer", 42)  # Write a 32-bit integer
    gguf_writer.add_float32("answer_in_float", 42.0)  # Write a 32-bit float
    gguf_writer.add_custom_alignment(64)

    tensor1 = np.ones((32,), dtype=np.float32) * 100.0
    tensor2 = np.ones((64,), dtype=np.float32) * 101.0
    tensor3 = np.ones((96,), dtype=np.float32) * 102.0

    gguf_writer.add_tensor("tensor1", tensor1)
    gguf_writer.add_tensor("tensor2", tensor2)
    gguf_writer.add_tensor("tensor3", tensor3)

    gguf_writer.write_header_to_file()
    gguf_writer.write_kv_data_to_file()
    gguf_writer.write_tensors_to_file()

    gguf_writer.close()


if __name__ == '__main__':
    writer_example()


# In[4]:


import torch
import numpy as np
import random
import os

def seed_everything(seed: int):
    """
    Sets the seed for reproducibility in PyTorch, NumPy, and Python's built-in random module.

    Args:
        seed (int): The integer value to use as the seed.
    """
    # Set the seed for PyTorch
    torch.manual_seed(seed)
    
    # Set the seed for CUDA operations if a GPU is available
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # For CuDNN, which can introduce non-determinism in some operations
        # Setting these two options can make CuDNN deterministic
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Set the seed for NumPy
    np.random.seed(seed)
    
    # Set the seed for Python's built-in random module
    random.seed(seed)
    
    # Set the seed for hash functions
    os.environ['PYTHONHASHSEED'] = str(seed)

    print(f"Random seed set to {seed}")


# In[1]:


from rwkvstic.load import RWKV
import torch
# Load the model (supports full path, relative path, and remote paths)
# model = RWKV("RWKV-4-World-0.1B-v1-20230520-ctx4096.pth", mode="pytorch(cpu/gpu)", 
#              dtype=torch.float32, useGPU=True, runtimedtype=torch.float32)
model_1 = RWKV(
    "RWKV-4-Pile-1B5-Instruct-test1-20230124.pth",mode="pytorch(cpu/gpu)",dtype=torch.float32, useGPU=True, runtimedtype=torch.float32
)

# Q: who is Jim Butcher?
# A: Jim Butcher is a very popular American author of fantasy novels. He’s known for the Dresden Files series of novels.<|endoftext|>


# In[8]:


torch.manual_seed(0)
model_1.resetState()
model_1.loadContext(newctx=f"Q:")
model_1.myState


# In[3]:


output


# In[2]:


import torch
weight = torch.load("RWKV-4-Pile-1B5-Instruct-test1-20230124.pth",map_location=torch.device('cuda:0'))


# In[3]:


from collections import OrderedDict
transformer_block = OrderedDict([(i,weight[i]) for i in weight if "blocks" in i])
other_weight = OrderedDict([(i,weight[i]) for i in weight if "blocks" not in i])
other_weight.keys()


# In[ ]:


# from rwkvstic.tokenizer import tokenizer
# tokenizer = tokenizer()
# import torch
# old_weight = torch.load("RWKV-4-Pile-1B5-Instruct-test1-20230124.pth",map_location=torch.device('cuda:0'))
# tokens = tokenizer.convert_tokens_to_ids(
#     tokenizer.tokenize("<|endoftext|>Q: who is Jim Butcher?\n\nA:")
# )
# tokens
# import torch.nn as nn
# from typing import Tuple, List, Optional, Callable

# class RWKV4ChannelMix(nn.Module):
#     def __init__(self, n_dim: int) -> None:
#         super().__init__()
#         self.Wr = nn.Linear(n_dim, n_dim, bias=False)
#         self.Wk = nn.Linear(n_dim, 4 * n_dim, bias=False)
#         self.Wv = nn.Linear(4 * n_dim, n_dim, bias=False)
#         self.norm = nn.LayerNorm(n_dim)
#         self.mu_r = nn.Parameter(torch.zeros(n_dim))
#         self.mu_k = nn.Parameter(torch.zeros(n_dim))

#     def relu2(self, x: torch.Tensor):
#         return torch.relu(x).square()

#     def lerp(self, mu, x: torch.Tensor, x_prev: torch.Tensor):
#         return mu * x + (1 - mu) * x_prev

#     def forward(self, x: torch.Tensor, x_prev: torch.Tensor):
#         old_x = x
#         x = self.norm(x)
#         x_prev = self.norm(x_prev)
#         r = self.Wr(self.lerp(self.mu_r, x, x_prev))
#         k = self.Wk(self.lerp(self.mu_k, x, x_prev))
#         o = torch.sigmoid(r) * self.Wv(self.relu2(k))
#         # residual connection
#         return old_x + o


# class RWKV4TimeMix(nn.Module):
#     def __init__(
#         self,
#         n_dim: int,
#     ) -> None:
#         super().__init__()
#         self.Wr = nn.Linear(n_dim, n_dim, bias=False)
#         self.Wk = nn.Linear(n_dim, n_dim, bias=False)
#         self.Wv = nn.Linear(n_dim, n_dim, bias=False)
#         self.norm = nn.LayerNorm(n_dim)
#         self.mu_r = nn.Parameter(torch.zeros(n_dim))
#         self.mu_k = nn.Parameter(torch.zeros(n_dim))
#         self.mu_v = nn.Parameter(torch.zeros(n_dim))
#         self.exp_w = nn.Parameter(torch.zeros(n_dim))
#         self.u = nn.Parameter(torch.zeros(n_dim))
#         self.Wo = nn.Linear(n_dim, n_dim, bias=False)
#     def lerp(self, mu, x: torch.Tensor, x_prev: torch.Tensor):
#         return mu * x + (1 - mu) * x_prev

#     def forward(
#         self,
#         x: torch.Tensor,
#         x_prev: torch.Tensor,
#         numerator: torch.Tensor,
#         denominator: torch.Tensor
#     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#         # x : (B, N)
#         # x_prev : (B, N)
#         old_x = x
#         x = self.norm(x)
#         x_prev = self.norm(x_prev)
#         r = self.Wr(self.lerp(self.mu_r, x, x_prev))
#         k = self.Wk(self.lerp(self.mu_k, x, x_prev))
#         v = self.Wv(self.lerp(self.mu_v, x, x_prev))
#         # denominator is \sigma
#         wkv = (numerator + (k + self.u).exp() * v) / (denominator + (k + self.u).exp())
#         numerator = self.exp_w * numerator + k.exp() * v
#         denominator = self.exp_w * denominator + k.exp()
#         o = self.Wo(torch.sigmoid(r) * wkv)
#         # residual connection
#         return old_x + o, numerator, denominator
    
# class RWKV4Block(nn.Module):
#     def __init__(self, n_dim: int) -> None:
#         super().__init__()
#         self.channel_mix = RWKV4ChannelMix(n_dim)
#         self.time_mix = RWKV4TimeMix(n_dim)

#     def forward(
#         self,
#         x: torch.Tensor,
#         x_prev: torch.Tensor,
#         numerator: torch.Tensor,
#         denominator: torch.Tensor
#     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#         x, numerator, denominator = self.time_mix(x, x_prev, numerator, denominator)
#         return self.channel_mix(x, x_prev), numerator, denominator

# class RWKV4(nn.Module):
#     def __init__(self, vocab_size: int, n_dim: int, n_layers: int) -> None:
#         super().__init__()
#         self.embedding = nn.Embedding(vocab_size, n_dim)
#         self.emb_norm = nn.LayerNorm(n_dim)
#         self.blocks = nn.ModuleList([RWKV4Block(n_dim) for _ in range(n_layers)])
#         self.ln_out = nn.LayerNorm(n_dim)
#         self.head = nn.Linear(n_dim, vocab_size, bias=False)

#     def forward(self, x: torch.Tensor, x_prevs: List[torch.Tensor], numerators: List[torch.Tensor],  denominators: List[torch.Tensor]):
#         x = self.emb_norm(self.embedding(x))
#         xs : List[torch.Tensor] = [x]
#         new_numerator = []
#         new_denominator = []
#         for i, block in enumerate(self.blocks):
#             x, numerator, denominator = block(x, x_prevs[i], numerators[i], denominators[i])
#             xs.append(x)
#             new_numerator.append(numerator)
#             new_denominator.append(denominator)
#         x = self.ln_out(x)
#         return self.head(x), xs, new_numerator, new_denominator
    


# In[ ]:


from rwkvstic.tokenizer import tokenizer
tokenizer = tokenizer()
import torch
try:
    old_weight
except:
    old_weight = torch.load("RWKV-4-Pile-1B5-Instruct-test1-20230124.pth",map_location=torch.device('cuda:0'))
tokens = tokenizer.convert_tokens_to_ids(
    tokenizer.tokenize("Q: who is Jim Butcher?\n\nA:")
)
tokens

torch.set_default_device("cuda:0")

import torch.nn as nn
from typing import Tuple, List, Optional, Callable
from dataclasses import dataclass
@dataclass
class RWKV4State:
    time_mix_prev : torch.Tensor
    channel_mix_prev : torch.Tensor
    numerator : torch.Tensor
    denominator : torch.Tensor

class RWKV4ChannelMix(nn.Module):
    def __init__(self, n_dim: int) -> None:
        super().__init__()
        self.Wr = nn.Linear(n_dim, n_dim, bias=False)
        self.Wk = nn.Linear(n_dim, 4 * n_dim, bias=False)
        self.Wv = nn.Linear(4 * n_dim, n_dim, bias=False)
        self.norm = nn.LayerNorm(n_dim)
        self.mu_r = nn.Parameter(torch.zeros(n_dim))
        self.mu_k = nn.Parameter(torch.zeros(n_dim))

    def relu2(self, x: torch.Tensor):
        return torch.relu(x).square()

    def lerp(self, mu, x: torch.Tensor, x_prev: torch.Tensor):
        return mu * x + (1 - mu) * x_prev

    def forward(self, x: torch.Tensor, x_prev: torch.Tensor):
        old_x = x
        x = self.norm(x)
        # x_prev is already normalized
        r = self.Wr(self.lerp(self.mu_r, x, x_prev))
        k = self.Wk(self.lerp(self.mu_k, x, x_prev))
        o = torch.sigmoid(r) * self.Wv(self.relu2(k))
        # residual connection
        return old_x + o, x


class RWKV4TimeMix(nn.Module):
    def __init__(
        self,
        n_dim: int,
    ) -> None:
        super().__init__()
        self.Wr = nn.Linear(n_dim, n_dim, bias=False)
        self.Wk = nn.Linear(n_dim, n_dim, bias=False)
        self.Wv = nn.Linear(n_dim, n_dim, bias=False)
        self.norm = nn.LayerNorm(n_dim)
        self.mu_r = nn.Parameter(torch.zeros(n_dim))
        self.mu_k = nn.Parameter(torch.zeros(n_dim))
        self.mu_v = nn.Parameter(torch.zeros(n_dim))
        self.exp_w = nn.Parameter(torch.zeros(n_dim))
        self.u = nn.Parameter(torch.zeros(n_dim))
        self.Wo = nn.Linear(n_dim, n_dim, bias=False)

    def lerp(self, mu, x: torch.Tensor, x_prev: torch.Tensor):
        return mu * x + (1 - mu) * x_prev

    def forward(
        self,
        x: torch.Tensor,
        x_prev: torch.Tensor,
        numerator: torch.Tensor,
        denominator: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x : (B, N)
        # x_prev : (B, N)
        old_x = x
        x = self.norm(x)
        r = self.Wr(self.lerp(self.mu_r, x, x_prev))
        k = self.Wk(self.lerp(self.mu_k, x, x_prev))
        v = self.Wv(self.lerp(self.mu_v, x, x_prev))
        # denominator is \sigma
        wkv = (numerator + (k + self.u).exp() * v) / (denominator + (k + self.u).exp())
        numerator = self.exp_w * numerator + k.exp() * v
        denominator = self.exp_w * denominator + k.exp()
        o = self.Wo(torch.sigmoid(r) * wkv)
        # residual connection
        return old_x + o, numerator, denominator, x
    
class RWKV4Block(nn.Module):
    def __init__(self, n_dim: int) -> None:
        super().__init__()
        self.channel_mix = RWKV4ChannelMix(n_dim)
        self.time_mix = RWKV4TimeMix(n_dim)

    def forward(
        self,
        x : torch.Tensor,
        state : RWKV4State
    ):
        x, numerator, denominator, time_mix_prev = self.time_mix(x, state.time_mix_prev, state.numerator, state.denominator)
        x, channel_mix_prev = self.channel_mix(x, state.channel_mix_prev)
        return x, RWKV4State(
                          time_mix_prev=time_mix_prev, 
                          channel_mix_prev=channel_mix_prev,
                          numerator=numerator,
                          denominator=denominator)

class RWKV4(nn.Module):
    def __init__(self, vocab_size: int, n_dim: int, n_layers: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, n_dim)
        self.emb_norm = nn.LayerNorm(n_dim)
        self.blocks = nn.ModuleList([RWKV4Block(n_dim) for _ in range(n_layers)])
        self.ln_out = nn.LayerNorm(n_dim)
        self.head = nn.Linear(n_dim, vocab_size, bias=False)

    def forward(self, x: torch.Tensor, state : List[RWKV4State]):
        x = self.emb_norm(self.embedding(x))
        new_states = []
        for i, block in enumerate(self.blocks):
            x, new_state = block(x, state[i])
            new_states.append(new_state)
        x = self.ln_out(x)
        return self.head(x), new_states
    
torch.set_default_device("cuda:0")


import torch
import gc
from collections import OrderedDict
model = None
weight = None
ffn = attn = None
for i in range(2):
    gc.collect()
    torch.cuda.empty_cache()

weight = OrderedDict([(i, old_weight[i]) for i in old_weight])
for i in range(2):
    gc.collect()
    torch.cuda.empty_cache()
layers = set([int(i.split(".")[1]) for i in weight if "blocks" in i])
print(layers)
model = RWKV4(vocab_size=50277, n_dim=2048, n_layers=len(layers))

@torch.no_grad
def load_param(param : nn.Parameter | torch.Tensor, v : torch.Tensor):
    old = param.requires_grad
    param.requires_grad_(False)
    param.copy_(v)
    param.requires_grad_(old)

def safe_load(param : nn.Parameter | torch.Tensor, k : str, preprocess : Optional[Callable[[torch.Tensor], torch.Tensor]] = None):
    tmp = weight[k]
    if preprocess:
        tmp = preprocess(tmp)
    load_param(param, tmp)
    del weight[k]

safe_load(model.embedding.weight, "emb.weight")
safe_load(model.ln_out.weight, "ln_out.weight")
safe_load(model.ln_out.bias, "ln_out.bias")
safe_load(model.head.weight, "head.weight")
safe_load(model.emb_norm.weight, "blocks.0.ln0.weight")
safe_load(model.emb_norm.bias, "blocks.0.ln0.bias")

for i in layers:
    attn : RWKV4TimeMix = model.blocks[i].time_mix
    squeeze2 = lambda x:x.squeeze(0).squeeze(0)
    safe_load(attn.mu_r, f"blocks.{i}.att.time_mix_r", squeeze2)
    safe_load(attn.mu_k, f"blocks.{i}.att.time_mix_k", squeeze2)
    safe_load(attn.mu_v, f"blocks.{i}.att.time_mix_v", squeeze2)

    safe_load(attn.Wr.weight, f"blocks.{i}.att.receptance.weight")
    safe_load(attn.Wk.weight, f"blocks.{i}.att.key.weight")
    safe_load(attn.Wv.weight, f"blocks.{i}.att.value.weight")
    def apply_exp_decay(x):
        return (-(x.exp())).exp()
    safe_load(attn.exp_w,  f"blocks.{i}.att.time_decay",apply_exp_decay)
    safe_load(attn.u,  f"blocks.{i}.att.time_first")
    safe_load(attn.Wo.weight,  f"blocks.{i}.att.output.weight")

    safe_load(attn.norm.weight, f"blocks.{i}.ln1.weight")
    safe_load(attn.norm.bias, f"blocks.{i}.ln1.bias")

    ffn : RWKV4ChannelMix = model.blocks[i].channel_mix
    safe_load(ffn.mu_r, f"blocks.{i}.ffn.time_mix_r", squeeze2)
    safe_load(ffn.mu_k, f"blocks.{i}.ffn.time_mix_k", squeeze2)
    safe_load(ffn.Wr.weight, f"blocks.{i}.ffn.receptance.weight")
    safe_load(ffn.Wk.weight, f"blocks.{i}.ffn.key.weight")
    safe_load(ffn.Wv.weight, f"blocks.{i}.ffn.value.weight")
    safe_load(ffn.norm.weight, f"blocks.{i}.ln2.weight")
    safe_load(ffn.norm.bias, f"blocks.{i}.ln2.bias")

for i in weight:
    if '.0.' in i or '.1.' in i:
        print(i)

n_dim = 2048
def broadcast_unsqueeze_batch(x:List[torch.Tensor]):
    return [i.unsqueeze(0) for i in x]
all_tokens : List[int] = tokenizer.convert_tokens_to_ids(tokenizer.tokenize("Q: What is your name"))
total_x = torch.tensor(all_tokens)
time_mix_prevs = broadcast_unsqueeze_batch([torch.zeros(n_dim) for i in range(len(layers))])
channel_mix_prevs = broadcast_unsqueeze_batch([torch.zeros(n_dim) for i in range(len(layers))])
numerator = broadcast_unsqueeze_batch([torch.zeros(n_dim) for i in range(len(layers))])
denominator = broadcast_unsqueeze_batch([torch.zeros(n_dim) for i in range(len(layers))])
def makeEmptyState(n_dim):
    return RWKV4State(
               time_mix_prev=torch.zeros(n_dim),
                channel_mix_prev=torch.zeros(n_dim),
                 numerator=torch.zeros(n_dim),
                  denominator=torch.zeros(n_dim))
state = [makeEmptyState(n_dim=n_dim) for i in range(len(layers))]
with torch.no_grad():
    for i in all_tokens[:-1]:
        output, state = model(torch.tensor([i]), state)
    x = all_tokens[-1]
    for i in range(30):
        output, state = model(torch.tensor([x]), state)
        p = output.softmax(-1)
        if not p.isfinite().all().item():
            assert False
        token_id = torch.multinomial(p, num_samples=1).item()
        # if token_id.item() == 0:
        #     break
        x = token_id
        if token_id == 0:
            break
        all_tokens.append(token_id)
    print(tokenizer.decode(all_tokens))


# In[ ]:




