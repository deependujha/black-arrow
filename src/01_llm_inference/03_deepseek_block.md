# A DeepSeek block

The pages before this one each took apart one piece of a modern LLM. This page puts the pieces back together: one transformer block as DeepSeek-V3 builds it, the same block in code, and an account of where the model's 671 billion parameters are.

It is also the map from Vizuara's [Build DeepSeek from Scratch](https://www.youtube.com/playlist?list=PLPTV0NXA_ZSiOpKKlHCyOq9lnp-dLvlms) lecture series to these notes.

## What DeepSeek changed

The skeleton is still the GPT-2 block of [Journey of a token](../00_llm_core/01_journey_of_token.md#part-2-the-processor): normalise, attention, add, normalise, feed-forward, add. Every part inside has been swapped.

| Part of the block | GPT-2 | DeepSeek-V3 | Notes |
|---|---|---|---|
| Normalisation | LayerNorm | RMSNorm | [below](#rmsnorm) |
| Position | learned table, added at the input | RoPE, inside attention | [RoPE](../00_llm_core/positional_encoding/03_rope.md) |
| Attention | multi-head | multi-head latent attention with decoupled RoPE | [MLA](./attention_variants/03_mla.md), [MLA with RoPE](./attention_variants/04_mla_rope.md) |
| Feed-forward | one FFN, GELU | mixture of experts: 1 shared + 256 routed, 8 active, SwiGLU | [MoE](./moe/intro.md), [DeepSeek's MoE](./moe/04_deepseek.md) |
| KV cache per token, per layer | 1,536 numbers | 576 numbers | [KV cache](./02_kv_cache.md) |
| Parameters, total | 124M | 671B | [below](#where-the-671-billion-parameters-are) |
| Parameters used per token | all | 37B (5.5%) | |

<img src="images/deepseek_v3_block.png" alt="Left: one transformer block, repeated L times: RMSNorm, attention, skip connection, RMSNorm, feed-forward network, skip connection. Top right: the feed-forward network is a DeepSeekMoE layer, with shared experts that always run and routed experts chosen by a router with top-K. Bottom right: the attention is multi-head latent attention, with latent vectors for queries and for keys and values, RoPE applied to a separate part of the queries and keys, and the cached pieces hatched." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437), Figure 2.*

## The block

```text
x ─► RMSNorm ─► MLA ─► (+) ─► RMSNorm ─► MoE ─► (+) ─► out
│                       ▲  │                      ▲
└───────────────────────┘  └──────────────────────┘
```

$$
x \leftarrow x + \text{MLA}\big(\text{RMSNorm}(x)\big) \qquad x \leftarrow x + \text{MoE}\big(\text{RMSNorm}(x)\big)
$$

The division of labour is the same as in GPT-2: attention moves information **between** tokens, the feed-forward part works on each token **alone**. What changed is the cost of each:

- **MLA** makes attention cheap to **cache**: one small latent per token instead of a key and a value for every head.
- **MoE** makes the feed-forward part cheap to **run**: 9 of 257 experts per token.

### RMSNorm

The one piece not covered elsewhere. [Layer norm](../00_llm_core/01_journey_of_token.md#layer-normalization) subtracts the mean, divides by the standard deviation, then applies a learned scale and shift. **RMSNorm** keeps only the division and the scale:

$$
\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d} \sum\_{i=1}^{d} x\_i^2 + \epsilon}}
$$

- `γ` is a learned scale with one value per dimension. There is no shift and no mean subtraction.
- It is cheaper, and in practice works as well. Llama, Mistral, and DeepSeek all use it.

The class is on the [MLA with RoPE page](./attention_variants/04_mla_rope.md#code), six lines.

### SwiGLU experts

DeepSeek's experts are not the two-matrix FFN of GPT-2. They use the **SwiGLU** form, with three matrices and a gate:

$$
\text{Expert}(x) = \big(\text{SiLU}(x W\_1) \odot x W\_3\big) \\, W\_2
$$

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUExpert(nn.Module):
    """DeepSeek's expert: three matrices and a SiLU gate."""

    def __init__(self, d_model, hidden):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden, bias=False)    # expand
        self.w3 = nn.Linear(d_model, hidden, bias=False)    # expand again, as a gate
        self.w2 = nn.Linear(hidden, d_model, bias=False)    # contract

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


sum(p.numel() for p in SwiGLUExpert(7168, 2048).parameters())  # 44,040,192: one V3 expert
```

`x W_1` and `x W_3` are two expansions of the same input. One goes through the activation, and they are multiplied element by element before the contraction.

## In code

The block is a composition of classes from the earlier pages:

- `MLA` and `RMSNorm` from [MLA with RoPE](./attention_variants/04_mla_rope.md#code)
- `DeepSeekMoE` from [Code from scratch](./moe/05_code.md#deepseek-style-layer) (which uses plain ReLU experts, to keep that page simple)

```python
class DeepSeekBlock(nn.Module):
    """One block in DeepSeek's layout: RMSNorm, MLA, RMSNorm, MoE, two skip connections."""

    def __init__(self, d_model, num_heads, d_head, d_rope, d_kv, d_q,
                 n_routed, n_shared, top_k, expert_hidden, context_length):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = MLA(d_model, num_heads, d_head, d_rope, d_kv, d_q, context_length)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = DeepSeekMoE(d_model, n_routed, n_shared, top_k, expert_hidden)

    def forward(self, x, cache=None, start_pos=0):
        attn_out, cache = self.attn(self.attn_norm(x), cache, start_pos, absorb=cache is not None)
        x = x + attn_out                    # tokens talk to each other
        x = x + self.ffn(self.ffn_norm(x))  # each token goes to its experts
        return x, cache
```

- The block takes and returns the **cache** of its attention layer: the latent and the RoPE key of every token so far.
- When a cache is passed in, the attention runs in its absorbed form, which never rebuilds keys or values.
- `start_pos` is the position of the first new token. RoPE needs it.

A stack of three small blocks, run in two ways: all 10 tokens at once, and as a prefill of 6 tokens followed by 4 decode steps of one token each.

```python
torch.manual_seed(0)
blocks = nn.ModuleList(
    DeepSeekBlock(d_model=32, num_heads=4, d_head=8, d_rope=4, d_kv=8, d_q=16,
                  n_routed=15, n_shared=1, top_k=3, expert_hidden=32, context_length=64)
    for _ in range(3)
).eval()


def run(x, caches=None, start_pos=0):
    caches = caches or [None] * len(blocks)
    new_caches = []
    for block, cache in zip(blocks, caches):                # one cache per block
        x, cache = block(x, cache, start_pos)
        new_caches.append(cache)
    return x, new_caches


x = torch.randn(1, 10, 32)                                  # 10 tokens
with torch.no_grad():
    full, _ = run(x)                                        # everything in one pass

    out, caches = run(x[:, :6])                             # prefill: 6 tokens
    pieces = [out]
    for t in range(6, 10):                                  # decode: one token at a time
        out, caches = run(x[:, t:t + 1], caches, start_pos=t)
        pieces.append(out)

torch.allclose(full, torch.cat(pieces, dim=1), atol=1e-5)  # True

latent, rope_key = caches[0]
latent.shape, rope_key.shape                               # (1, 10, 8), (1, 10, 4)
```

Same outputs. In the second run each decode step pushed a single token through the stack, and each block kept 12 numbers per token: the 8-dimensional latent and the 4-dimensional RoPE key.

## Where the 671 billion parameters are

The parameter count follows from the published configuration by arithmetic:

```python
d, layers, vocab = 7168, 61, 129_280
N, H, d_R, d_c, d_q = 128, 128, 64, 512, 1536               # attention
n_routed, n_shared, top_k = 256, 1, 8                       # experts
expert_hidden, dense_hidden, dense_layers = 2048, 18_432, 3

mla = d * d_q + d_q * N * (H + d_R) + d * (d_c + d_R) + d_c * N * 2 * H + N * H * d
expert = 3 * d * expert_hidden    # SwiGLU: three matrices
router = n_routed * d
moe = (n_routed + n_shared) * expert + router
dense_ffn = 3 * d * dense_hidden  # the first 3 layers have a plain FFN
embedding = vocab * d             # the output layer has its own matrix

total = (2 * embedding + layers * mla + dense_layers * dense_ffn
         + (layers - dense_layers) * moe)
total                             # 671,025,397,760
```

| Component | Parameters | Share |
|---|---|---|
| Token embedding + output layer | 1.85B | 0.3% |
| Attention: 61 × MLA | 11.41B | 1.7% |
| Plain FFN in the first 3 layers | 1.19B | 0.2% |
| MoE in the other 58 layers | 656.57B | 97.8% |
| **Total** | **671.03B** | |

Almost all of the model is experts. And almost none of them run for a given token:

```python
active_moe = (top_k + n_shared) * expert + router           # 9 experts instead of 257
active = (embedding + layers * mla + dense_layers * dense_ffn
          + (layers - dense_layers) * active_moe)
active                                                      # 36,624,596,992
active / total                                              # 0.0546
```

- **37B of 671B parameters are active per token**, about 5.5%. Every token passes through all of the attention and through 9 of the 257 experts in each layer.
- The three plain FFN layers have a hidden size of 18,432, which is `9 × 2,048`: exactly as wide as the 9 active experts of an MoE layer. Every layer does the same amount of feed-forward work per token.
- Attention is under 2% of the parameters, but it is where the per-request memory goes: the KV cache holds `576 × 61 = 35,136` numbers per token, 70 KB at 16 bits.

**Note:** the count leaves out normalisation weights and the router's balancing bias, which are negligible, and the multi-token prediction module, which is used in training only.

## What these notes leave out

The lecture series covers two more DeepSeek-V3 topics that these notes do not:

| Topic | Lectures | What it is |
|---|---|---|
| Multi-token prediction (MTP) | 23 to 25 | A training objective: besides the next token, the model also predicts the one after it |
| FP8 quantisation | 26 to 28 | Training with 8-bit floating-point numbers for most of the matrix multiplications |

Both concern how the model is **trained**. Neither changes the block on this page.

## From the lectures to these notes

| # | Lecture | Page |
|---|---|---|
| 1, 2 | [Series Introduction](https://www.youtube.com/watch?v=QWNxQIq0hMo), [DeepSeek Basics](https://www.youtube.com/watch?v=WjhDDeZ7DvM) | this page |
| 3 | [Journey of a token through the LLM architecture](https://www.youtube.com/watch?v=rkEYwH4UGa4) | [Journey of a token](../00_llm_core/01_journey_of_token.md) |
| 4 to 8 | Attention, self-attention, causal attention, multi-head attention | [Attention](../00_llm_core/attention/intro.md) |
| 9 | [Key Value Cache from Scratch](https://www.youtube.com/watch?v=IDwTiS4_bKo) | [KV cache](./02_kv_cache.md) |
| 10, 11 | Multi-query and grouped-query attention | [Multi-query attention](./attention_variants/01_mqa.md), [Grouped-query attention](./attention_variants/02_gqa.md) |
| 12, 13 | Multi-head latent attention, theory and code | [Multi-head latent attention](./attention_variants/03_mla.md) |
| 14 to 16 | Integer, binary, sinusoidal, and rotary positional encodings | [Positional encoding](../00_llm_core/positional_encoding/intro.md) |
| 17 | [How DeepSeek exactly implemented Latent Attention](https://www.youtube.com/watch?v=m1x8vA_Tscc) | [MLA with RoPE](./attention_variants/04_mla_rope.md) |
| 18 to 22 | Mixture of experts | [Mixture of Experts](./moe/intro.md) |
| 23 to 28 | Multi-token prediction, quantisation | not covered |
| 29 | [20 minute summary](https://www.youtube.com/watch?v=78zic2E8DRU) | this page |

The notes reorder one thing. The lectures teach latent attention first and positional encodings afterwards. Here the positional encodings sit in [LLM Core](../00_llm_core/intro.md), before the KV cache, so that RoPE is known by the time MLA needs it.

### What the series says makes DeepSeek special

The second lecture names four ingredients. These notes cover the architecture part of the first.

| Ingredient | In the lecture | Here |
|---|---|---|
| Architecture | MLA, MoE, multi-token prediction, quantisation, RoPE | MLA, RoPE, and MoE |
| Training method | reinforcement learning with rule-based rewards, for the R1 reasoning model | not covered |
| GPU-level optimisation | low-level GPU programming (PTX) | not covered |
| Model ecosystem | distilling the large model into small ones | not covered |

**Note:** the overview lectures list RoPE and quantisation among DeepSeek's architecture innovations. RoPE is from the 2021 RoFormer paper and is used by most current models. DeepSeek's own contribution is the [decoupled](./attention_variants/04_mla_rope.md#decoupled-rope) variant that makes it work with MLA. Quantisation in V3 is a training technique, not part of the architecture.

**Note:** the 20-minute summary describes RoPE as "rotate, then add". Nothing is added. RoPE only rotates the queries and keys.

## The DeepSeek line of models

| Date | Model | What it added |
|---|---|---|
| Jan 2024 | [DeepSeek LLM](https://arxiv.org/abs/2401.02954) | Dense 7B and 67B models, already using RoPE |
| Jan 2024 | [DeepSeekMoE](https://arxiv.org/abs/2401.06066) | Fine-grained and shared experts |
| May 2024 | [DeepSeek-V2](https://arxiv.org/abs/2405.04434) | MLA with decoupled RoPE, on top of DeepSeekMoE. 236B parameters, 21B active |
| Dec 2024 | [DeepSeek-V3](https://arxiv.org/abs/2412.19437) | Loss-free load balancing, multi-token prediction, FP8 training. 671B parameters, 37B active |
| Jan 2025 | [DeepSeek-R1](https://arxiv.org/abs/2501.12948) | A reasoning model trained with reinforcement learning, built on V3 |

## Summary

- A DeepSeek-V3 block is `x + MLA(RMSNorm(x))` followed by `x + MoE(RMSNorm(x))`.
- MLA shrinks what attention has to **remember** (576 numbers per token per layer). MoE shrinks what the feed-forward part has to **compute** (9 of 257 experts).
- 97.8% of the 671B parameters are experts. A token uses 37B.
- The block composes directly from the classes on the earlier pages, and decoding with its cache gives the same result as a full pass.
