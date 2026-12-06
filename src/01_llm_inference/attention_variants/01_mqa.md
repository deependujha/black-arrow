# Multi-query attention

**Multi-query attention (MQA)** keeps the `N` query heads of [multi-head attention](../../00_llm_core/attention/04_multi_head_attention.md) and gives all of them **one** shared key head and **one** shared value head.

The name says it: many queries, a single set of keys and values. It is the simplest possible answer to the KV cache memory problem, and it comes from a 2019 paper by Noam Shazeer.

## Why the cache grows with the number of heads

In multi-head attention every head has its own slice of `W_K` and `W_V`, so every head produces its own keys and values. With the [running example](./intro.md#one-running-example) (`d = 8`, `N = 4`, `H = 2`):

```text
X (5×8)
  │  · W_K (8×8)
  ▼
K (5×8)  =  [ K1 | K2 | K3 | K4 ]        four different 5×2 blocks, one per head
V (5×8)  =  [ V1 | V2 | V3 | V4 ]        the same for the values
```

Head `i` computes its scores from `Q_i` and `K_i`, and mixes `V_i`. All four `K_i` and all four `V_i` are needed again at the next decode step, so all of them are cached. That is the factor `N` in the [cache size](./intro.md#the-one-factor-that-can-change): `2 × N × H = 16` numbers per token.

## The idea

MQA asks: what if every head used the **same** keys and the **same** values?

```text
Multi-head                       Multi-query

Q = [ Q1 | Q2 | Q3 | Q4 ]        Q = [ Q1 | Q2 | Q3 | Q4 ]    still 4 query heads
K = [ K1 | K2 | K3 | K4 ]        K = [ K ]                    1 key head
V = [ V1 | V2 | V3 | V4 ]        V = [ V ]                    1 value head

cache per token: 2 × 4 × 2 = 16  cache per token: 2 × 2 = 4
```

In formulas, with `M` the [causal mask](../../00_llm_core/attention/03_causal_attention.md):

$$
\text{head}\_i = \text{softmax}\left(\frac{Q\_i K^{\top}}{\sqrt{H}} + M\right) V \qquad Q\_i = X W\_Q^{(i)} \qquad K = X W\_K \qquad V = X W\_V
$$

Only `Q` carries the head index `i`. `K` and `V` have none.

| | Multi-head | Multi-query |
|---|---|---|
| `W_Q` | `d × (N·H)` | `d × (N·H)` |
| `W_K`, `W_V` | `d × (N·H)` each | `d × H` each |
| Queries per token | `N` vectors of size `H` | `N` vectors of size `H` |
| Keys, values per token | `N` of each | **1** of each |
| Score matrices | `N` | `N` |
| Cache per token, per layer | `2 × N × H` | `2 × H` |

The head count drops out of the cache size completely. The cache is `N` times smaller.

**Note:** the lecture draws MQA as taking head 1's slice of `W_K` and **copying** it into heads 2, 3, and 4. The result is the same, but nothing is copied in a real implementation. There is one key projection of width `H`, and the single key is **broadcast** to all query heads. So `W_K` and `W_V` also get smaller, which the lecture does not mention.

## Code

The [`MultiHeadAttention`](../../00_llm_core/attention/04_multi_head_attention.md#code) class with two changes: `W_key` and `W_value` produce one head, and that head is broadcast.

```python
import torch
import torch.nn as nn


class MultiQueryAttention(nn.Module):
    """Causal attention with N query heads and ONE key head and ONE value head."""

    def __init__(self, d_model, num_heads, context_length):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.W_query = nn.Linear(d_model, d_model, bias=False)        # N heads:  d -> N * H
        self.W_key = nn.Linear(d_model, self.head_dim, bias=False)    # 1 head:   d -> H
        self.W_value = nn.Linear(d_model, self.head_dim, bias=False)  # 1 head:   d -> H
        self.out_proj = nn.Linear(d_model, d_model)
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x):                                               # x: (b, n, d)
        b, n, _ = x.shape
        q = self.W_query(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)  # (b, N, n, H)
        k = self.W_key(x).unsqueeze(1)                                 # (b, 1, n, H)
        v = self.W_value(x).unsqueeze(1)                               # (b, 1, n, H)

        scores = q @ k.transpose(2, 3) / self.head_dim ** 0.5          # (b, N, n, n): k broadcasts
        scores = scores.masked_fill(self.mask[:n, :n], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = weights @ v                                          # (b, N, n, H): v broadcasts
        context = context.transpose(1, 2).contiguous().view(b, n, -1)  # (b, n, d)
        return self.out_proj(context)
```

- **`unsqueeze(1)`** adds a head dimension of size 1. In `q @ k.transpose(2, 3)` PyTorch stretches it to `N` without copying anything.
- Everything after the scores is unchanged: mask, scale by `√H`, softmax, mix the values, merge the heads, output projection.

```python
torch.manual_seed(0)
x = torch.randn(1, 5, 8)                    # the next day is bright
mqa = MultiQueryAttention(d_model=8, num_heads=4, context_length=16)

mqa(x).shape                                # torch.Size([1, 5, 8])
mqa.W_query.weight.shape                    # torch.Size([8, 8])   4 heads of 2
mqa.W_key.weight.shape                      # torch.Size([2, 8])   1 head of 2
sum(p.numel() for p in mqa.parameters())    # 168, against 264 for multi-head attention
```

`nn.Linear` stores its weight as `(out, in)`, so `[2, 8]` is the `8 × 2` matrix `W_K` of the table above.

## The heads are still different

All heads read the same keys. They are not the same head, because each has its own **query**. Four heads, one set of keys, four attention patterns:

```python
torch.manual_seed(2)
mqa = MultiQueryAttention(d_model=8, num_heads=4, context_length=16)
nn.init.normal_(mqa.W_query.weight)  # larger random weights, so that the patterns are visible
nn.init.normal_(mqa.W_key.weight)

torch.manual_seed(0)
x = torch.randn(1, 5, 8)
q = mqa.W_query(x).view(1, 5, 4, 2).transpose(1, 2)  # (1, 4, 5, 2)   a query per head
k = mqa.W_key(x).unsqueeze(1)                        # (1, 1, 5, 2)   ONE key per token
scores = (q @ k.transpose(2, 3) / 2 ** 0.5).masked_fill(mqa.mask[:5, :5], float("-inf"))
weights = torch.softmax(scores, dim=-1)              # (1, 4, 5, 5)

weights[0, :, -1]                                    # the row of `bright`, in each head
```

```text
             the   next    day     is  bright
head 1     [ 0.19   0.19   0.05   0.15   0.42 ]
head 2     [ 0.02   0.02   0.91   0.04   0.00 ]
head 3     [ 0.04   0.03   0.00   0.02   0.91 ]
head 4     [ 0.18   0.22   0.35   0.23   0.02 ]
```

Head 2 looks at `day`, head 3 at `bright` itself, heads 1 and 4 spread out. So what exactly is lost?

- **One key space.** A head can only ask about what the single 2-dimensional key of a token exposes. In multi-head attention each head has its own key projection, so one head can match on grammar and another on topic. Here all heads match against the same description of each token.
- **One value space.** Whatever a head attends to, it receives the same value vector as every other head. Two heads that look at the same token get the same information.

The heads can still look in different places. They cannot look for different **kinds** of things, and they cannot bring back different information from the same place.

**Note:** the lecture says the attention scores of different heads "won't be that different because K and V are the same". Values never enter the scores, and as the output above shows, the patterns can differ as much as the queries want. The restriction is the shared key space and the shared value read-out.

## What is saved

**Cache memory.** `N` times less. For a model with DeepSeek-V3's shape that is 128 times: 400 GB becomes 3.1 GB at 100,000 tokens.

**Decode speed.** This was the paper's motivation. Each decode step has to load every cached key and value from memory, and [decode is limited by memory bandwidth](../01_terminologies.md#decode). A cache that is `N` times smaller is `N` times less to load. Shazeer measured the decoder of a translation model:

| | Multi-head | Multi-query |
|---|---|---|
| Decoder time per token | 46 µs | 3.8 µs |
| BLEU (WMT14 EN-DE, test, greedy / beam 4) | 27.7 / 28.4 | 27.5 / 28.5 |

**Parameters.** `W_K` and `W_V` shrink from `d × N·H` to `d × H`. The paper spends the saved parameters on a wider feed-forward layer, to compare models of equal size.

## What it costs

Sharing takes away part of what multi-head attention was for: letting each head [capture a different relationship](../../00_llm_core/attention/04_multi_head_attention.md#why-one-head-is-not-enough). The lecture's example is the same as on that page:

```text
The artist painted the portrait of a woman with a brush
```

Two readings (the artist holds the brush, or the woman does) need two different attention patterns **and** two different pieces of information pulled in. MQA still allows the first and restricts the second.

How much this hurts depends on the model and the benchmark:

| Source | Setup | Multi-head | Multi-query |
|---|---|---|---|
| [Shazeer, 2019](https://arxiv.org/abs/1911.02150) | translation, 211M parameters, BLEU | 27.7 | 27.5 |
| [Shazeer, 2019](https://arxiv.org/abs/1911.02150) | language modelling, perplexity (lower is better) | 29.9 | 30.2 |
| [DeepSeek-V2, 2024](https://arxiv.org/abs/2405.04434) | 7B LLM, MMLU accuracy | 45.2 | 37.9 |

**Note:** the lecture calls the loss "significant" and "severe" and says MQA "defeats the purpose of multi-head attention", without showing a measurement. The evidence is mixed: nearly free in the original paper's small models, clearly costly in DeepSeek's 7B ablation on hard benchmarks. Larger models have more heads, so removing all but one key/value head cuts more.

## In real models

- **Falcon-7B** uses it: 71 query heads, one key/value head (`multi_query: true` in its configuration).
- **PaLM** uses it.
- Most models that followed moved to [grouped-query attention](./02_gqa.md), which gives up a little of the saving to get most of the quality back.

**Note:** the lecture's demo compares GPT-2 medium with "a Falcon 1 billion parameter model which uses multi-query attention". The Falcon checkpoint of that size, `falcon-rw-1b`, has `multi_query: false`: it is ordinary multi-head attention. The Falcon model with multi-query attention is Falcon-7B. Read `config.json` to check what a model does.

**Note:** the same demo times one forward pass of each model (1.62 s against 0.64 s) as evidence that MQA is faster. The two models differ in everything, and one short pass does not exercise the KV cache at all. The controlled measurement is the table from Shazeer's paper above.

## Summary

- MQA: `N` query heads, 1 key head, 1 value head. The key and value are broadcast to all query heads.
- The cache per token and layer drops from `2 × N × H` to `2 × H`. Decode gets faster because there is less to load.
- Heads still attend to different tokens, since their queries differ. They share one key space and one value space.
- That sharing costs quality, more so in large models. [Grouped-query attention](./02_gqa.md) is the middle ground.
