# Grouped-query attention

**Grouped-query attention (GQA)** sits between [multi-head](../../00_llm_core/attention/04_multi_head_attention.md) and [multi-query](./01_mqa.md) attention. The `N` query heads are divided into `G` groups, and each group shares one key head and one value head.

- `G = N`: every head has its own keys and values. That is multi-head attention.
- `G = 1`: all heads share one. That is multi-query attention.
- Anything in between trades cache size against quality.

It is what most open models use today, including Llama 3 and Mistral.

<img src="images/mha_gqa_mqa_overview.png" alt="Three diagrams with 8 query heads each. Multi-head: 8 keys and 8 values, one per query head. Grouped-query: 4 keys and 4 values, each shared by 2 query heads. Multi-query: 1 key and 1 value shared by all 8 query heads." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245), Figure 2.*

## The idea

Multi-query attention shrinks the cache `N` times but ties every head to the same keys and values. The lecture's framing of GQA: do not be as extreme. Let **groups** of heads share, and keep the groups different from each other.

With the [running example](./intro.md#one-running-example) (`N = 4` heads, `H = 2`) and `G = 2` groups:

```text
query heads      Q1    Q2    Q3    Q4
                  \    /      \    /
key heads          K1          K2        heads 1, 2 share K1; heads 3, 4 share K2
value heads        V1          V2        the same for the values

cache per token: 2 × G × H = 2 × 2 × 2 = 8
```

Query head `i` uses key/value head `g(i)`, the index of its group (counting heads from 0):

$$
\text{head}\_i = \text{softmax}\left(\frac{Q\_i K\_{g(i)}^{\top}}{\sqrt{H}} + M\right) V\_{g(i)} \qquad g(i) = \left\lfloor \frac{i}{N / G} \right\rfloor
$$

| | Multi-head | Grouped-query | Multi-query |
|---|---|---|---|
| Query heads | `N` | `N` | `N` |
| Key/value heads | `N` | `G` | 1 |
| `W_K`, `W_V` | `d × (N·H)` | `d × (G·H)` | `d × H` |
| Cache per token, per layer | `2 × N × H` | `2 × G × H` | `2 × H` |
| Cache relative to multi-head | 1 | `G / N` | `1 / N` |

Why this is better than MQA, in the lecture's terms: take two heads in **different** groups. In MQA they read the same keys and values. In GQA they read different ones, so they can capture different things. Two heads in the **same** group are tied exactly as in MQA. GQA is "MQA for some pairs of heads, MHA for the others".

## Code

One class covers all three designs. It also carries the KV cache, because the cache is the point: it stores the `G` key/value heads, never the `N` expanded ones.

```python
import torch
import torch.nn as nn


class GroupedQueryAttention(nn.Module):
    """Causal attention with N query heads and G key/value heads. G must divide N.

    G = N is multi-head attention, G = 1 is multi-query attention.
    """

    def __init__(self, d_model, num_heads, num_kv_heads, context_length):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"
        self.num_heads = num_heads                   # N
        self.num_kv_heads = num_kv_heads             # G
        self.group_size = num_heads // num_kv_heads  # query heads per key/value head
        self.head_dim = d_model // num_heads         # H
        self.W_query = nn.Linear(d_model, num_heads * self.head_dim, bias=False)     # N heads
        self.W_key = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)    # G heads
        self.W_value = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)  # G heads
        self.out_proj = nn.Linear(d_model, d_model)
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x, cache=None):  # x: (b, n_new, d), only the NEW tokens
        b, n_new, _ = x.shape
        H = self.head_dim
        q = self.W_query(x).view(b, n_new, self.num_heads, H).transpose(1, 2)     # (b, N, n_new, H)
        k = self.W_key(x).view(b, n_new, self.num_kv_heads, H).transpose(1, 2)    # (b, G, n_new, H)
        v = self.W_value(x).view(b, n_new, self.num_kv_heads, H).transpose(1, 2)  # (b, G, n_new, H)

        if cache is not None:                    # the cache holds G heads, not N
            k = torch.cat([cache[0], k], dim=2)  # (b, G, n_total, H)
            v = torch.cat([cache[1], v], dim=2)
        n_total = k.shape[2]

        k_all = k.repeat_interleave(self.group_size, dim=1)     # (b, N, n_total, H)
        v_all = v.repeat_interleave(self.group_size, dim=1)

        scores = q @ k_all.transpose(2, 3) / H ** 0.5           # (b, N, n_new, n_total)
        scores = scores.masked_fill(self.mask[n_total - n_new:n_total, :n_total], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = (weights @ v_all).transpose(1, 2).contiguous().view(b, n_new, -1)
        return self.out_proj(context), (k, v)  # the cache keeps the G-head tensors
```

- **`repeat_interleave(group_size, dim=1)`** turns `[K1, K2]` into `[K1, K1, K2, K2]`, so that query head `i` lines up with its group's key head. The copies exist only for the duration of the forward pass.
- **The returned cache is `(k, v)` before that expansion**: `G` heads.
- The cache handling (`x` holds only the new tokens, the mask is cropped to their rows) is the same as in [`CachedMultiHeadAttention`](../02_kv_cache.md#a-cached-attention-layer).

### Three checks

**1. GQA is multi-head attention with tied heads.** Build a multi-head layer (`G = N`), copy each of GQA's key/value heads into both heads of its group, and compare:

```python
torch.manual_seed(0)
x = torch.randn(1, 5, 8)                                    # the next day is bright
gqa = GroupedQueryAttention(d_model=8, num_heads=4, num_kv_heads=2, context_length=16)
mha = GroupedQueryAttention(d_model=8, num_heads=4, num_kv_heads=4, context_length=16)


def repeat_heads(weight, group_size, head_dim):
    """(G*H, d) -> (N*H, d): every key/value head copied `group_size` times."""
    d = weight.shape[1]
    return weight.view(-1, head_dim, d).repeat_interleave(group_size, dim=0).reshape(-1, d)


with torch.no_grad():
    mha.W_query.weight.copy_(gqa.W_query.weight)
    mha.W_key.weight.copy_(repeat_heads(gqa.W_key.weight, group_size=2, head_dim=2))
    mha.W_value.weight.copy_(repeat_heads(gqa.W_value.weight, group_size=2, head_dim=2))
    mha.out_proj.load_state_dict(gqa.out_proj.state_dict())

out_gqa, (k_gqa, v_gqa) = gqa(x)
out_mha, (k_mha, v_mha) = mha(x)
torch.allclose(out_gqa, out_mha, atol=1e-6)                 # True
```

This is the lecture's picture of "duplicating the parameters of head 1 into head 2", made exact. The two layers compute the same function. GQA just does not store the duplicates.

**2. What the cache holds.**

```python
k_mha.shape, k_mha.numel() + v_mha.numel()  # (1, 4, 5, 2), 80    4 key heads, 4 value heads
k_gqa.shape, k_gqa.numel() + v_gqa.numel()  # (1, 2, 5, 2), 40    2 and 2

torch.equal(k_mha[0, 0], k_mha[0, 1])       # True:  heads 1 and 2 hold identical keys
torch.equal(k_mha[0, 1], k_mha[0, 2])       # False: heads 2 and 3 are in different groups
```

The tied multi-head layer caches 80 numbers for 5 tokens, half of them duplicates. GQA caches the 40 that carry information. With `num_kv_heads=1` the same class caches 20.

**3. Decoding with the cache gives the same result as a full pass.**

```python
full, _ = gqa(x)                                # all 5 tokens at once
out, cache = gqa(x[:, :4])                      # prefill: 4 tokens
last, cache = gqa(x[:, 4:], cache)              # decode: only `bright`

torch.allclose(full[:, 4:], last, atol=1e-6)    # True
cache[0].shape                                  # torch.Size([1, 2, 5, 2])   (b, G, n, H)
```

## Cache size

In the [cache formula](./intro.md#the-one-factor-that-can-change), `N` is replaced by `G`:

$$
\text{cache size} = 2 \times L \times B \times S \times G \times H \times \text{bytes per number}
$$

For a model with DeepSeek-V3's shape (`N = 128` heads, 61 layers, 100,000 tokens, 16-bit):

| Design | Key/value heads | Cache | Smaller than MHA by |
|---|---|---|---|
| Multi-head | 128 | 399.8 GB | |
| Grouped-query, `G = 8` | 8 | 25.0 GB | 16× |
| Multi-query | 1 | 3.1 GB | 128× |

GQA's cache is `G` times larger than MQA's. That is its price.

## Quality

GQA lands between the other two, and usually close to multi-head attention:

| Source | Setup | Multi-head | GQA, 8 groups | Multi-query |
|---|---|---|---|---|
| [GQA paper](https://arxiv.org/abs/2305.13245) | T5-XXL, average over 7 tasks | 47.2 | 47.1 | 46.6 |
| [GQA paper](https://arxiv.org/abs/2305.13245) | T5-XXL, inference time per sample | 1.51 s | 0.28 s | 0.24 s |
| [DeepSeek-V2](https://arxiv.org/abs/2405.04434) | 7B LLM, MMLU | 45.2 | 41.2 | 37.9 |

In the GQA paper's experiment GQA keeps almost all of the quality at almost all of the speed-up. In DeepSeek's ablation the gap to multi-head attention is larger. That gap is the opening for [latent attention](./03_mla.md).

**Note:** the lecture ranks the three by "diversity" with a 16-head sketch and says it "clearly proves that GQA is better than MQA". The sketch shows which pairs of heads are allowed to differ. The numbers above are the evidence.

### Converting an existing model

The GQA paper's second contribution: a multi-head checkpoint can be converted. Each group's key head is the **average** of the original key heads in that group (the same for values), and the model is then trained a little more ("uptraining", about 5% of the original pre-training compute) to adapt.

```python
def mean_pool_heads(weight, group_size, head_dim):
    """(N*H, d) -> (G*H, d): average the key (or value) heads of each group."""
    d = weight.shape[1]
    return weight.view(-1, group_size, head_dim, d).mean(dim=1).reshape(-1, d)


mean_pool_heads(mha.W_key.weight, group_size=2, head_dim=2).shape  # torch.Size([4, 8])
```

## In real models

| Model | Query heads `N` | Key/value heads `G` | Design |
|---|---|---|---|
| GPT-2 small | 12 | 12 | multi-head |
| Llama 2 7B | 32 | 32 | multi-head |
| Llama 2 70B | 64 | 8 | GQA |
| Mistral 7B | 32 | 8 | GQA |
| Llama 3 8B | 32 | 8 | GQA |
| Llama 3 70B | 64 | 8 | GQA |
| Gemma 2 9B | 16 | 8 | GQA |
| Qwen2.5-7B | 28 | 4 | GQA |
| Falcon-40B | 128 | 8 | GQA |
| Falcon-7B | 71 | 1 | multi-query |

The numbers are read from each model's `config.json`. In most of them the fields are `num_attention_heads` and `num_key_value_heads`.

For Llama 3 8B (32 layers, `H = 128`), one token leaves `2 × 8 × 128 × 32 = 65,536` numbers in the cache: 131 KB at 16 bits. A full 8,192-token context is 1.07 GB. With plain multi-head attention it would be 4.29 GB.

**Note:** the lecture loads Llama 3 8B, plots the keys of all 32 heads as heat maps, sees that they are identical inside each group of 4, and calls this "proof" that Llama 3 uses GQA. Llama 3 does use GQA, but the model does not hold 32 key heads with duplicates. It has 8, and the forward pass repeats each one 4 times (the `repeat_interleave` step above). A 32-panel plot can only be drawn **after** that repeat, so the panels match by construction. The direct evidence is the configuration, or the shape of the key projection: 4096 → 1024, not 4096 → 4096.

## The question GQA leaves open

| | Multi-head | Grouped-query | Multi-query |
|---|---|---|---|
| Cache | largest | in between | smallest |
| Quality | best | in between | worst |

Every point on this line trades one for the other. The lecture's "golden question": can the cache be as small as MQA's **and** the quality as good as MHA's?

With sharing, no. Sharing means some heads see identical keys and values, and that is exactly what costs quality. DeepSeek's answer is to stop sharing and **compress** instead: [multi-head latent attention](./03_mla.md).

## Summary

- GQA: `N` query heads, `G` key/value heads, each serving `N / G` query heads.
- It contains multi-head attention (`G = N`) and multi-query attention (`G = 1`) as special cases.
- Cache per token and layer: `2 × G × H`. The cache stores the `G` heads, and they are repeated only while the scores are computed.
- It is equivalent to multi-head attention whose key/value heads are tied inside each group.
- Quality is usually close to multi-head attention, which is why it became the default in open models.
