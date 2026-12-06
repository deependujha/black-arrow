# Multi-head latent attention

**Multi-head latent attention (MLA)** caches one small vector per token, the **latent**, and rebuilds the keys and values of every head from it. No head shares its keys or values with another, and the cache is still close to the size of [multi-query attention](./01_mqa.md)'s.

It was introduced in DeepSeek-V2 (May 2024) and is one of the two main architecture changes in DeepSeek-V3. This page covers the core idea, which the paper calls **low-rank key-value joint compression**. The [next page](./04_mla_rope.md) adds positional encoding and gives the layer as DeepSeek actually uses it.

## The question

[GQA](./02_gqa.md#the-question-gqa-leaves-open) ended with a trade-off that sharing cannot escape:

| | Cache | Quality |
|---|---|---|
| Multi-head | large | best |
| Grouped-query | medium | medium |
| Multi-query | small | worst |

The wish: **a cache as small as MQA's, and quality as good as MHA's.** Stated as two requirements:

1. **Small cache.** In `2 × L × B × S × N × H`, only `2 × N × H` is up for grabs. For DeepSeek that is `2 × 128 × 128 = 32,768` numbers per token per layer.
2. **No sharing.** `K_1, K_2, ..., K_N` must all be different, and so must the values. That is what made multi-head attention good.

They look incompatible: different keys and values for every head means storing all of them.

DeepSeek's way out is a different question. Not "which heads can share?", but:

> What if we do not cache keys and values at all? What if we cache **one** matrix, with **fewer columns** than `N × H`, and compute keys and values from it?

That removes the factor 2 (one matrix, not two) and replaces `N × H` by something smaller.

## The idea

Put a narrow layer between the input and the keys and values:

```text
X (5×8)
  │  · W_DKV (8×4)            down-project (D), shared by keys and values (KV)
  ▼
C (5×4)    ◄── the latent. The ONLY thing that is cached: 4 numbers per token
  │
  ├── · W_UK (4×8) ──►  K (5×8) = [ K1 | K2 | K3 | K4 ]    up-project (U): keys
  └── · W_UV (4×8) ──►  V (5×8) = [ V1 | V2 | V3 | V4 ]    up-project (U): values

Q = X · W_Q (8×8)             queries as before
scores, softmax, mix the values, output projection: as before
```

$$
C = X \\, W\_{DKV} \qquad K = C \\, W\_{UK} \qquad V = C \\, W\_{UV}
$$

| Matrix | Shape | Running example | DeepSeek-V3 |
|---|---|---|---|
| `X` input | `n × d` | 5 × 8 | n × 7168 |
| `W_DKV` down-projection | `d × d_c` | 8 × 4 | 7168 × 512 |
| `C` latent (**cached**) | `n × d_c` | 5 × 4 | n × 512 |
| `W_UK`, `W_UV` up-projections | `d_c × (N·H)` | 4 × 8 | 512 × 16,384 |
| `K`, `V` (never stored) | `n × (N·H)` | 5 × 8 | n × 16,384 |

- `d_c` is the **latent dimension**. It is the only number that decides the cache size.
- Keys and values share one latent, which is why it is a **joint** compression.
- `W_UK` has a different block of columns for every head, so `K_1, ..., K_N` are all different. Nothing is tied.
- The first step is the only change. Once `K` and `V` exist, attention runs exactly as in multi-head attention.

In plain multi-head attention the keys are `K = X · W_K`. MLA replaces `W_K` by the product of two matrices, `W_DKV · W_UK`, with a narrow middle. A matrix built that way is called **low-rank**.

### What is cached

Only `C`. The matrices `W_UK` and `W_UV` are model weights: they are always there and are the same for every token.

| | Cached per token, per layer | Running example | DeepSeek-V3 shape |
|---|---|---|---|
| Multi-head | a key and a value per head: `2 × N × H` | 16 | 32,768 |
| MLA (this page) | one latent: `d_c` | 4 | 512 |

For DeepSeek's shape that is 64 times less.

## Code

```python
import torch
import torch.nn as nn


class LatentAttention(nn.Module):
    """Latent attention without RoPE: keys and values are rebuilt from one cached latent."""

    def __init__(self, d_model, num_heads, d_latent, context_length):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.W_query = nn.Linear(d_model, d_model, bias=False)      # W_Q
        self.W_down_kv = nn.Linear(d_model, d_latent, bias=False)   # W_DKV: compress
        self.W_up_key = nn.Linear(d_latent, d_model, bias=False)    # W_UK:  latent -> all keys
        self.W_up_value = nn.Linear(d_latent, d_model, bias=False)  # W_UV:  latent -> all values
        self.out_proj = nn.Linear(d_model, d_model, bias=False)     # W_O
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def split_heads(self, t):                               # (b, n, N*H) -> (b, N, n, H)
        b, n, _ = t.shape
        return t.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, cache=None):                   # x: (b, n_new, d), only the NEW tokens
        b, n_new, _ = x.shape
        latent = self.W_down_kv(x)                      # (b, n_new, d_c)
        if cache is not None:
            latent = torch.cat([cache, latent], dim=1)  # (b, n_total, d_c): the whole cache
        n_total = latent.shape[1]

        q = self.split_heads(self.W_query(x))           # (b, N, n_new, H)
        k = self.split_heads(self.W_up_key(latent))     # (b, N, n_total, H)  rebuilt, not stored
        v = self.split_heads(self.W_up_value(latent))   # (b, N, n_total, H)  rebuilt, not stored

        scores = q @ k.transpose(2, 3) / self.head_dim ** 0.5
        scores = scores.masked_fill(self.mask[n_total - n_new:n_total, :n_total], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = (weights @ v).transpose(1, 2).contiguous().view(b, n_new, -1)
        return self.out_proj(context), latent
```

Compared with [`CachedMultiHeadAttention`](../02_kv_cache.md#a-cached-attention-layer): the cache is one tensor instead of a `(keys, values)` pair, and `k` and `v` are computed from it on every call.

```python
torch.manual_seed(0)
x = torch.randn(1, 5, 8)                      # the next day is bright
mla = LatentAttention(d_model=8, num_heads=4, d_latent=4, context_length=16)

full, latent = mla(x)                         # all 5 tokens at once
latent.shape, latent.numel()                  # (1, 5, 4), 20    multi-head would cache 80

out, cache = mla(x[:, :4])                    # prefill: 4 tokens
last, cache = mla(x[:, 4:], cache)            # decode: only `bright`
torch.allclose(full[:, 4:], last, atol=1e-6)  # True
```

### The heads are different, but not independent

```python
torch.manual_seed(0)
many = torch.randn(1, 64, 8)                           # 64 random tokens
keys = mla.W_up_key(mla.W_down_kv(many))[0]            # (64, 8): the keys of all 4 heads

per_head = keys.view(64, 4, 2)
torch.allclose(per_head[:, 0], per_head[:, 1])         # False: heads 1 and 2 differ

torch.linalg.matrix_rank(keys)                         # 4
torch.linalg.matrix_rank(many[0] @ torch.randn(8, 8))  # 8, for an ordinary key projection
```

- No two heads have the same keys. This is the difference from MQA and GQA.
- All 8 key dimensions are computed from 4 latent numbers, so the key matrix has **rank 4**, not 8. The heads are different views of the same small summary.

**Note:** the lecture says MLA shares "no content across heads at all" and concludes that performance is therefore preserved. The first half overstates it: in DeepSeek, 16,384 key dimensions are read out of a 512-dimensional latent. Heads are not copies of each other, but they all pass through one bottleneck. That quality holds up is an **empirical result** of the paper ([the tables on the section's first page](./intro.md#what-it-costs-in-quality)), not something the construction guarantees.

## The absorption trick

The class above has a cost that the cache size hides. In every decode step it up-projects the **whole** cache to keys again:

```text
k = W_up_key(latent)        n_total × d_c × (N·H) multiplications, in every step
```

With plain caching that work was done once per token. Here it is repeated for every cached token at every step, and it grows with the context. The fix is a rearrangement that the paper mentions in one sentence: "`W^UK` can be absorbed into `W^Q`, and `W^UV` can be absorbed into `W^O`".

### Scores

Take one head `i`. `W_Q^(i)` is the block of `H` columns of `W_Q` that belongs to this head, and `W_UK^(i)` the matching block of `W_UK`. Then:

$$
Q\_i K\_i^{\top} = \big(X \\, W\_Q^{(i)}\big) \big(C \\, W\_{UK}^{(i)}\big)^{\top} = X \\, \underbrace{W\_Q^{(i)} \\, W\_{UK}^{(i)\top}}\_{A\_i} \\, C^{\top}
$$

Nothing was approximated. The brackets were moved, which is allowed because matrix multiplication is associative.

- `A_i = W_Q^(i) · W_UK^(i)ᵀ` has shape `d × d_c`. Both factors are fixed weights, so `A_i` can be computed once after training.
- `X · A_i` is the **absorbed query**: the query, already multiplied by the key up-projection. It has `d_c` numbers, the same width as the latent.
- The scores are then the absorbed query times the cached latent `Cᵀ`, directly. **The keys are never built.**

For a new token `x`, the two groupings do the same work in a different order:

| | Work on the cached tokens, per head | Grows with context? |
|---|---|---|
| Rebuild the keys: `(x W_Q)(C W_UK)ᵀ` | up-project all `n` latents, then `n` dot products of size `H` | the up-projection does |
| Absorb: `(x A_i) Cᵀ` | `n` dot products of size `d_c` | only the dot products |

### Values

The same move on the other side. The output of the layer is the sum over heads of (attention weights × values × output projection). With `P_i` the weights of head `i` and `W_O^(i)` the block of rows of `W_O` that belongs to head `i`:

$$
\text{out} = \sum\_{i=1}^{N} P\_i \\, V\_i \\, W\_O^{(i)} = \sum\_{i=1}^{N} (P\_i \\, C) \\, \underbrace{W\_{UV}^{(i)} \\, W\_O^{(i)}}\_{B\_i}
$$

- `P_i · C` is a weighted average of **latents**, with `d_c` numbers.
- `B_i = W_UV^(i) · W_O^(i)` has shape `d_c × d` and is again fixed.
- **The values are never built** either.

### One decode step

For a new token `x` (the lecture uses `bright`, arriving after `the next day is`):

```text
1. c_new = x · W_DKV                latent of the new token          (1 × d_c)
2. C ← append c_new                 the updated cache                (n × d_c)
3. q̃_i  = x · A_i                   absorbed query, per head         (1 × d_c)
4. s_i  = q̃_i · Cᵀ / √H             scores against every latent      (1 × n)
5. p_i  = softmax(s_i)              attention weights                (1 × n)
6. m_i  = p_i · C                   weighted average of latents      (1 × d_c)
7. out  = Σ_i  m_i · B_i            output of the layer              (1 × d)
```

The one cache `C` is used twice: for the scores in step 4 and for the mix in step 6. There is no key cache and no value cache.

### In code

Two methods added to `LatentAttention`:

```python
class LatentAttentionAbsorbed(LatentAttention):
    @torch.no_grad()
    def absorb(self):
        """Fold W_UK into W_Q and W_UV into W_O. Done once, after training."""
        N, H = self.num_heads, self.head_dim
        W_Q = self.W_query.weight.T.reshape(-1, N, H)      # (d, N, H)  stored as (out, in)
        W_UK = self.W_up_key.weight.T.reshape(-1, N, H)    # (d_c, N, H)
        W_UV = self.W_up_value.weight.T.reshape(-1, N, H)  # (d_c, N, H)
        W_O = self.out_proj.weight.T.reshape(N, H, -1)     # (N, H, d)
        self.A = torch.einsum("dnh,cnh->ndc", W_Q, W_UK)   # (N, d, d_c): W_Q[i] @ W_UK[i].T
        self.B = torch.einsum("cnh,nhd->ncd", W_UV, W_O)   # (N, d_c, d): W_UV[i] @ W_O[i]

    def forward_absorbed(self, x, cache=None):             # no keys or values built
        b, n_new, _ = x.shape
        latent = self.W_down_kv(x)  # steps 1 and 2
        if cache is not None:
            latent = torch.cat([cache, latent], dim=1)
        n_total = latent.shape[1]
        C = latent.unsqueeze(1)                           # (b, 1, n_total, d_c)

        q_abs = torch.einsum("bsd,ndc->bnsc", x, self.A)  # 3. (b, N, n_new, d_c)
        scores = q_abs @ C.transpose(2, 3) / self.head_dim ** 0.5  # 4. (b, N, n_new, n_total)
        scores = scores.masked_fill(self.mask[n_total - n_new:n_total, :n_total], float("-inf"))
        weights = torch.softmax(scores, dim=-1)             # 5.
        mixed = weights @ C                                 # 6. (b, N, n_new, d_c)
        out = torch.einsum("bnsc,ncd->bsd", mixed, self.B)  # 7. (b, n_new, d)
        return out, latent
```

```python
torch.manual_seed(0)
x = torch.randn(1, 5, 8)
mla = LatentAttentionAbsorbed(d_model=8, num_heads=4, d_latent=4, context_length=16)
mla.absorb()
mla.A.shape, mla.B.shape                                    # (4, 8, 4), (4, 4, 8)

plain, _ = mla(x)                                           # rebuilds keys and values
absorbed, _ = mla.forward_absorbed(x)                       # never builds them
torch.allclose(plain, absorbed, atol=1e-6)                  # True

_, cache = mla.forward_absorbed(x[:, :4])                   # and with the cache
last, cache = mla.forward_absorbed(x[:, 4:], cache)
torch.allclose(plain[:, 4:], last, atol=1e-6)               # True
```

The two forms differ by floating-point rounding only (about `3e-8` here).

**Note:** the lecture presents absorption as the reason "we only need to cache `C`". Caching only `C` works with or without it, as the first class shows: keys and values can always be rebuilt from the latent. Absorption saves **computation**. Two separate ideas:

| Idea | What it saves |
|---|---|
| Low-rank joint compression (the latent) | cache **memory** |
| Absorption | the **compute** to turn the cache back into keys and values at every step |

**Note:** in the lecture's code walk-through the merged matrix `W_Q · W_UKᵀ` (8 × 4) is cut into heads by **rows**, and the new token's input vector is cut in half, one half per head. Heads are slices of the query and key **dimension**, the columns of `W_Q` and `W_UK`. So every head needs its own full `d × d_c` matrix `A_i`, applied to the whole input vector, as in `absorb()` above. With a single head the two versions coincide, and the formula is the lecture's `X · (W_Q W_UKᵀ) · Cᵀ`.

**Note:** `W_O` is the output projection of the attention layer. It maps the merged heads back to the model width. The lecture describes it as producing the logits. Logits come much later, after the feed-forward network, all remaining blocks, and the output layer.

**Note:** storing every `A_i` takes `N × d × d_c` numbers, more than `W_Q` and `W_UK` together. DeepSeek's released code keeps the factors and applies `W_UKᵀ` to the new token's query at run time, which is one small product per step and does not grow with the context.

## Numbers

For a model with DeepSeek-V3's shape (`N = H = 128`, `d_c = 512`, 61 layers, 100,000 tokens, 16-bit):

| | Numbers per token, per layer | Cache |
|---|---|---|
| Multi-head | 32,768 | 399.8 GB |
| MLA, this page (`d_c = 512`) | 512 | 6.2 GB |
| MLA with its RoPE key ([next page](./04_mla_rope.md)) | 576 | 7.0 GB |

**Note:** the lecture quotes a latent dimension of 576, a 57× reduction, and "400 GB to 6 GB". DeepSeek's latent is 512. The 576 already includes the 64-dimensional positional key of the next page. For the version taught in this lecture the reduction is `32,768 / 512 = 64×`, which gives 6.2 GB. With 576 it is 57× and 7.0 GB.

Parameters shrink too. `W_K` and `W_V` (`d × N·H` each) are replaced by one `d × d_c` and two `d_c × N·H` matrices:

```python
d, NH, d_c = 7168, 128 * 128, 512
2 * d * NH                      # 234,881,024   W_K and W_V in multi-head attention
d * d_c + 2 * d_c * NH          #  20,447,232   W_DKV, W_UK, W_UV in MLA
```

## What is still missing

- **Position.** This layer has none. DeepSeek uses [RoPE](../../00_llm_core/positional_encoding/03_rope.md), which rotates queries and keys, and a rotation placed between `W_Q` and `W_UK` blocks the absorption above.
- **Query compression.** DeepSeek also passes the queries through a narrow layer.
- **Normalisation.** DeepSeek normalises the latent before it is cached. (The lecture's code does this too, with a layer norm that its formulas do not show.)

All three are on the [next page](./04_mla_rope.md).

## Summary

- MLA caches one latent per token, `C = X · W_DKV`, of width `d_c`. Keys and values of all heads are `C · W_UK` and `C · W_UV`.
- Cache per token and layer: `d_c`, against `2 × N × H`. For DeepSeek, 512 against 32,768.
- Heads are not tied: every head has its own slice of `W_UK` and `W_UV`. They do all read from the same low-rank latent.
- Absorption: `W_UK` is merged into the query side and `W_UV` into the output side, so a decode step works directly on the cached latents and never builds keys or values. It changes the cost, not the result.
