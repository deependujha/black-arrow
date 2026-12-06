# MLA with RoPE

The [previous page](./03_mla.md) built multi-head latent attention without any positional information. DeepSeek uses [RoPE](../../00_llm_core/positional_encoding/03_rope.md) for position, and RoPE does not combine with MLA as it stands. The fix is called **decoupled RoPE**.

This page is the attention layer exactly as DeepSeek-V2 and DeepSeek-V3 use it. The V3 paper presents only this version.

## Why plain RoPE breaks MLA

MLA's efficiency rests on the [absorption trick](./03_mla.md#the-absorption-trick): for head `i`, the query projection and the key up-projection sit next to each other and merge into one fixed matrix.

$$
Q\_i K\_i^{\top} = X \\, \underbrace{W\_Q^{(i)} \\, W\_{UK}^{(i)\top}}\_{A\_i \text{ (fixed)}} \\, C^{\top}
$$

RoPE rotates every query and key by its position before the dot product. Apply it to MLA's keys and look at the score between a query at position `t` and a key at position `j`:

$$
\big(x\_t W\_Q^{(i)} R\_t^{\top}\big) \big(c\_j W\_{UK}^{(i)} R\_j^{\top}\big)^{\top} = x\_t \\, W\_Q^{(i)} \\, \underbrace{R\_t^{\top} R\_j}\_{R\_{j-t}} \\, W\_{UK}^{(i)\top} \\, c\_j^{\top}
$$

A rotation now sits **between** `W_Q` and `W_UKᵀ`.

- It is not fixed. It depends on the offset `j − t`, so it is different for every pair of tokens.
- It cannot be moved out of the way, because matrix multiplication does not commute: `R · W_UKᵀ ≠ W_UKᵀ · R`.
- So there is no single matrix `A_i` any more.

Without absorption there are two options, and both give up what MLA was for:

| Option | Cost |
|---|---|
| Rebuild and rotate the keys of **all** cached tokens at every step | compute that grows with the context |
| Cache the full rotated keys | `N × H` numbers per token again: the compression is gone |

The DeepSeek-V2 paper says the same: with RoPE on the keys, "`W^UK` cannot be absorbed into `W^Q` any more during inference, since a RoPE matrix related to the currently generating token will lie between `W^Q` and `W^UK` and matrix multiplication does not obey a commutative law. As a result, we must recompute the keys for all the prefix tokens during inference".

**Note:** the lecture's explanation stops at "the RoPE function lies in the middle and is position dependent". The precise obstacle is that the rotation does not commute with `W_UKᵀ`. If it could be moved past `W_UKᵀ`, it could be applied to the latent once and cached with it. It cannot, so it stays stuck between the two matrices that need to merge.

## Decoupled RoPE

The two goals:

1. keep the absorption trick
2. use RoPE

DeepSeek's solution is to stop asking one vector to do both. Every query and every key is made of **two parts**:

| Part | Width per head | Position? | Built how |
|---|---|---|---|
| **Content** part (`C`) | `H` | none | exactly as in MLA, from the latent. Absorption works |
| **RoPE** part (`R`) | `d_R` | rotated by RoPE | a separate small projection |

The two parts are concatenated:

$$
q\_{t,i} = [\\, q^{C}\_{t,i} \\; ; \\; q^{R}\_{t,i} \\,] \qquad k\_{j,i} = [\\, k^{C}\_{j,i} \\; ; \\; k^{R}\_{j} \\,]
$$

The dot product of two concatenated vectors is the sum of the dot products of their parts. So the score splits into two terms that never mix:

$$
q\_{t,i} \cdot k\_{j,i} = \underbrace{q^{C}\_{t,i} \cdot k^{C}\_{j,i}}\_{\text{content: absorption works}} + \underbrace{q^{R}\_{t,i} \cdot k^{R}\_{j}}\_{\text{position: RoPE, small}}
$$

- The first term is the MLA of the previous page, untouched. No rotation, so `W_UK` can still be absorbed.
- The second term carries all the positional information. It cannot be absorbed, and that is accepted: the vectors are small (`d_R = 64` in DeepSeek, against `H = 128`).

"Decoupled" means that position has been separated from the latent attention path. The lecture's words: "we retain the old magic of MLA on `Q_C` and `K_C`".

One more choice keeps the cache small: **the RoPE key `k^R` has no head index.** It is one vector per token, shared by all heads. The RoPE queries `q^R` are per head. In the paper's words, "additional multi-head queries and a shared key".

## The full layer

<img src="images/deepseek_v3_block_mla_moe.png" alt="Left: a transformer block with RMSNorm, attention, RMSNorm, feed-forward network and two skip connections. Bottom right: multi-head latent attention. The input hidden h_t is projected to a latent c_t^Q for queries and a latent c_t^KV for keys and values. The query latent gives content queries q^C and, after RoPE, rotary queries q^R, which are concatenated. The key-value latent gives content keys k^C and values v^C. A separate rotary key k^R comes from the input through RoPE and is concatenated to the content keys. The latent c_t^KV and the key k^R are hatched, meaning cached during inference. Top right: the DeepSeekMoE feed-forward layer with shared and routed experts." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437), Figure 2. The lower right panel is this page. The upper right panel is [DeepSeek's MoE](../moe/04_deepseek.md).*

For token `t` with input `x_t`, and head `i`:

$$
\begin{aligned}
c^{Q}\_t &= x\_t \\, W\_{DQ} & &\text{query latent} \\\\
q^{C}\_{t,i} &= c^{Q}\_t \\, W\_{UQ}^{(i)} & &\text{content query} \\\\
q^{R}\_{t,i} &= \text{RoPE}\_t\big(c^{Q}\_t \\, W\_{QR}^{(i)}\big) & &\text{RoPE query} \\\\
c^{KV}\_t &= x\_t \\, W\_{DKV} & &\text{key-value latent (cached)} \\\\
k^{C}\_{t,i} &= c^{KV}\_t \\, W\_{UK}^{(i)} & &\text{content key} \\\\
v\_{t,i} &= c^{KV}\_t \\, W\_{UV}^{(i)} & &\text{value} \\\\
k^{R}\_t &= \text{RoPE}\_t\big(x\_t \\, W\_{KR}\big) & &\text{RoPE key, one for all heads (cached)}
\end{aligned}
$$

Then attention per head, and the output projection:

$$
o\_{t,i} = \sum\_{j \le t} \text{softmax}\_j\left(\frac{q^{C}\_{t,i} \cdot k^{C}\_{j,i} + q^{R}\_{t,i} \cdot k^{R}\_{j}}{\sqrt{H + d\_R}}\right) v\_{j,i} \qquad u\_t = [\\, o\_{t,1} \\; ; \\; \dots \\; ; \\; o\_{t,N} \\,] \\, W\_O
$$

These are equations 37 to 47 of the DeepSeek-V2 paper (1 to 11 in the V3 paper), in row-vector form.

- The scale is `√(H + d_R)` because that is the width of the concatenated query and key of one head.
- The sum runs over `j ≤ t`: the usual causal mask.
- Values have no RoPE part. As in ordinary RoPE, only queries and keys carry position.

### The eight matrices

| Matrix | Maps | Shape | Toy | DeepSeek-V3 |
|---|---|---|---|---|
| `W_DQ` | input → query latent | `d × d_q` | 8 × 4 | 7168 × 1536 |
| `W_UQ` | query latent → content queries | `d_q × N·H` | 4 × 8 | 1536 × 16,384 |
| `W_QR` | query latent → RoPE queries | `d_q × N·d_R` | 4 × 8 | 1536 × 8,192 |
| `W_DKV` | input → key-value latent | `d × d_c` | 8 × 4 | 7168 × 512 |
| `W_UK` | key-value latent → content keys | `d_c × N·H` | 4 × 8 | 512 × 16,384 |
| `W_UV` | key-value latent → values | `d_c × N·H` | 4 × 8 | 512 × 16,384 |
| `W_KR` | input → RoPE key | `d × d_R` | 8 × 2 | 7168 × 64 |
| `W_O` | merged heads → output | `N·H × d` | 8 × 8 | 16,384 × 7168 |

Toy: `d = 8`, `N = 4`, `H = 2`, `d_R = 2`, `d_c = 4`, `d_q = 4`. DeepSeek-V3: `d = 7168`, `N = 128`, `H = 128`, `d_R = 64`, `d_c = 512`, `d_q = 1536`. DeepSeek-V2 has the same attention sizes with `d = 5120`.

Three details that are easy to miss:

- **`W_KR` reads the input `x`, not the latent.** Its output is `d_R` wide with no factor `N`: it is the shared key.
- **`W_QR` reads the query latent**, and its output is `N × d_R` wide: every head gets its own RoPE query.
- **The queries are compressed too** (`W_DQ` then `W_UQ`), which the previous page did not have. This does nothing for the KV cache, since queries are never cached. The paper's stated reason is "to reduce the activation memory during training".

### Shapes for the running example

All 5 tokens at once:

```text
x (5×8)
 │
 ├─ · W_DQ (8×4) ─► c_q (5×4)
 │                   ├─ · W_UQ (4×8) ──────────► q_c (5×8)   4 heads × 2
 │                   └─ · W_QR (4×8) ─► RoPE ──► q_r (5×8)   4 heads × 2
 │
 ├─ · W_DKV (8×4) ─► c_kv (5×4)                              CACHED
 │                   ├─ · W_UK (4×8) ──────────► k_c (5×8)   4 heads × 2
 │                   └─ · W_UV (4×8) ──────────► v   (5×8)   4 heads × 2
 │
 └─ · W_KR (8×2) ─► RoPE ──────────────────────► k_r (5×2)   CACHED, all heads

for each head i:
    scores  = ( q_c[i] · k_c[i]ᵀ  +  q_r[i] · k_rᵀ ) / √(2 + 2)       (5×5)
    weights = softmax(scores + mask)                                  (5×5)
    o[i]    = weights · v[i]                                          (5×2)

output = [ o[1] | o[2] | o[3] | o[4] ] · W_O (8×8)                    (5×8)
```

Cached per token: `d_c + d_R = 4 + 2 = 6` numbers. Multi-head attention would cache 16.

## Code

`apply_rope` is the function from the [RoPE page](../../00_llm_core/positional_encoding/03_rope.md#code), repeated here so that the code runs on its own.

```python
import torch
import torch.nn as nn


def apply_rope(x, positions, base=10000.0):
    """Rotate each pair of x's last dimension by position * theta_i. x: (..., n, d)."""
    i = torch.arange(x.shape[-1] // 2, dtype=torch.float32, device=x.device)
    angles = positions[:, None].float() * base ** (-2 * i / x.shape[-1])       # (n, d/2)
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
```

DeepSeek applies an RMSNorm to both latents before they are used. The paper mentions it in one line ("additional RMS Norm layers after the compressed latent vectors"), and the released code has it.

```python
class MLA(nn.Module):
    """Multi-head latent attention with decoupled RoPE (DeepSeek-V2 and V3).

    d_model    d      model width
    num_heads  N      attention heads
    d_head     H      content dimensions of a query, key, value, per head
    d_rope     d_R    RoPE dimensions of a query and key, per head
    d_kv       d_c    width of the cached key-value latent
    d_q        d_q    width of the query latent
    """

    def __init__(self, d_model, num_heads, d_head, d_rope, d_kv, d_q, context_length):
        super().__init__()
        assert d_rope % 2 == 0, "RoPE rotates pairs"
        self.num_heads, self.d_head, self.d_rope = num_heads, d_head, d_rope
        N = num_heads
        # queries: compress, then one content part and one RoPE part per head
        self.W_dq = nn.Linear(d_model, d_q, bias=False)             # W_DQ
        self.q_norm = RMSNorm(d_q)
        self.W_uq = nn.Linear(d_q, N * d_head, bias=False)          # W_UQ
        self.W_qr = nn.Linear(d_q, N * d_rope, bias=False)          # W_QR
        # keys and values: one shared latent, plus one small RoPE key for all heads
        self.W_dkv = nn.Linear(d_model, d_kv, bias=False)           # W_DKV
        self.kv_norm = RMSNorm(d_kv)
        self.W_uk = nn.Linear(d_kv, N * d_head, bias=False)         # W_UK
        self.W_uv = nn.Linear(d_kv, N * d_head, bias=False)         # W_UV
        self.W_kr = nn.Linear(d_model, d_rope, bias=False)          # W_KR
        self.out_proj = nn.Linear(N * d_head, d_model, bias=False)  # W_O
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x, cache=None, start_pos=0, absorb=False):    # x: (b, n_new, d)
        b, n_new, _ = x.shape
        N, H, R = self.num_heads, self.d_head, self.d_rope
        positions = torch.arange(start_pos, start_pos + n_new, device=x.device)

        # --- queries (never cached)
        c_q = self.q_norm(self.W_dq(x))                            # (b, n_new, d_q)
        q_c = self.W_uq(c_q).view(b, n_new, N, H).transpose(1, 2)  # (b, N, n_new, H)  content
        q_r = self.W_qr(c_q).view(b, n_new, N, R).transpose(1, 2)  # (b, N, n_new, R)  position
        q_r = apply_rope(q_r, positions)

        # --- the two things that are cached
        c_kv = self.kv_norm(self.W_dkv(x))             # (b, n_new, d_c)
        k_r = apply_rope(self.W_kr(x), positions)      # (b, n_new, R)  all heads
        if cache is not None:
            c_kv = torch.cat([cache[0], c_kv], dim=1)  # (b, n_total, d_c)
            k_r = torch.cat([cache[1], k_r], dim=1)    # (b, n_total, R)
        n_total = c_kv.shape[1]

        # --- scores: content part + position part
        pos_scores = q_r @ k_r.unsqueeze(1).transpose(2, 3)               # (b, N, n_new, n_total)
        if not absorb:
            k_c = self.W_uk(c_kv).view(b, n_total, N, H).transpose(1, 2)  # (b, N, n_total, H)
            content_scores = q_c @ k_c.transpose(2, 3)
        else:
            W_UK = self.W_uk.weight.view(N, H, -1)                        # (N, H, d_c)
            q_abs = torch.einsum("bnsh,nhc->bnsc", q_c, W_UK)             # absorb W_UK
            content_scores = q_abs @ c_kv.unsqueeze(1).transpose(2, 3)    # against the latent
        scores = (content_scores + pos_scores) / (H + R) ** 0.5
        scores = scores.masked_fill(self.mask[n_total - n_new:n_total, :n_total], float("-inf"))
        weights = torch.softmax(scores, dim=-1)

        # --- values
        if not absorb:
            v = self.W_uv(c_kv).view(b, n_total, N, H).transpose(1, 2)  # (b, N, n_total, H)
            context = weights @ v                                       # (b, N, n_new, H)
        else:
            W_UV = self.W_uv.weight.view(N, H, -1)                      # (N, H, d_c)
            mixed = weights @ c_kv.unsqueeze(1)                         # (b, N, n_new, d_c)
            context = torch.einsum("bnsc,nhc->bnsh", mixed, W_UV)       # up-project once
        context = context.transpose(1, 2).contiguous().view(b, n_new, N * H)
        return self.out_proj(context), (c_kv, k_r)
```

- **`absorb=False`** is the naive form, a direct transcription of the formulas. It rebuilds `k_c` and `v` from the latent at every call.
- **`absorb=True`** is the inference form. `W_UK` is multiplied into the new token's content query, the scores are taken straight against the cached latent, the latents are mixed, and `W_UV` is applied once to the result. Keys and values of the cached tokens are never built.
- **The scores are a sum.** Adding `content_scores` and `pos_scores` is the same as concatenating `[q_c ; q_r]` and `[k_c ; k_r]` and taking one dot product.
- **`k_r.unsqueeze(1)`** broadcasts the one RoPE key to all heads.
- **`start_pos`** is the position of the first new token. During decoding it must be the true position, as with any RoPE layer.

### Checks

```python
torch.manual_seed(0)
x = torch.randn(1, 5, 8)                         # the next day is bright
mla = MLA(d_model=8, num_heads=4, d_head=2, d_rope=2, d_kv=4, d_q=4, context_length=16)

full, (c_kv, k_r) = mla(x)                       # all 5 tokens, naive form
c_kv.shape, k_r.shape                            # (1, 5, 4), (1, 5, 2)
c_kv.numel() + k_r.numel()                       # 30 cached numbers: 6 per token

# 1. decoding with the cache gives the same result as the full pass
out, cache = mla(x[:, :4])                       # prefill: 4 tokens
last, cache = mla(x[:, 4:], cache, start_pos=4)  # decode: `bright`, at position 4
torch.allclose(full[:, 4:], last, atol=1e-6)     # True

# 2. the absorbed form gives the same result as the naive form
absorbed, _ = mla(x, absorb=True)
torch.allclose(full, absorbed, atol=1e-6)                   # True

# 3. only relative position matters: move the whole sequence 1,000 positions
shifted, _ = mla(x, start_pos=1000)
torch.allclose(full, shifted, atol=1e-5)                    # True

# 4. position does matter: decode `bright` with the wrong position
wrong, _ = mla(x[:, 4:], mla(x[:, :4])[1], start_pos=0)
torch.allclose(full[:, 4:], wrong, atol=1e-6)               # False
```

## One decode step

The token `bright` arrives after `the next day is`. The lecture splits the work into two paths, one per score term:

```text
PATH 1: content (no RoPE)
  c_q    = norm(x · W_DQ)                  query latent               (1 × d_q)
  q_c    = c_q · W_UQ                      content query, per head    (N × H)
  q_abs  = q_c · W_UKᵀ   (per head)        absorbed query             (N × d_c)
  c_new  = norm(x · W_DKV)                 new latent                 (1 × d_c)
  c_kv   ← append c_new                    CACHE 1                    (n × d_c)
  s1     = q_abs · c_kvᵀ                   content scores             (N × n)

PATH 2: position (RoPE)
  k_new  = RoPE(x · W_KR)                  new RoPE key               (1 × d_R)
  k_r    ← append k_new                    CACHE 2                    (n × d_R)
  q_r    = RoPE(c_q · W_QR)                RoPE query, per head       (N × d_R)
  s2     = q_r · k_rᵀ                      position scores            (N × n)

COMBINE
  p      = softmax((s1 + s2) / √(H + d_R)) attention weights          (N × n)
  m      = p · c_kv                        mix of latents, per head   (N × d_c)
  o      = m · W_UV    (per head)          head outputs               (N × H)
  u      = merge heads, · W_O              output of the layer        (1 × d)
```

- Two things are cached: the latent `c_kv` and the RoPE key `k_r`.
- Queries are never cached. They belong to the new token only.
- The up-projections `W_UK` and `W_UV` are applied to the **new token's** side (its query, and its mixed result), never to the cached tokens.

## Cache size

$$
\text{cache per token, per layer} = d\_c + d\_R
$$

DeepSeek sets `d_c = 4H` and `d_R = H/2`, so the cache is `4.5 × H`:

| | Formula | DeepSeek (`N = H = 128`) |
|---|---|---|
| Multi-head | `2 × N × H` | 32,768 |
| GQA, `G` groups | `2 × G × H` | 2,048 for `G = 8` |
| Multi-query | `2 × H` | 256 |
| **MLA with decoupled RoPE** | `d_c + d_R = 4.5 × H` | **576** |

- `576 = 2 × 2.25 × 128`. In the paper's words, the cache is "equal to GQA with only 2.25 groups".
- Against multi-head attention the ratio is `2NH / 4.5H = 4N/9`, which is 56.9 for 128 heads.
- Per token over all layers: `576 × 60 = 34,560` numbers in DeepSeek-V2 and `576 × 61 = 35,136` in DeepSeek-V3. At 16 bits that is 70 KB per token, or 7.0 GB for 100,000 tokens.

**Why the RoPE key is shared.** If every head had its own, the cache would be `d_c + N × d_R = 512 + 8,192 = 8,704` numbers per token, 15 times more. Sharing the small positional key costs little, because the content keys of the heads are still all different.

**Note:** the lecture's "57 times less memory" compares against a multi-head layer with 128 heads of dimension 128. The paper's own measurement (the [table on the first page](./intro.md#what-it-costs-in-quality)) is 860.2K against 34.6K numbers per token, about 25 times. Its multi-head baseline has an attention width of 7168, not 16,384: `2 × 7168 × 60 = 860,160`. Both numbers are right. They answer different questions.

## Parameters

MLA is also smaller than a multi-head layer of the same attention width, because every large matrix is replaced by a narrow pair:

```python
def mla_parameters(d, N, H, d_R, d_c, d_q):
    return {
        "W_DQ": d * d_q, "W_UQ": d_q * N * H, "W_QR": d_q * N * d_R,
        "W_DKV": d * d_c, "W_UK": d_c * N * H, "W_UV": d_c * N * H,
        "W_KR": d * d_R, "W_O": N * H * d,
    }


v3 = mla_parameters(d=7168, N=128, H=128, d_R=64, d_c=512, d_q=1536)
sum(v3.values())                         # 187,105,280   MLA, one layer of DeepSeek-V3
3 * 7168 * 128 * 128 + 128 * 128 * 7168  # 469,762,048   multi-head, same width
```

About 187M parameters per layer, of which `W_O` alone is 117M.

## How DeepSeek's code names things

The released inference code ([`model.py`](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py) in the DeepSeek-V3 repository) fuses matrices that share an input into one, and splits the output:

| Paper | This page | `model.py` | Config name and value (V3) |
|---|---|---|---|
| `W^DQ` | `W_dq` | `wq_a` | `q_lora_rank = 1536` |
| `W^UQ`, `W^QR` | `W_uq`, `W_qr` | `wq_b` (output `N × (128 + 64)`) | `qk_nope_head_dim = 128`, `qk_rope_head_dim = 64` |
| `W^DKV`, `W^KR` | `W_dkv`, `W_kr` | `wkv_a` (output `512 + 64`) | `kv_lora_rank = 512` |
| `W^UK`, `W^UV` | `W_uk`, `W_uv` | `wkv_b` (output `N × (128 + 128)`) | `v_head_dim = 128` |
| `W^O` | `out_proj` | `wo` | |
| cache of `c^KV` | `cache[0]` | `kv_cache` | |
| cache of `k^R` | `cache[1]` | `pe_cache` | |
| naive / absorbed | `absorb=False` / `True` | `attn_impl = "naive"` / `"absorb"` | |

- `nope` means "no positional encoding": the content part.
- The "LoRA rank" names come from the same low-rank idea as [LoRA](https://arxiv.org/abs/2106.09685): a wide matrix written as a product of two narrow ones.
- In `"absorb"` mode the code caches exactly the two tensors above, absorbs `W_UK` with `einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :qk_nope_head_dim])`, and applies `W_UV` to the mixed latents, as in the class on this page.

## Notes on the lecture

**Note:** the lecture's whiteboard forms one score matrix from the full-width `Q_C K_Cᵀ + Q_R K_Rᵀ`, as if there were a single head. In the paper attention is **per head**: head `i` has a query and a key of width `H + d_R`, its own softmax, and its own slice of the values. That is also where the scale `√(H + d_R)` comes from.

**Note:** the lecture says `K_C`, `V_C`, and `Q_C` have dimension `d`. Their width is `N × H`. It equals `d` in the lecture's toy example only. In DeepSeek-V3, `N × H = 16,384` and `d = 7168`.

**Note:** the lecture first describes the RoPE-key cache as `5 × 8` (already copied to both heads), then as `d_R` per token. The second is right: one copy is stored and broadcast when used.

**Note:** `u_t` is the output of the attention layer, which goes on to the skip connection and the feed-forward network. The lecture calls it the logits.

**Note:** the lecture adds that compressing the queries "also seems to lead to a better performance" and that RoPE was added "to get the better performance values" in the paper's benchmark table. The paper claims neither. Query compression is there for training memory, and that table compares MLA against multi-head attention, not RoPE against no RoPE.

## Summary

- RoPE puts a position-dependent rotation between `W_Q` and `W_UK`. They can no longer be merged, so plain RoPE would undo MLA's efficiency.
- Decoupled RoPE gives every query and key two parts: a content part of width `H` with no position, and a RoPE part of width `d_R`.
- The score is the sum of a content term (absorption still works) and a positional term (small vectors, RoPE).
- The RoPE key is shared by all heads. The cache per token and layer is the latent plus that key: `d_c + d_R`, which is 576 numbers for DeepSeek against 32,768 for multi-head attention of the same shape.
- Queries are compressed as well, which saves training memory and parameters but does not affect the cache.
