# Rotary encoding (RoPE)

**Rotary position embedding (RoPE)** encodes position by **rotating** the query and key vectors inside attention. The rotation angle grows with the token's position. As a result the attention score between two tokens depends on what they contain and on **how far apart** they are, and on nothing else.

It comes from the RoFormer paper (Su et al., 2021) and is the positional encoding of almost every current LLM.

## The two ideas

[Sinusoidal encoding](./02_sinusoidal.md#what-is-still-wrong) left two problems. RoPE answers each with one idea:

| Problem with sinusoidal | RoPE's answer |
|---|---|
| Position is added to the token embedding at the input, so content and position are mixed in one vector | Leave the embedding alone. Encode position on the **queries and keys**, inside attention, where position is actually used |
| Adding a vector changes the length of the embedding, and the relative-offset structure is lost in the projections | **Rotate** instead of adding. A rotation keeps the length, and rotations compose so that only the offset survives |

```text
Sinusoidal                           RoPE

token emb + PE(pos) ──► X            token emb ──► X        (no position yet)
                        │                          │
            Q = X·W_Q   │              Q = X·W_Q   │
            K = X·W_K   │              K = X·W_K   │
                        │              Q ← rotate(Q, positions)
                        │              K ← rotate(K, positions)
            scores = Q·Kᵀ              scores = Q·Kᵀ
```

**Note:** the lecture motivates RoPE by the "pollution" of the token embedding and the change in magnitude. Those are side benefits. The RoFormer paper starts from a requirement: find a way to encode position such that the query-key inner product is a function of the two contents and the relative position `m − n` only. Rotation is the solution to that requirement.

## Rotating one pair

Start with two dimensions. A vector `(x_1, x_2)` at position `m` is rotated by the angle `mθ`, where `θ` is a fixed constant:

$$
\begin{bmatrix} x^{\prime}\_1 \\\\ x^{\prime}\_2 \end{bmatrix} = \begin{bmatrix} \cos m\theta & -\sin m\theta \\\\ \sin m\theta & \cos m\theta \end{bmatrix} \begin{bmatrix} x\_1 \\\\ x\_2 \end{bmatrix}
$$

- Position 0: no rotation. Position 1: rotate by `θ`. Position 2: rotate by `2θ`. And so on.
- The length of the vector does not change. Only its direction does.
- `θ` is how many radians the pair turns per position.

## The whole vector

A real query or key has `d` dimensions. RoPE cuts it into `d/2` consecutive pairs and rotates each pair separately, each at its own speed:

```text
query at position m      [ x0  x1 | x2  x3 | x4  x5 | ... ]
                           pair 0   pair 1   pair 2
rotate by                   m·θ₀     m·θ₁     m·θ₂
```

The speeds are the frequencies of the [sinusoidal formula](./02_sinusoidal.md#reading-the-formula):

$$
\theta\_i = 10000^{-2i/d} \qquad i = 0, 1, \dots, \frac{d}{2} - 1
$$

Pair 0 turns 1 radian per position. Each later pair is slower, down to about 1/10000 radian per position.

As one matrix, the rotation for position `m` is block-diagonal, with one 2×2 rotation per pair:

$$
R\_m = \begin{bmatrix}
\cos m\theta\_0 & -\sin m\theta\_0 & 0 & 0 & \cdots \\\\
\sin m\theta\_0 & \cos m\theta\_0 & 0 & 0 & \cdots \\\\
0 & 0 & \cos m\theta\_1 & -\sin m\theta\_1 & \cdots \\\\
0 & 0 & \sin m\theta\_1 & \cos m\theta\_1 & \cdots \\\\
\vdots & \vdots & \vdots & \vdots & \ddots
\end{bmatrix}
$$

<img src="images/roformer_rope_implementation.svg" alt="Top: a 2-dimensional query or key (x1, x2) at position m is rotated by the angle m times theta 1, giving the position-encoded pair. Bottom: for the sentence 'Enhanced Transformer with Rotary Position Embedding', every token's vector is split into pairs with constants theta 1 to theta d/2, and each pair is rotated according to the token's position 1 to 6." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864), Figure 1. The paper counts pairs and positions from 1.*

`θ_i` is the same number that the sinusoidal page calls `ω_i`. The name `θ` is the one used in the RoPE paper and in code (`rope_theta` is the base, 10000).

**Note:** the lecture describes RoPE as "applying sinusoidal positional encoding to the query and key vectors". Nothing is added, and the sinusoidal table is not used. RoPE only reuses its **frequencies**, as rotation speeds.

## Worked example

One query `q = [1, 2, 3, 4]`, so `d = 4` and there are two pairs: `(1, 2)` with `θ_0 = 1` and `(3, 4)` with `θ_1 = 0.01`. Rotate it for positions 0 to 3:

```text
position        pair 0             pair 1          angle pair 0   angle pair 1
   0      [  1.0000   2.0000 |  3.0000  4.0000 ]      63.43°         53.13°
   1      [ -1.1426   1.9221 |  2.9599  4.0298 ]     120.73°         53.70°
   2      [ -2.2347   0.0770 |  2.9194  4.0592 ]     178.03°         54.28°
   3      [ -1.2722  -1.8389 |  2.8787  4.0882 ]     235.32°         54.85°
```

- Pair 0 turns by 1 radian (57.30°) at every step. Pair 1 turns by 0.01 radian (0.57°).
- The length of pair 0 is `√5 = 2.236` in every row. The length of pair 1 is 5. The whole vector keeps its length `√30 = 5.477`.
- The numbers change, the amount of "signal" in the vector does not.

<img src="images/rope_rotation_by_position.png" alt="Two panels. Left: the pair (2, 1) drawn as an arrow for positions 0 to 4 with theta 1 radian per position, the arrows fan out around the whole circle. Right: the same pair with theta 0.1 radian per position, the five arrows stay close together. All arrows have the same length." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own plot.*

## Code

```python
import math
import torch
import torch.nn as nn


def rope_frequencies(d, base=10000.0):
    """theta_i = base^(-2i/d) for i = 0 .. d/2 - 1: radians per position, one value per pair."""
    i = torch.arange(d // 2, dtype=torch.float32)
    return base ** (-2 * i / d)


def apply_rope(x, positions, base=10000.0):
    """Rotate each consecutive pair of x by (position * theta_i).

    x:         (..., n, d)   queries or keys, d even
    positions: (n,)          the position of each of the n tokens
    """
    theta = rope_frequencies(x.shape[-1], base).to(x.device)  # (d/2,)
    angles = positions[:, None].float() * theta               # (n, d/2)   angle = m * theta_i
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]                       # 1st and 2nd number of each pair
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin                      # the 2-D rotation, pair by pair
    out[..., 1::2] = x1 * sin + x2 * cos
    return out
```

No matrix `R_m` is ever built. A rotation of a pair is four multiplications, so the whole thing is two element-wise products.

```python
q = torch.tensor([1.0, 2.0, 3.0, 4.0])
rotated = apply_rope(q.expand(4, 4), torch.arange(4))  # the table of the worked example

rotated.norm(dim=-1)        # [5.4772, 5.4772, 5.4772, 5.4772]
```

### The complex-number form

Many codebases, including Meta's Llama code and DeepSeek's, write the same rotation with complex numbers. A pair `(x_1, x_2)` is the complex number `x_1 + i x_2`, and rotating by an angle `φ` is multiplying by `e^{iφ}`:

```python
def apply_rope_complex(x, positions, base=10000.0):
    theta = rope_frequencies(x.shape[-1], base)
    angles = positions[:, None].float() * theta          # (n, d/2)
    turn = torch.polar(torch.ones_like(angles), angles)  # e^{i m theta}
    pairs = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).contiguous())  # pairs -> complex
    return torch.view_as_real(pairs * turn).flatten(-2)


x = torch.randn(2, 3, 5, 8)
pos = torch.arange(5)
torch.allclose(apply_rope(x, pos), apply_rope_complex(x, pos), atol=1e-6)    # True
```

**Note:** two layouts exist. The RoFormer paper, Llama's reference code, and DeepSeek pair **neighbouring** dimensions `(0, 1), (2, 3), ...`, as on this page. Hugging Face `transformers` pairs dimension `j` with dimension `j + d/2` (its `rotate_half` helper). Both are RoPE, with the dimensions in a different order. Weights trained with one layout do not work with the other.

## Why it works: the score depends only on the offset

This is the property the whole design exists for. The lecture does not derive it, so here it is.

Let `q` be a query at position `m` and `k` a key at position `n`. Both are rotated before the dot product. Using the row-vector form `q R_mᵀ` for a rotated vector:

$$
\text{score}(m, n) = (q R\_m^{\top}) \cdot (k R\_n^{\top}) = q \\, R\_m^{\top} R\_n \\, k^{\top} = q \\, R\_{n-m} \\, k^{\top}
$$

The middle step uses two facts about rotations:

- Undoing a rotation by `mθ` is a rotation by `−mθ`: `R_mᵀ = R_{−m}`.
- Two rotations in a row add their angles: `R_{−m} R_n = R_{n−m}`.

So the two absolute positions `m` and `n` collapse into one relative offset `n − m`. Written out pair by pair:

$$
\text{score}(m, n) = \sum\_{i=0}^{d/2-1} \Big[ (q\_{2i} k\_{2i} + q\_{2i+1} k\_{2i+1}) \cos\big((n-m)\theta\_i\big) + (q\_{2i+1} k\_{2i} - q\_{2i} k\_{2i+1}) \sin\big((n-m)\theta\_i\big) \Big]
$$

- At offset 0 the cosines are 1 and the sines 0, and the score is the plain dot product `q · k`.
- The cosine part is the same for offsets `+k` and `−k`. The sine part flips sign. So the score **can** tell "3 tokens before" from "3 tokens after", which the [dot product of sinusoidal encodings](./02_sinusoidal.md#the-dot-product-depends-only-on-the-offset) could not.

### Checking it

```python
torch.manual_seed(0)
q, k = torch.randn(2, 8)


def score(m, n):
    qm = apply_rope(q[None], torch.tensor([m]))[0]      # the query, placed at position m
    kn = apply_rope(k[None], torch.tensor([n]))[0]      # the key, placed at position n
    return round(float(qm @ kn), 4)


float(q @ k)            # 1.9999   no positions at all
score(0, 0)             # 1.9999   offset 0: the plain dot product
score(3, 7)             # 1.4892   offset +4
score(103, 107)         # 1.4892   offset +4, a hundred positions later
score(5000, 5004)       # 1.4892   offset +4, far away
score(7, 3)             # -1.0707  offset -4: direction matters
```

The same query and key, placed at every pair of positions from 0 to 15. With RoPE the score is constant along every diagonal, because a diagonal is one fixed offset. With a sinusoidal encoding added to the input and then projected, there is no such pattern:

<img src="images/rope_score_depends_on_offset.png" alt="Two heat maps of the attention score between one fixed query and one fixed key over query positions 0 to 15 and key positions 0 to 15. Left, with RoPE: the values form diagonal stripes, every diagonal has a single value. Right, with a sinusoidal encoding added to the input: an irregular blocky pattern with no diagonal structure." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own plot.*

### A special case

Rotate the vector `(1, 0, 1, 0, ...)`: each pair `(1, 0)` turned by `mθ_i` becomes `(cos mθ_i, sin mθ_i)`.

```python
ones = torch.tensor([1.0, 0.0] * 4)
apply_rope(ones.expand(3, 8), torch.arange(3))
```

```text
[[ 1.0000,  0.0000,  1.0000,  0.0000,  1.0000,  0.0000,  1.0000,  0.0000],
 [ 0.5403,  0.8415,  0.9950,  0.0998,  0.9999,  0.0100,  1.0000,  0.0010],
 [-0.4161,  0.9093,  0.9801,  0.1987,  0.9998,  0.0200,  1.0000,  0.0020]]
```

That is the [sinusoidal table](./02_sinusoidal.md#code) with cosine and sine swapped. The sinusoidal encoding is what RoPE does to a constant vector. RoPE applies the same rotation to vectors that carry content.

## Fast and slow pairs

The angle of a pair depends on two things, the position `m` and the pair index `i`, exactly like the two variables of the earlier encodings:

| | Low pairs (small `i`) | High pairs (large `i`) |
|---|---|---|
| `θ_i` | close to 1 | close to 0 |
| Turn per position | large | tiny |
| Wavelength (`d = 64`) | 6.3 positions | 47,117 positions |
| Resolve | exact offsets between nearby tokens | roughly how far apart two distant tokens are |

The lecture's two examples:

- **Small shifts need fast pairs.** `I just told her the truth` and `I told just her the truth` differ by one swap of neighbouring words, and the meaning changes. A pair that turns a lot per position makes offset 1 and offset 2 clearly different.
- **Long range needs slow pairs.** In `Einstein developed the theory of relativity. This breakthrough reshaped physics.`, `breakthrough` refers to something many tokens back. Over that distance the fast pairs have gone around the circle several times and say nothing useful. The slow pairs have turned only a little, and their angle still encodes the distance.

**Note:** the lecture says "higher positions lead to larger rotations" and draws the rotation growing with the position. Angles wrap around: the fastest pair is back where it started after 6.3 positions. The absolute angle of a token is never used. Only the **difference** of two angles, `(n − m) θ_i`, enters the score.

**Note:** the slow pairs do not "capture that two positions are related". Whether two tokens are related comes from their content. The pairs only supply the offset, at a fine or a coarse resolution.

### Long-term decay

Average the cosine part of the score over all pairs. It measures how much the rotations of two tokens still agree at a given distance:

```python
theta = rope_frequencies(64)
[round(float(torch.cos(dist * theta).mean()), 3) for dist in (0, 1, 2, 4, 8, 16, 64, 256)]
# [1.0, 0.966, 0.884, 0.748, 0.7, 0.605, 0.435, 0.354]
```

<img src="images/rope_long_term_decay.png" alt="Line chart of the average of cos of the relative distance times theta i over all pairs, for d equal to 64, against relative distance from 0 to 512. It starts at 1, drops quickly over the first 20 positions, and then decays slowly towards about 0.2 with ripples." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own plot.*

The RoFormer paper calls this **long-term decay**: "the inner-product will decay when the relative position increase", matching the intuition that distant tokens are usually less connected. It is a tendency, not a rule. The curve ripples, and the trained `W_Q` and `W_K` decide how much each pair counts.

## Where RoPE sits in the model

- **Inside every attention layer.** Not once at the input.
- **On queries and keys only**, after the projections `W_Q`, `W_K` and after the split into heads. Each head is rotated on its own `head_dim` dimensions.
- **Not on values.** Values are what gets mixed, and they carry no position.
- **No positional table and no parameters.** The input to the first block is the token embedding alone.

```python
class RoPEAttention(nn.Module):
    """Causal multi-head attention with rotary position embeddings."""

    def __init__(self, d_model, num_heads, context_length, base=10000.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert self.head_dim % 2 == 0, "RoPE rotates pairs, so head_dim must be even"
        self.base = base
        self.W_query = nn.Linear(d_model, d_model, bias=False)
        self.W_key = nn.Linear(d_model, d_model, bias=False)
        self.W_value = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x, start_pos=0):                       # x: (b, n, d_model)
        b, n, _ = x.shape
        split = lambda t: t.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        q = split(self.W_query(x))                           # (b, h, n, head_dim)
        k = split(self.W_key(x))
        v = split(self.W_value(x))

        positions = torch.arange(start_pos, start_pos + n, device=x.device)
        q = apply_rope(q, positions, self.base)              # rotate the queries
        k = apply_rope(k, positions, self.base)              # rotate the keys
                                                             # the values are left alone
        scores = q @ k.transpose(2, 3) / self.head_dim ** 0.5
        scores = scores.masked_fill(self.mask[:n, :n], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = (weights @ v).transpose(1, 2).contiguous().view(b, n, -1)
        return self.out_proj(context)
```

It is the [`MultiHeadAttention`](../attention/04_multi_head_attention.md#code) class with two added lines. Three checks:

```python
torch.manual_seed(0)
attn = RoPEAttention(d_model=16, num_heads=4, context_length=32)
x = torch.randn(2, 6, 16)
out = attn(x)                                                # (2, 6, 16)

# 1. no extra parameters: three 16x16 projections plus the output layer
sum(p.numel() for p in attn.parameters())                    # 1040

# 2. only relative position matters: move the whole sequence 500 positions to the right
torch.allclose(out, attn(x, start_pos=500), atol=1e-5)       # True

# 3. order matters now: shuffle the tokens before the last one
perm = torch.tensor([2, 0, 3, 1, 4, 5])
torch.allclose(out[:, -1], attn(x[:, perm])[:, -1], atol=1e-5)   # False
```

Check 3 is the test that [attention without positions](./01_integer_binary.md#seeing-it-in-code) failed: there, shuffling the earlier tokens left the last token's output unchanged.

### RoPE and the KV cache

RoPE fits the [KV cache](../../01_llm_inference/02_kv_cache.md) without changes:

- A key is rotated by **its own** position, and that position never changes. So the rotated key is computed once and cached.
- The query of a new token is rotated by the new token's position.
- The new token must be given its true position (`start_pos` above), the same care as with any positional scheme during cached decoding.

There is one design it does **not** fit. [Multi-head latent attention](../../01_llm_inference/attention_variants/03_mla.md) caches a compressed latent instead of keys and merges the key projection into the query projection. A rotation in between blocks that merge. DeepSeek's answer is [decoupled RoPE](../../01_llm_inference/attention_variants/04_mla_rope.md).

## In real models

| Model | Positional scheme | Rotated dimensions per head | Base |
|---|---|---|---|
| Original Transformer | sinusoidal, added at the input | | 10,000 |
| GPT-2, BERT | learned table, added at the input | | |
| Llama 2, Mistral 7B v0.1 | RoPE | all 128 | 10,000 |
| Mistral 7B v0.2, v0.3 | RoPE | all 128 | 1,000,000 |
| Llama 3 | RoPE | all 128 | 500,000 |
| Qwen2.5-7B | RoPE | all 128 | 1,000,000 |
| DeepSeek-V2, V3 | decoupled RoPE | 64 of 192 | 10,000 |

Values are from each model's published configuration (`rope_theta`). A larger base makes the slow pairs slower, which stretches the longest wavelength for longer contexts.

## Sinusoidal and RoPE side by side

| | Sinusoidal | RoPE |
|---|---|---|
| Operation | add a vector | rotate pairs of dimensions |
| Applied to | the input embedding | queries and keys |
| Applied | once, before the first block | in every attention layer |
| Token embedding | changed | untouched |
| Vector length | changes | preserved |
| Score sees | absolute positions, through learned projections | only the offset `n − m` |
| Parameters | none | none |
| Frequencies | `10000^(−2i/d)` | the same |

**Note:** the lecture dates RoPE to 2023, "six years after" the Transformer. The RoFormer paper was posted in April 2021.

## Summary

- RoPE rotates each pair of dimensions of a query or key by `m θ_i`, where `m` is the position and `θ_i = 10000^(−2i/d)`.
- Rotation keeps the length of the vector and leaves the token embedding untouched.
- Because rotations compose, the score between positions `m` and `n` depends only on `n − m`. Shifting the whole sequence changes nothing.
- Fast pairs resolve neighbouring offsets, slow pairs resolve long distances.
- It has no parameters and no table, and it works with the KV cache: each key is rotated once, by its own position.
