# Sinusoidal encoding

The **sinusoidal positional encoding** is the scheme of the original Transformer (2017). It keeps the good idea of [binary encoding](./01_integer_binary.md#position-and-index), fast dimensions for fine position and slow dimensions for coarse position, and replaces the square waves with smooth ones.

$$
PE(pos, 2i) = \sin\left(\frac{pos}{10000^{2i/d}}\right) \qquad PE(pos, 2i+1) = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

This page explains every piece of that formula, why it uses both sine and cosine, and what is still wrong with it.

## Reading the formula

| Symbol | Meaning |
|---|---|
| `pos` | position of the token: 0, 1, 2, ... |
| `d` | width of the vector (`d_model`), the same as the token embedding |
| `i` | **pair index**, from 0 to `d/2 − 1` |
| `2i`, `2i+1` | the two dimensions of pair `i`: the even one gets the sine, the odd one the cosine |
| `10000` | a constant that sets the slowest frequency |

The vector is built in **pairs**. Both members of a pair use the same angle, one through sine and one through cosine:

```text
dimension     0      1      2      3      4      5     ...
pair          └─ i=0 ─┘     └─ i=1 ─┘     └─ i=2 ─┘
value        sin    cos    sin    cos    sin    cos
angle        pos·ω₀        pos·ω₁        pos·ω₂
```

It is easier to read with the **frequency** of each pair pulled out:

$$
\omega\_i = \frac{1}{10000^{2i/d}} \qquad PE(pos, 2i) = \sin(\omega\_i \\, pos) \qquad PE(pos, 2i+1) = \cos(\omega\_i \\, pos)
$$

- `ω_i` is how many radians the angle of pair `i` advances per position.
- Pair 0 has `ω_0 = 1`, the fastest. Each later pair is slower by a constant factor, down to about `1/10000` for the last one.
- The index `i` sits in the exponent of the denominator for exactly this reason: larger `i`, smaller frequency.

**Note:** the lecture lets `i` run over all `d` dimensions (0 to 767). In the formula `i` counts **pairs**, so it runs from 0 to `d/2 − 1` (0 to 383 for `d = 768`). The dimension is `2i` or `2i + 1`.

## Code

```python
import math
import torch


def sinusoidal_encoding(n_positions, d_model, base=10000.0):
    """PE[pos, 2i] = sin(pos * w_i), PE[pos, 2i+1] = cos(pos * w_i), w_i = base^(-2i/d_model)."""
    pos = torch.arange(n_positions, dtype=torch.float32).unsqueeze(1)  # (n, 1)
    i = torch.arange(d_model // 2, dtype=torch.float32)                # (d/2,)  pair index
    omega = base ** (-2 * i / d_model)                                 # (d/2,)  frequency per pair
    angles = pos * omega                                               # (n, d/2)
    pe = torch.zeros(n_positions, d_model)
    pe[:, 0::2] = torch.sin(angles)                                    # even dimensions
    pe[:, 1::2] = torch.cos(angles)                                    # odd dimensions
    return pe


pe = sinusoidal_encoding(n_positions=6, d_model=8)
```

The result is a table with one row per position. With `d = 8` there are 4 pairs, with frequencies `1, 0.1, 0.01, 0.001`:

```text
          pair 0            pair 1            pair 2            pair 3
pos     sin      cos      sin      cos      sin      cos      sin      cos
 0     0.0000   1.0000   0.0000   1.0000   0.0000   1.0000   0.0000   1.0000
 1     0.8415   0.5403   0.0998   0.9950   0.0100   0.9999   0.0010   1.0000
 2     0.9093  -0.4161   0.1987   0.9801   0.0200   0.9998   0.0020   1.0000
 3     0.1411  -0.9900   0.2955   0.9553   0.0300   0.9996   0.0030   1.0000
 4    -0.7568  -0.6536   0.3894   0.9211   0.0400   0.9992   0.0040   1.0000
 5    -0.9589   0.2837   0.4794   0.8776   0.0500   0.9988   0.0050   1.0000
```

- Pair 0 swings through its whole range within these 6 positions.
- Pair 3 has barely moved.
- Every value is between −1 and 1. There are no trained parameters: the table is computed, not learned.

With GPT-2's sizes (`d = 768`), the lecture's example is position 2:

```python
pe = sinusoidal_encoding(1024, 768)
pe[2, :4]        # [0.9093, -0.4161, 0.9280, -0.3726]
```

```text
i = 0:  angle = 2 / 10000^(0/768) = 2        sin =  0.9093    cos = −0.4161
i = 1:  angle = 2 / 10000^(2/768) = 1.9526   sin =  0.9280    cos = −0.3726
```

## Fast and slow dimensions

The **wavelength** of a pair is the number of positions it needs for one full cycle: `2π / ω_i`. For `d = 768`:

| Pair `i` | Dimensions | `ω_i` | Wavelength (positions) |
|---|---|---|---|
| 0 | 0, 1 | 1.0000 | 6.3 |
| 25 | 50, 51 | 0.5490 | 11.4 |
| 75 | 150, 151 | 0.1655 | 38.0 |
| 150 | 300, 301 | 0.0274 | 229 |
| 383 | 766, 767 | 0.0001 | 61,343 |

<img src="images/sinusoidal_waves_by_dimension.png" alt="Four sine waves against position 0 to 200 for d_model 768. Pair 0 has a wavelength of 6 positions, pair 25 of 11, pair 75 of 38, and pair 150 of 229 positions." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own plot.*

This is the binary picture again, with the corners rounded off:

| | Binary | Sinusoidal |
|---|---|---|
| Low index | flips at every position | short wavelength, changes a lot per position |
| High index | flips rarely | long wavelength, almost constant over nearby positions |
| Values | 0 or 1 | anything between −1 and 1 |
| Speed ratio between neighbours | exactly 2 | a constant factor, `10000^(2/d)` |

The whole table for 64 positions and `d = 64`. Columns on the left change at every row, columns on the right hardly change:

<img src="images/sinusoidal_encoding_heatmap.png" alt="Heat map of the sinusoidal positional encoding for 64 positions and 64 dimensions. The left columns alternate quickly between negative and positive values from row to row. The right columns change very slowly: sine columns stay near 0 and cosine columns stay near 1." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own plot. Even columns are sines, odd columns are cosines, which gives the stripes on the right: at slow frequencies the sine is still near 0 and the cosine still near 1.*

**Note:** the lecture says the lowest index "oscillates after every position", like the least significant bit. No sinusoid here is that fast. The fastest pair advances 1 radian per position, so its wavelength is `2π ≈ 6.3` positions. The lecture's plot for `i = 1` looks dense because about 160 cycles fit into 1,024 positions.

### Why 10000

The base sets the **slowest** frequency, and with it the longest wavelength: `2π × 10000 ≈ 62,832` positions. The paper describes the wavelengths as "a geometric progression from 2π to 10000 · 2π".

- The longest wavelength should be longer than any sequence the model will see. Then the slow pairs never wrap around, and no two positions get the same vector.
- The paper gives no derivation for the value. It is a round number that is large enough.

**Note:** the lecture explains 10000 by model dimensions being "close to 1,000". The two are unrelated. The exponent `2i/d` already normalises by the width, so the frequencies span 1 down to about 1/10000 for any `d`. The base relates to **sequence length**.

## Why sine and cosine

Sine alone would already be smooth and bounded. The cosine is there to satisfy the last requirement of the previous page: a simple relation between the encoding of `p` and the encoding of `p + k`.

The paper states the property in one sentence: "for any fixed offset k, `PE(pos+k)` can be represented as a linear function of `PE(pos)`."

### One pair is a point on a circle

Take one pair with frequency `ω`. At position `p` it holds `(sin ωp, cos ωp)`. Draw the cosine on the x axis and the sine on the y axis: the pair is a point on the unit circle, at angle `ωp`.

Moving `k` positions further changes the angle to `ω(p + k) = ωp + ωk`. The point has turned by `ωk`, and that turn does not depend on where it started.

<img src="images/sinusoidal_shift_is_rotation.png" alt="A unit circle with two arrows from the centre. The blue arrow at angle omega p is the encoding at position p. The orange arrow at angle omega times p plus k is the encoding at position p plus k. The angle between them is omega k." style="background: #fff; padding: 8px; border-radius: 6px; max-width: 460px;">

*Image: own plot.*

### The algebra

The angle-addition identities give the new pair from the old one:

$$
\begin{aligned}
\sin(\omega p + \omega k) &= \sin \omega p \\, \cos \omega k + \cos \omega p \\, \sin \omega k \\\\
\cos(\omega p + \omega k) &= \cos \omega p \\, \cos \omega k - \sin \omega p \\, \sin \omega k
\end{aligned}
$$

Written as a matrix:

$$
\begin{bmatrix} \sin \omega(p+k) \\\\ \cos \omega(p+k) \end{bmatrix} = \begin{bmatrix} \cos \omega k & \sin \omega k \\\\ -\sin \omega k & \cos \omega k \end{bmatrix} \begin{bmatrix} \sin \omega p \\\\ \cos \omega p \end{bmatrix}
$$

- The matrix is a **rotation**. It contains `k` and `ω`, and no `p`.
- So "move `k` positions" is the same linear operation everywhere in the sequence.
- This is why both functions are needed. `sin(ωp + ωk)` cannot be computed from `sin ωp` alone, because the identity also needs `cos ωp`. Storing both makes the shift a matrix multiplication.

For the whole vector, each pair turns by its own angle `ω_i k`. The full matrix `M_k` is block-diagonal, with one 2×2 rotation per pair:

```python
def shift_matrix(k, d_model, base=10000.0):
    """M_k such that PE[p + k] = M_k @ PE[p] for every p."""
    omega = base ** (-2 * torch.arange(d_model // 2, dtype=torch.float64) / d_model)
    M = torch.zeros(d_model, d_model, dtype=torch.float64)
    for i, w in enumerate(omega):
        c, s = math.cos(w * k), math.sin(w * k)
        M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = torch.tensor([[c, s], [-s, c]])
    return M


pe = sinusoidal_encoding(64, 8).double()
M3 = shift_matrix(3, 8)
[torch.allclose(pe[p + 3], M3 @ pe[p], atol=1e-6) for p in (0, 5, 40)]
# [True, True, True]
```

The same `M_3` moves position 0 to 3, position 5 to 8, and position 40 to 43.

**Note:** the lecture summarises this as "relative position encodings are just rotations of each other". Two precisions. The encodings themselves are **absolute**: each row describes one position. What is relative is the map between two rows, which depends only on their offset. And it is not one rotation of the whole vector: every pair rotates by a different angle.

### The dot product depends only on the offset

A consequence of the rotation property. For two positions `p` and `p + k`:

$$
PE(p) \cdot PE(p+k) = \sum\_{i} \big( \sin \omega\_i p \\, \sin \omega\_i (p+k) + \cos \omega\_i p \\, \cos \omega\_i (p+k) \big) = \sum\_{i} \cos(\omega\_i k)
$$

`p` has disappeared. How similar two positional vectors are depends only on how far apart they are:

```python
pe = sinusoidal_encoding(512, 64)
for p in (0, 10, 200):
    print(p, [round(float(pe[p] @ pe[p + k]), 3) for k in (0, 1, 2, 5, 10, 50)])
```

```text
0 [32.0, 30.917, 28.304, 23.504, 21.052, 15.674]
10 [32.0, 30.917, 28.304, 23.504, 21.052, 15.674]
200 [32.0, 30.917, 28.304, 23.504, 21.052, 15.674]
```

<img src="images/sinusoidal_dot_product_by_offset.png" alt="Line chart of the dot product between the sinusoidal encodings of two positions against their offset k from minus 100 to 100, for d_model 64. It peaks at 32 for k equal to 0 and falls off on both sides with small ripples." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own plot.*

- At `k = 0` every cosine is 1, so the value is `d/2 = 32`.
- Nearby positions have similar vectors, distant positions less so.
- The curve is symmetric: the dot product cannot tell "3 to the right" from "3 to the left". The matrix `M_k` can.

## Using it

The table is added to the token embeddings once, before the first block:

```python
torch.manual_seed(0)
d_model, vocab_size = 512, 1000
tok = torch.nn.Embedding(vocab_size, d_model)
pe = sinusoidal_encoding(n_positions=100, d_model=d_model)

ids = torch.tensor([5, 17, 5])                      # the same token at positions 0 and 2
x = tok(ids) * math.sqrt(d_model) + pe[: len(ids)]  # (3, 512)

torch.allclose(x[0], x[2])                          # False: now they differ
```

- The original Transformer multiplies the token embedding by `√d_model` first, so that it is not small next to the positional values.
- There is no table size limit. `sinusoidal_encoding` can produce a row for any position.
- It has no parameters.

**Note:** most later models did not keep it. GPT-1/2/3 and BERT use a **learned** table instead (see [Journey of a token](../01_journey_of_token.md#step-3-positional-embedding)). The paper itself tried both and found "nearly identical results". It chose sinusoids in the hope that they would extrapolate to sequences longer than those seen in training.

**Note:** the lecture credits the smooth, "differentiable" curves with making optimisation more stable than binary. As on the previous page: the table is fixed, so nothing is ever differentiated with respect to position. The real gains over binary are the even spacing of neighbouring positions and the rotation property.

## What is still wrong

The lecture names one drawback. A second one is the reason RoPE has the form it has.

### 1. Position is mixed into the content vector

The positional vector is **added** to the token embedding. After that there is a single vector, and "what the token is" and "where it is" can no longer be separated cleanly. The lecture calls this **polluting** the semantic information. Adding a vector also changes the length of the embedding.

**Note:** this is a heuristic, not a measured failure. A wide model has room to keep meaning and position in different directions. It is still a good guide to the fix.

### 2. The offset structure does not survive the attention projections

The neat properties above hold for the raw encodings. Attention does not compare raw encodings. It compares **projected** inputs. With `x` the token embedding and `p` the positional vector, the score between a query at position `m` and a key at position `n` is:

$$
\big((x\_m + p\_m) W\_Q\big) \cdot \big((x\_n + p\_n) W\_K\big) = \underbrace{x\_m A \\, x\_n^{\top}}\_{\text{content, content}} + \underbrace{x\_m A \\, p\_n^{\top}}\_{\text{content, position}} + \underbrace{p\_m A \\, x\_n^{\top}}\_{\text{position, content}} + \underbrace{p\_m A \\, p\_n^{\top}}\_{\text{position, position}}
$$

with `A = W_Q W_Kᵀ`.

- Only the last term compares two positions, and it goes through the learned matrix `A`. It is no longer `Σ cos(ω_i k)`, and nothing forces it to depend on `m − n` alone.
- The two middle terms tie content to **absolute** position.

The same check as before, now with a random matrix standing in for `A`:

```python
torch.manual_seed(0)
pe = sinusoidal_encoding(512, 64)
A = torch.randn(64, 64) / 8
for p in (0, 10, 200):
    print(p, [round(float(pe[p] @ A @ pe[p + k]), 3) for k in (0, 1, 2, 5)])
```

```text
0 [0.299, -1.653, -3.439, -0.292]
10 [1.207, 0.428, 0.174, 1.527]
200 [5.573, 4.952, 2.313, -3.054]
```

Same offsets, different numbers at every `p`. The model has to **learn** to recover relative position, and nothing guarantees that it does.

For language, relative position is what matters most: "the adjective right before this noun" means the same thing at position 5 and at position 5,000.

### Two ideas for a fix

1. **Put position where it is used.** Attention scores are the only place where the position of one token relative to another matters, and they are computed from queries and keys. So encode position into the **queries and keys**, not into the input embedding.
2. **Rotate instead of adding.** Rotating a vector changes its direction and keeps its length. And this page has just shown that a shift in position **is** a rotation.

Put together, these are [rotary positional encoding](./03_rope.md).

## Summary

- Each pair of dimensions is a point moving around a circle at its own speed `ω_i = 10000^(−2i/d)`.
- Low pairs are fast and resolve neighbouring positions. High pairs are slow and resolve distant ones. It is binary encoding with smooth waves.
- Sine and cosine together make "shift by `k`" a fixed rotation `M_k`, the same everywhere in the sequence.
- The dot product of two encodings depends only on the offset: `Σ cos(ω_i k)`.
- The encoding is fixed, has no parameters, and is added to the input once.
- Its weakness: position is added into the content vector, and the relative structure is lost once the attention projections are applied.
