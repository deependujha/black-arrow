# Integer and binary encodings

This page shows why a transformer needs positional information at all, then builds the two simplest encodings from first principles. Both fail, and the way they fail explains the shape of the [sinusoidal formula](./02_sinusoidal.md) on the next page.

## Attention cannot see order

Take the sentence the lecture uses:

```text
The dog chased another dog
 0   1     2       3     4          positions, counted from 0
```

The two `dog` tokens have the same token ID, so they get the same token embedding. They are different dogs: one chases, one is chased. Without positional information the model cannot tell them apart.

The reason is in the attention formula. A token's output is a weighted sum over the other tokens, and both the weights and the summed values depend only on **what** the tokens are, never on **where** they are:

$$
z\_t = \sum\_{j} \text{softmax}\_j\left(\frac{q\_t \cdot k\_j}{\sqrt{d\_k}}\right) v\_j
$$

A sum does not care about the order of its terms. Two consequences:

- **Same token in, same vector out.** Two copies of a token have the same query, key, and value, so they get the same output.
- **Shuffle in, shuffle out.** Reordering the input reorders the output rows and changes nothing else. This is called **permutation equivariance**.

### Seeing it in code

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
vocab = {"the": 0, "dog": 1, "chased": 2, "another": 3}
ids = torch.tensor([0, 1, 2, 3, 1])                 # the dog chased another dog
emb = nn.Embedding(len(vocab), 8)                   # token embeddings only, no position
W_q, W_k, W_v = torch.randn(3, 8, 8)


def self_attention(x, causal=False):
    q, k, v = x @ W_q, x @ W_k, x @ W_v
    scores = q @ k.T / k.shape[-1] ** 0.5
    if causal:
        future = torch.triu(torch.ones_like(scores), diagonal=1).bool()
        scores = scores.masked_fill(future, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


x = emb(ids)                                        # (5, 8)
out = self_attention(x)

torch.equal(x[1], x[4])                             # True: the two dogs go in identical
torch.allclose(out[1], out[4])                      # True: and they come out identical

perm = torch.tensor([4, 2, 0, 3, 1])                # a shuffled sentence
torch.allclose(self_attention(x[perm]), out[perm])  # True: the output is shuffled the same way
```

**Note:** the lecture says the two `dog` tokens always leave attention identical. That is true for **unmasked** attention, which is what its demo runs. With the [causal mask](../attention/03_causal_attention.md) of a GPT-style model the second `dog` sees a longer prefix than the first, so their outputs differ. The model is still blind to order **inside** what a token can see:

```python
out_causal = self_attention(x, causal=True)
torch.allclose(out_causal[1], out_causal[4])  # False: different prefixes

perm = torch.tensor([3, 1, 0, 2, 4])          # shuffle only the 4 tokens before the last one
shuffled = self_attention(x[perm], causal=True)
torch.allclose(shuffled[4], out_causal[4])    # True: the last token cannot tell
```

`dog chased another` and `another dog chased` look the same to the token that follows them. So position still has to be supplied.

**Note:** the lecture describes its demo as passing the sentence through a pre-trained Llama 3.2. The demo (from the [Hugging Face post](https://huggingface.co/blog/designing-positional-encoding)) only borrows Llama's tokenizer and embedding table. The attention layer is a randomly initialised `nn.MultiheadAttention` with no mask.

## What a positional encoding has to do

The fix used by the first three schemes is the same: build a **positional vector** for each position and add it to the token embedding.

```text
input embedding = token embedding + positional vector
```

The positional vector has the same width `d` as the token embedding, otherwise the two cannot be added. A good one should have:

1. **A different vector for every position**, so identical tokens become distinguishable.
2. **Bounded values, on the same scale as the token embedding**, so position does not drown out meaning.
3. **Smooth, regular changes** from one position to the next, so that "one step further" always looks alike.
4. **A simple relation between positions**: knowing the vector for position `p`, it should be easy to get the one for `p + k`.

The next two sections try the obvious ideas and check them against this list.

## Integer encoding

The simplest idea: use the position number itself, copied into every dimension.

$$
PE\_{\text{int}}(p) = [\\,p,\\; p,\\; \dots,\\; p\\,] \in \mathbb{R}^{d}
$$

With `d = 8`, a `dog` at position 200 and another at position 203 get:

```text
position 200  →  [200, 200, 200, 200, 200, 200, 200, 200]
position 203  →  [203, 203, 203, 203, 203, 203, 203, 203]
```

Requirement 1 is met: the two dogs now have different input embeddings.

### Why it fails

Token embeddings are small numbers clustered around zero. Positions run into the hundreds or thousands. Add the two and the token is gone:

```python
import torch.nn.functional as F

torch.manual_seed(0)
d = 8
cat, plane = torch.randn(2, d) * 0.02       # two unrelated tokens (GPT-2 init: std 0.02)
pos = torch.full((d,), 200.0)               # integer encoding of position 200

cat          # [-0.023, -0.023, -0.005, -0.009,  0.017,  0.014, -0.006, -0.042]
cat + pos    # [199.977, 199.977, 199.995, 199.991, 200.017, 200.014, 199.994, 199.958]

F.cosine_similarity(cat, plane, dim=0)                  # 0.3118: clearly different tokens
F.cosine_similarity(cat + pos, plane + pos, dim=0)      # 1.0000: now indistinguishable
```

- The token vector has length 0.06. The positional vector has length 565.7.
- After the addition, any two tokens at position 200 point in the same direction (cosine similarity 1.0000). The meaning that the embedding was trained to carry has been overwritten.
- The values are **unbounded**: a longer context means larger numbers, and a position the model never saw in training produces values it has never seen.

So requirement 2 fails. The positional values must be bounded, ideally between 0 and 1.

## Binary encoding

Integers are unbounded, but their **bits** are not: every bit is 0 or 1. So write the position in binary, one bit per dimension.

$$
b\_j(p) = \left\lfloor \frac{p}{2^{j}} \right\rfloor \bmod 2 \qquad PE\_{\text{bin}}(p) = [\\,b\_{d-1}(p),\\; \dots,\\; b\_1(p),\\; b\_0(p)\\,]
$$

`b_0` is the least significant bit (LSB), on the right. `b_{d−1}` is the most significant bit (MSB), on the left.

```python
def binary_encoding(pos, d):
    """Bits of `pos`, most significant first, as a list of d zeros and ones."""
    return [(pos >> j) & 1 for j in reversed(range(d))]


for p in (200, 201, 202, 203):
    print(p, binary_encoding(p, 8))
```

```text
200 [1, 1, 0, 0, 1, 0, 0, 0]
201 [1, 1, 0, 0, 1, 0, 0, 1]
202 [1, 1, 0, 0, 1, 0, 1, 0]
203 [1, 1, 0, 0, 1, 0, 1, 1]
```

- Every value is 0 or 1, the same order of magnitude as a token embedding. Requirement 2 is met.
- Every position still gets a different vector. Requirement 1 is met.

### Position and index

Binary encoding makes a pattern visible that every later scheme reuses. There are two variables:

- the **position**: which token (the rows below)
- the **index**: which dimension of the positional vector (the columns)

```text
position   b7 b6 b5 b4 b3 b2 b1 b0
   64       0  1  0  0  0  0  0  0
   65       0  1  0  0  0  0  0  1
   66       0  1  0  0  0  0  1  0
   67       0  1  0  0  0  0  1  1
   68       0  1  0  0  0  1  0  0
   69       0  1  0  0  0  1  0  1
   70       0  1  0  0  0  1  1  0
   71       0  1  0  0  0  1  1  1
   72       0  1  0  0  1  0  0  0
   73       0  1  0  0  1  0  0  1
   74       0  1  0  0  1  0  1  0
   75       0  1  0  0  1  0  1  1
            ▲                    ▲
          slowest             fastest
```

Read down each column:

- `b0` flips at every position: `0 1 0 1 ...`
- `b1` flips every 2 positions.
- `b2` flips every 4 positions.
- `b4` to `b7` do not change at all inside this window.

In general, bit `j` flips every `2^j` positions, so one full cycle takes `2^(j+1)` positions:

| Bit `j` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Flips every | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
| Full cycle | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |

Plotted against position, each bit is a square wave, and each one is half as fast as the bit before it:

<img src="images/binary_encoding_bit_patterns.png" alt="Five stacked square waves against position 0 to 32. Bit 0 flips at every position, bit 1 every 2 positions, bit 2 every 4, bit 3 every 8, bit 4 every 16." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own plot.*

What the two ends of the vector do:

| | Low indexes (`b0`, `b1`, ...) | High indexes (..., `b6`, `b7`) |
|---|---|---|
| Change | fast | slowly |
| Tell apart | neighbouring positions | far-apart regions of the sequence |
| Encoding | **fine-grained** | **coarse** |

**Note:** the lecture numbers the indexes from 1 (index 1 is the LSB) and says index `j` "oscillates every 1, 2, 4, ..., 128 positions". Those numbers are the flip intervals, which are half the period.

### Why it still fails

The values are **discrete**. They jump between 0 and 1 with nothing in between, and that breaks requirements 3 and 4.

**Neighbouring positions are not evenly spaced.** Most steps flip one bit. A step that crosses a power of two flips many:

```python
def hamming(p, q):                       # number of bits that differ
    return bin(p ^ q).count("1")


hamming(126, 127), hamming(127, 128), hamming(128, 129)     # (1, 8, 1)
```

Going from 127 to 128 changes all 8 dimensions, a distance of `√8 = 2.83` between the two vectors. Going from 128 to 129 changes one, a distance of 1. Both are "one step to the right", but to the model they look completely different.

**There is no simple rule from `p` to `p + k`.** Adding `k` in binary means carries rippling through the bits. It is not one fixed operation applied to the vector.

**Note:** the lecture's argument is that discrete jumps make optimisation harder because the positional values are "pre-trained along with the other parameters". Binary and sinusoidal encodings are **fixed** functions of the position. Nothing in them is trained, and nothing is differentiated with respect to position. The solid part of the argument is the one above: the model has to learn from these vectors, and a representation where equal steps look unequal is harder to learn from. (Values that are trained are a different scheme, the [learned positional embedding](../01_journey_of_token.md#step-3-positional-embedding) of GPT-2.)

**Note:** the lecture says a high bit "will not change unless we jump 128 positions". That holds inside one run of 128. A single step across the boundary, such as 127 to 128, flips it.

## From square waves to sine waves

Binary encoding got two things right:

- bounded values
- a spread of speeds, fast dimensions for fine position and slow dimensions for coarse position

It got one thing wrong: the waves are square.

So keep the idea and smooth the waves. Replace each square wave with a sine wave, and keep the rule that every dimension is slower than the one before it. A sine wave is bounded, continuous, and moves by a small, predictable amount at every step.

That is the **sinusoidal positional encoding** of the original Transformer, and it turns out to have one more property that binary has no way to offer: the encoding of `p + k` is a fixed linear function of the encoding of `p`. That is requirement 4, and it is the subject of the [next page](./02_sinusoidal.md).

## Summary

| Requirement | Integer | Binary |
|---|---|---|
| 1. Different vector per position | yes | yes |
| 2. Bounded, same scale as the token embedding | **no** | yes |
| 3. Smooth, regular steps | yes (but huge) | **no**: jumps of 0 or 1, uneven distances |
| 4. Simple relation between `p` and `p + k` | yes (add `k`) | **no** |

**Note:** the lecture presents integer, then binary, then sinusoidal as the order in which the ideas were discovered. It is a teaching order. The 2017 paper went straight to sinusoids.
