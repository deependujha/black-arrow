# Self-attention

Self-attention turns a matrix of input embeddings into a matrix of context vectors in four steps. This page walks through each step with real numbers, explains why the scores are divided by `√d_k`, and ends with the code.

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V
$$

<img src="images/self_attention_matrix_formula.png" alt="The self-attention formula drawn with matrices: softmax of Q times K-transpose divided by the square root of d_k, multiplied by V, gives the output Z" style="background: #fff; padding: 8px; border-radius: 6px; max-width: 560px;">

*Image: [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) (CC BY-NC-SA 4.0).*

## Setup

- 5 tokens: `the`, `next`, `day`, `is`, `bright`
- `d_in = 8`: each input embedding has 8 numbers
- `d_out = 4`: each query, key, value, and context vector has 4 numbers

The input `X` is a `5 × 8` matrix, one row per token.

`d_out` is a free choice. It is 4 here only to show that it can differ from `d_in`. In real models the attention layer as a whole returns the same width it received (768 in, 768 out for GPT-2 small).

In code:

```python
import torch

torch.manual_seed(235)
tokens = ["the", "next", "day", "is", "bright"]
X = torch.randn(5, 8)                       # input embeddings: 5 tokens, d_in = 8
W_Q, W_K, W_V = torch.randn(3, 8, 4) * 0.5  # three projection matrices, each d_in × d_out
```

The embeddings and the weights are random. Nothing is trained. Running the code on this page reproduces every number of the worked example, here and on the next two pages.

## The pipeline

```text
X (5×8)
  │  × W_Q, W_K, W_V  (each 8×4)          1. project
  ▼
Q (5×4)   K (5×4)   V (5×4)
  │  Q · Kᵀ
  ▼
scores (5×5)                              2. one score per (query, key) pair
  │  ÷ √d_k, then softmax per row
  ▼
weights (5×5)                             3. each row sums to 1
  │  · V
  ▼
Z (5×4)                                   4. context vectors
```

### 1. Queries, keys, values

Three trainable matrices, each of shape `d_in × d_out` (`8 × 4`):

```text
Q = X · W_Q        (5×8) · (8×4) = (5×4)
K = X · W_K        (5×8) · (8×4) = (5×4)
V = X · W_V        (5×8) · (8×4) = (5×4)
```

```python
Q, K, V = X @ W_Q, X @ W_K, X @ W_V             # each (5, 4)
```

- Row `i` of each result belongs to token `i`.
- So every token now has three vectors, one per role: its **query** (used when it is looking), its **key** (used when it is being looked at), and its **value** (what it contributes).
- The matrices start random and are trained by backpropagation along with the rest of the model.
- From here on, `X` is not used again. Everything happens with `Q`, `K`, `V`.

#### What query, key, and value signify

The three vectors are three views of the same token, and together they work like a search engine:

| | The question it answers | Searching for a video |
|---|---|---|
| **Query** | "What am I looking for?" | the text you type in the search bar |
| **Key** | "What can I offer?" | the title and tags attached to every video |
| **Value** | "What information do I actually carry?" | the video itself, which you get once a match is found |

- The **query** belongs to the token that is seeking context. It is a search request sent to every token in the sequence.
- The **key** is a label attached to each token. The query is compared against every key to find out which tokens are relevant.
- The **value** is the content. Once query and keys have decided how much attention each token gets, the values are what is actually pulled in and combined.

In a sentence:

```text
The animal didn't cross the street because it was too tired
```

1. Processing `it`, the model builds a query that amounts to "who or what do I refer to?".
2. Every token offers its key. The key of `animal` matches the query well and gets a high score. The key of `street` matches poorly and gets a low one.
3. The scores decide the mix: mostly the **value** of `animal` is pulled into the new representation of `it`.

The [picture further down](#what-trained-attention-looks-like) shows exactly this in a trained model.

A search engine returns the best match. Attention is a **soft** lookup: every key matches to some degree, and the result is a blend of all the values, weighted by how well each key matched.

### 2. Attention scores

```text
scores = Q · Kᵀ        (5×4) · (4×5) = (5×5)
```

```python
scores = Q @ K.T                                # (5, 5)
```

`K` is transposed so the shapes line up. Entry `[i, j]` is the dot product of query `i` with key `j`.

This dot product `q · k` is the **attention score**. Other names for the same thing: **alignment score** (from the translation papers) and **attention logit** (because it is the raw input to a softmax). It measures how well a query and a key line up: the higher the score, the more relevant that key is to that query.

- **Row `i`** = token `i` is the query. The row holds its scores against every key.
- **Column `j`** = token `j` is the key.

For our example:

| query ↓ / key → | the | next | day | is | bright |
|---|---|---|---|---|---|
| **the** | −1.92 | −2.61 | −0.53 | 3.38 | −5.24 |
| **next** | 1.05 | −0.41 | 3.99 | 2.08 | −7.68 |
| **day** | 1.20 | −0.37 | 2.28 | 2.20 | −4.45 |
| **is** | 0.93 | 1.20 | −1.22 | −0.92 | 2.52 |
| **bright** | 0.15 | 0.80 | 0.52 | −1.05 | −1.58 |

Read row 2: when `next` is the query, its highest score is with `day` (3.99).

Two things to notice:

- **The matrix is not symmetric.** `next → day` is 3.99 but `day → next` is −0.37. That is the effect of using different matrices for queries and keys.
- **Scores are not weights yet.** They can be negative and a row does not sum to anything meaningful. We cannot say "`next` gives 40% of its attention to `day`".

### 3. Attention weights

We want each row to behave like a pie chart: every entry between 0 and 1, and the row summing to 1. Then row `i` reads as "token `i` spends this fraction of its attention on each token".

Two operations get us there:

```text
weights = softmax(scores / √d_k)        applied to each row separately
```

```python
d_k = K.shape[-1]                               # 4
weights = torch.softmax(scores / d_k ** 0.5, dim=-1)
weights.sum(dim=-1)                             # [1, 1, 1, 1, 1]
```

**Softmax** turns a row of numbers into positive numbers that sum to 1:

$$
\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_j e^{x_j}}
$$

**Scaling** divides every score by `√d_k` first, where `d_k` is the dimension of a key vector. Here `d_k = 4`, so we divide by 2. The [next section](#why-divide-by-d_k) explains why.

Row `next`, step by step:

```text
scores        [ 1.05  −0.41   3.99   2.08  −7.68 ]
÷ 2           [ 0.53  −0.20   2.00   1.04  −3.84 ]
softmax       [ 0.13   0.06   0.58   0.22   0.00 ]      sums to 1
```

The full weight matrix:

| query ↓ / key → | the | next | day | is | bright |
|---|---|---|---|---|---|
| **the** | 0.06 | 0.04 | 0.11 | 0.78 | 0.01 |
| **next** | 0.13 | 0.06 | 0.58 | 0.22 | 0.00 |
| **day** | 0.20 | 0.09 | 0.35 | 0.34 | 0.01 |
| **is** | 0.20 | 0.23 | 0.07 | 0.08 | 0.43 |
| **bright** | 0.22 | 0.30 | 0.26 | 0.12 | 0.09 |

Now row 2 has a clear reading: `next` puts 58% of its attention on `day`, 22% on `is`, 13% on `the`, and so on.

| | Attention scores | Attention weights |
|---|---|---|
| Computed as | `Q · Kᵀ` | `softmax(scores / √d_k)` |
| Range | any real number | 0 to 1 |
| Row sum | anything | exactly 1 |

### 4. Context vectors

The values come in only now.

```text
Z = weights · V        (5×5) · (5×4) = (5×4)
```

```python
Z = weights @ V                                 # (5, 4): one context vector per token
```

Row `i` of `Z` is the **weighted sum of all value vectors**, using row `i` of the weights:

```text
Z[next] = 0.13·V[the] + 0.06·V[next] + 0.58·V[day] + 0.22·V[is] + 0.00·V[bright]
```

With the actual numbers:

```text
          weight      value vector
the        0.13  ×  [  0.61   1.78   2.19   0.27 ]
next       0.06  ×  [ −0.29   0.11   2.26   0.06 ]
day        0.58  ×  [  1.58   0.40  −0.51   0.55 ]
is         0.22  ×  [ −0.97   1.78   1.26   0.13 ]
bright     0.00  ×  [ −1.40  −1.70   2.35  −1.66 ]
                    ────────────────────────────────
Z[next]          =  [  0.76   0.87   0.43   0.38 ]
```

More than half of `Z[next]` comes from `day`'s value vector, because `day` got most of the weight. `bright` contributes nothing. That is the whole mechanism: **each token's output is a blend of every token's value, in proportion to the attention weights.**

**Why a separate value vector?** The key decides *whether* a token gets attention. The value decides *what it hands over* once it does. Those are different jobs, so they get different projections.

### The four steps for one token

The same computation written for a single token `i`, which is the form the later pages build on:

$$
z_i = \sum_{j} \alpha_{ij} \\, v_j \qquad \alpha_{ij} = \frac{\exp\big(q_i \cdot k_j / \sqrt{d_k}\big)}{\sum_{l} \exp\big(q_i \cdot k_l / \sqrt{d_k}\big)} \qquad q_i = x_i W_Q \quad k_j = x_j W_K \quad v_j = x_j W_V
$$

`α_ij` is the attention weight: how much of token `j` goes into token `i`.

## Why divide by √d_k

There are two ways to see it. They are the same argument from two sides.

### Softmax gets "peaky" on large inputs

Softmax exaggerates differences, and the larger the inputs, the more it exaggerates:

```text
x      = [ 0.1  −0.2   0.3  −0.2   0.5 ]   softmax → [ 0.19  0.14  0.24  0.14  0.29 ]
x × 8  = [ 0.8  −1.6   2.4  −1.6   4.0 ]   softmax → [ 0.03  0.00  0.16  0.00  0.80 ]
```

Same numbers, same order, only the scale changed. With large inputs, almost all the weight lands on one entry.

Our example shows it too. For the row `next`:

```python
torch.softmax(scores[1], dim=-1)                # without scaling
torch.softmax(scores[1] / 2, dim=-1)            # with scaling
```

```text
without scaling    [ 0.04  0.01  0.82  0.12  0.00 ]      82% on one token
with scaling       [ 0.13  0.06  0.58  0.22  0.00 ]      attention is spread out
```

A peaky softmax is bad for training:

- The token attends to a single key and ignores the rest.
- When softmax is saturated, its gradients are close to zero, so the weights stop learning.

### The scores grow with the dimension

A dot product is a **sum** of `d_k` terms. The more terms you add up, the more the total swings.

Dice make this concrete:

| | Mean | Variance |
|---|---|---|
| One die | 3.5 | 2.9 |
| Sum of 100 dice | 350 | 292 |

Each die adds its own variance to the total. A dot product over `d_k` dimensions behaves the same way: if the components of the query and key are independent with mean 0 and variance 1, then

$$
\text{Var}(q \cdot k) = d_k
$$

Dividing by `√d_k` divides the variance by `d_k`, which brings it back to 1 whatever the dimension.

An experiment with 100,000 random query-key pairs confirms it:

```python
torch.manual_seed(0)
for d_k in (5, 100):
    q, k = torch.randn(2, 100_000, d_k)
    dots = (q * k).sum(dim=-1)                  # 100,000 dot products
    print(d_k, round(dots.var().item(), 2), round((dots / d_k ** 0.5).var().item(), 2))
```

| `d_k` | Variance of `q · k` | Variance of `q · k / √d_k` |
|---|---|---|
| 5 | 5.00 | 1.00 |
| 100 | 99.97 | 1.00 |

**Note:** the lecture says the variance scales with the *square root* of the dimension. As the table shows, the variance scales with the dimension itself. It is the **standard deviation** that scales with the square root, and that is why the divisor is `√d_k` and not `d_k`.

So scaling keeps the scores in the same range for every model size. Without it, a model with 128-dimensional keys would start training with a far peakier softmax than one with 4-dimensional keys.

## Properties worth knowing

- **Everything is computed at once.** There is no loop over tokens. The whole layer is a few matrix multiplications, which is exactly what GPUs are good at. An RNN has to go token by token.
- **Any two tokens are one step apart.** Token 1 and token 1,000 interact directly. In an RNN the information has to survive 999 hops.
- **Cost grows with the square of the length.** The score matrix is `n × n`. Doubling the context makes attention 4× more expensive. This is the price of the previous point.
- **It has no sense of order.** Shuffle the input rows and the output rows are shuffled the same way, with identical values. Nothing in the math knows which token came first. This is why position has to be injected separately, with a [positional encoding](../positional_encoding/intro.md).
- **Parameters:** three matrices of `d_in × d_out`. The softmax and the scaling have none.

## Code

The four steps as a PyTorch module:

```python
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)

    def forward(self, x):                                   # x: (n, d_in)
        queries = self.W_query(x)                           # (n, d_out)
        keys = self.W_key(x)                                # (n, d_out)
        values = self.W_value(x)                            # (n, d_out)

        scores = queries @ keys.T                           # (n, n)
        weights = torch.softmax(scores / keys.shape[-1] ** 0.5, dim=-1)
        return weights @ values                             # (n, d_out)
```

```python
x = torch.randn(5, 8)               # 5 tokens, d_in = 8
attn = SelfAttention(d_in=8, d_out=4)
attn(x).shape                       # torch.Size([5, 4])
```

- **`nn.Linear(..., bias=False)`** is a plain matrix multiplication: `W_query(x)` computes `x · W_Q`. It is used instead of a raw `nn.Parameter` because `nn.Linear` comes with a sensible weight initialisation.
- **`dim=-1`** applies softmax along each row, so each query's weights sum to 1.
- **`keys.shape[-1]`** is `d_k`.

Given the weights of the worked example, the module returns the same `Z`:

```python
with torch.no_grad():
    attn.W_query.weight.copy_(W_Q.T)  # nn.Linear stores its matrix as (out, in), hence .T
    attn.W_key.weight.copy_(W_K.T)
    attn.W_value.weight.copy_(W_V.T)

torch.allclose(attn(X), Z, atol=1e-6)       # True
```

## What trained attention looks like

In a trained model the weights carry meaning. Below, one attention head of a trained transformer is processing the word `it`:

<img src="images/self_attention_it_visualization.png" alt="Attention weights for the query token 'it' in the sentence 'The animal didn't cross the street because it was too tired'. The strongest lines go to 'The' and 'animal'." style="background: #fff; padding: 8px; border-radius: 6px; max-width: 420px;">

*Image: [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) (CC BY-NC-SA 4.0), made with the Tensor2Tensor notebook.*

The darkest lines from `it` go to `The animal`. The model has worked out what the pronoun refers to and folds that information into `it`'s context vector.

## What is still missing

This version of self-attention lets every token see every other token, including the ones **after** it. Look at row `the` in the weight table: it puts 78% of its attention on `is`, a token that comes three positions later.

For a model whose job is to predict the next token, that is cheating. [Causal attention](./03_causal_attention.md) fixes it.
