# Balancing

Nothing in the [forward pass](./02_forward_pass.md) stops the router from sending almost every token to the same few experts. This page covers the three classic guards against that.

## Why imbalance hurts

Routing feeds on itself. An expert that gets more tokens gets more gradient, becomes better, and so gets chosen even more. Left alone this ends in **routing collapse**: a few experts do everything.

- **Starved experts learn nothing.** Their parameters are dead weight in memory.
- **Favoured experts are overloaded.** They must cover too many kinds of tokens, so they stop being specialists.
- **Compute is uneven.** One expert's batch is huge while others sit idle, which wastes hardware and memory.

The goal: over a batch, every expert should receive a similar share of the tokens.

| Technique | Controls | How |
|---|---|---|
| Auxiliary (importance) loss | sum of routing weights per expert | extra loss term |
| Load balancing loss | number of tokens per expert | extra loss term |
| Capacity factor | maximum tokens per expert | hard cap |

All numbers below use the gating matrix `G` from the previous page:

| Token | E1 | E2 | E3 |
|---|---|---|---|
| `The` | 0 | 0.6 | 0.4 |
| `next` | 0.9 | 0 | 0.1 |
| `day` | 0 | 0.4 | 0.6 |
| `is` | 0.5 | 0 | 0.5 |

```python
import torch

G = torch.tensor([[0.0, 0.6, 0.4],      # The
                  [0.9, 0.0, 0.1],      # next
                  [0.0, 0.4, 0.6],      # day
                  [0.5, 0.0, 0.5]])     # is
```

## Auxiliary loss

### Expert importance

A column of `G` holds the weights one expert received from every token. Its sum is the **expert importance**:

$$
\text{Importance}\_i = \sum\_{t=1}^{T} G\_{t,i}
$$

```text
importance(E1) = 0   + 0.9 + 0   + 0.5 = 1.4
importance(E2) = 0.6 + 0   + 0.4 + 0   = 1.0
importance(E3) = 0.4 + 0.1 + 0.6 + 0.5 = 1.6
```

`E3` matters most, `E2` least. A balanced layer has roughly equal importances.

### Coefficient of variation

To measure how unequal a set of numbers is, use the **coefficient of variation**:

$$
CV = \frac{\text{standard deviation}}{\text{mean}}
$$

- `CV = 0` means all values are equal.
- A larger `CV` means more spread.
- Dividing by the mean makes it independent of scale, so batch size does not matter.

For the example:

```text
mean = (1.4 + 1.0 + 1.6) / 3 = 1.333
std  = 0.249                           (population standard deviation)
CV   = 0.249 / 1.333 = 0.187
```

### The loss

$$
L\_{\text{aux}} = \lambda \cdot CV(\text{Importance})^2 \qquad L\_{\text{total}} = L\_{\text{next token}} + L\_{\text{aux}}
$$

- `λ` is a hyperparameter that sets how much balance matters.
- Here `CV² = 0.035`, so with `λ = 0.01` the term is `0.00035`.
- Gradient descent now pushes the router toward equal importances.

```python
def importance_loss(G, lam=0.01):
    """lam * CV(expert importance)^2        G: (tokens, experts) gating weights"""
    importance = G.sum(dim=0)
    cv = importance.std(unbiased=False) / importance.mean()
    return lam * cv ** 2


G.sum(dim=0)                    # tensor([1.4000, 1.0000, 1.6000])   the importances
importance_loss(G).item()       # 0.00035   = 0.01 × 0.035
```

`unbiased=False` gives the population standard deviation used in the hand calculation.

This loss comes from the 2017 Sparsely-Gated MoE paper.

## Load balancing loss

### Equal importance is not equal load

Importance sums *weights*. It says nothing about how many *tokens* an expert handles.

| Token | E1 | E2 |
|---|---|---|
| 1 | 1.0 | 0.25 |
| 2 | 0 | 0.25 |
| 3 | 0 | 0.25 |
| 4 | 0 | 0.25 |
| **Importance** | **1.0** | **1.0** |
| **Tokens received** | **1** | **4** |

Both experts have importance 1.0, so the auxiliary loss is zero. But `E2` processes four times as many tokens as `E1`: one token routed with high confidence against four routed with low confidence. (The rows do not sum to 1. It is only an illustration.)

Compute and memory follow the token count, so the token count needs its own control.

### Two quantities per expert

$$
P\_i = \frac{1}{T} \sum\_{t=1}^{T} p\_i(x\_t) \qquad f\_i = \frac{1}{T} \sum\_{t=1}^{T} \mathbb{1}\big[\text{token } t \text{ is dispatched to expert } i\big]
$$

**`P_i`: the share of routing probability given to expert `i`.** `p_i(x_t)` is the router's weight for expert `i` on token `t`. With the gating matrix it is the importance divided by the number of tokens.

```text
P1 = 1.4 / 4 = 0.35
P2 = 1.0 / 4 = 0.25
P3 = 1.6 / 4 = 0.40        (sums to 1)
```

**`f_i`: the fraction of tokens dispatched to expert `i`.** Send each token to its top-weighted expert and count.

```text
The  → E2
next → E1
day  → E3
is   → E1      (tie between E1 and E3, pick one)

f1 = 2/4 = 0.50
f2 = 1/4 = 0.25
f3 = 1/4 = 0.25            (sums to 1)
```

> **Note:** this is the Switch Transformer's definition, and Switch sends each token to a single expert (top-1). With top-k routing, as in the running example and in DeepSeekMoE, count every (token, expert) assignment instead. The example has 8 assignments (4 tokens × 2 experts), split 2, 2, 4, so `f = (0.25, 0.25, 0.50)`. That version shows `E3` as the busiest expert and gives `Σ f·P = 0.35`, so `L_balance = 0.0105`.

### The loss

$$
L\_{\text{balance}} = \lambda \cdot N \cdot \sum\_{i=1}^{N} f\_i \\, P\_i
$$

`N` is the number of experts. For the example, with `λ = 0.01`:

```text
Σ f·P     = 0.50·0.35 + 0.25·0.25 + 0.25·0.40 = 0.3375
L_balance = 0.01 × 3 × 0.3375 = 0.0101
```

```python
def load_balancing_loss(probs, indices, lam=0.01):
    """lam * N * sum(f_i * P_i)

    probs:    (tokens, experts)  routing weights, differentiable
    indices:  (tokens, k)        the experts each token is dispatched to
    """
    n = probs.size(-1)
    P = probs.mean(dim=0)  # share of routing probability
    f = torch.bincount(indices.flatten(), minlength=n) / indices.numel()  # share of assignments
    return lam * n * (f * P).sum()


top1 = torch.tensor([[1], [0], [2], [0]])              # The→E2, next→E1, day→E3, is→E1
top2 = torch.tensor([[1, 2], [0, 2], [1, 2], [0, 2]])  # both experts of every token

load_balancing_loss(G, top1)        # tensor(0.0101)   the Switch definition, top-1
load_balancing_loss(G, top2)        # tensor(0.0105)   counting every assignment
```

### Why minimising it balances the load

Compare two extremes with 2 experts and 4 tokens:

| | `f` | `P` | `Σ f·P` |
|---|---|---|---|
| All tokens to `E1` | (1, 0) | (1, 0) | 1.0 |
| Even split | (0.5, 0.5) | (0.5, 0.5) | 0.5 |

The collapsed case scores higher, so the loss punishes it.

In general `f` and `P` rise and fall together, because an expert with high routing probability also wins more tokens. So `Σ f·P` behaves like a sum of squares, which is smallest when every term equals `1/N`:

```text
uniform:   Σ f·P = N · (1/N · 1/N) = 1/N
collapsed: Σ f·P = 1
```

The factor `N` rescales the loss so that perfect balance always gives `λ`, whatever the number of experts.

**How the gradient works.** `f_i` is a count, so it has no gradient. Only `P_i` is differentiable. The gradient of the loss with respect to a token's routing weight for expert `i` is proportional to `f_i`:

```python
probs = G.clone().requires_grad_()
load_balancing_loss(probs, top2, lam=1.0).backward()
probs.grad[0]                       # tensor([0.1875, 0.1875, 0.3750])   = N × f / T
```

`E3` receives half of all assignments, so its routing weights get twice the push downwards of the other two. The busier an expert, the harder its probability is pushed down.

> **Note:** this loss is from the Switch Transformer, where `P_i` is the mean of the full router softmax before top-k masking. The lecture computes it from the masked weights, which gives the same intuition.

### Auxiliary loss vs load balancing loss

| | Auxiliary loss | Load balancing loss |
|---|---|---|
| Looks at | importance only | importance *and* token count |
| Formula | `λ · CV(importance)²` | `λ · N · Σ f_i · P_i` |
| Ensures | experts get equal total weight | experts get equal numbers of tokens |
| Misses | uneven token counts | (covers both) |

### What it does to a real model

The small MoE language model of the [code page](./05_code.md#the-full-model) (8 blocks, 8 experts per block, 2 active per token, tiny Shakespeare) trained twice for 2,000 steps: once as is, once with `L_balance` added for every block (`λ = 0.01`). A fair share is `1/8 = 12.5%` of the assignments.

| After 2,000 steps | No balancing loss | With `L_balance` |
|---|---|---|
| Busiest expert, average over the 8 blocks | 31.4% | 14.1% |
| Idlest expert, average over the 8 blocks | 1.5% | 10.2% |
| Busiest ÷ idlest, per block | 10× to 700× | 1.2× to 1.5× |
| Validation loss | 1.776 | 1.784 |

The shares of the 8 experts in the last block:

```text
no balancing loss    [ 17.9   2.5  38.7  20.2   6.3  12.5   1.6   0.2 ]  %
with L_balance       [ 13.9  10.9  13.9  13.5  12.2  13.4  10.3  11.9 ]  %
```

- Without the loss, one expert takes 39% of the tokens and another 0.2%. Three of the eight experts together receive about 4%, so more than a third of the layer's expert parameters is almost unused.
- With the loss, every expert stays between 10% and 14%.
- In this small experiment the balance cost almost nothing in validation loss. At scale the two goals do pull against each other, which is the [catch](#the-catch) below.

## Capacity factor

Both losses only *encourage* balance. The capacity factor *enforces* a limit.

$$
\text{expert capacity} = \frac{\text{tokens per batch}}{\text{number of experts}} \times \text{capacity factor}
$$

```text
tokens per batch = batch size × sequence length × top_k
```

- **Expert capacity** is the maximum number of tokens one expert may process in a batch.
- `top_k` is in the token count because each token is sent to `k` experts, so it occupies `k` slots. Switch itself routes top-1, so its formula has no `top_k`. The factor generalises it to top-k routing.

Example: 1000 tokens per batch, 4 experts.

| Capacity factor | Expert capacity | Meaning |
|---|---|---|
| 1.0 | 250 | Exactly a fair share. Any imbalance overflows. |
| 1.25 | 312 | 25% slack for imbalance. |
| 2.0 | 500 | An expert may take double its share. |
| < 1.0 | < 250 | Not enough room for all tokens. Some must be dropped. |

<img src="images/switch_capacity_factor.svg" alt="Six tokens are routed to three experts, each on its own device. With capacity factor 1.0 each expert has 2 slots: three tokens want expert 1, so one overflows and is dropped (red dashed arrow), while expert 3 has an empty slot. With capacity factor 1.5 each expert has 3 slots: all tokens fit, but three slots stay empty." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: Fedus et al., [Switch Transformers](https://arxiv.org/abs/2101.03961), Figure 3. Coloured slots are filled, white slots are wasted capacity.*

- Tokens beyond an expert's capacity are **dropped**: that expert does not process them. The token still moves on through the residual connection.
- Typical values are between 1 and 2. Higher wastes memory and lets one expert dominate again. Lower drops more tokens.
- The 4-token example has 8 slots over 3 experts, a fair share of 2.67 each. With a cap of 3, no expert could take all four tokens the way `E3` does.

```python
def expert_capacity(tokens_per_batch, num_experts, capacity_factor, top_k=1):
    return int(tokens_per_batch * top_k / num_experts * capacity_factor)


def apply_capacity(indices, num_experts, capacity):
    """Keep at most `capacity` tokens per expert, first come first served.

    indices: (tokens, k) chosen experts. Returns a same-shape mask, False = dropped.
    """
    keep = torch.zeros_like(indices, dtype=torch.bool)
    for i in range(num_experts):
        slots = (indices == i).nonzero()        # (token, slot) pairs of expert i
        keep[tuple(slots[:capacity].T)] = True  # the first `capacity` stay
    return keep


[expert_capacity(1000, 4, cf) for cf in (1.0, 1.25, 2.0)]       # [250, 312, 500]

capacity = expert_capacity(4, num_experts=3, capacity_factor=1.25, top_k=2)     # 3
apply_capacity(top2, num_experts=3, capacity=capacity)
```

```text
tensor([[ True,  True],         The:   E2 and E3
        [ True,  True],         next:  E1 and E3
        [ True,  True],         day:   E2 and E3
        [ True, False]])        is:    E1 only. E3 was full, so `is` is dropped there
```

Dropping tokens loses information, so it is a last resort. DeepSeek-V3 states that it drops no tokens, in training or inference.

## What MoE buys once balanced

With 32 to 128 experts, the Switch Transformer reached the quality of its dense baseline up to about 7× faster in training time, at the **same compute per token**. Each token still runs one FFN-sized expert, so a step costs about the same. The gain comes from the extra parameters: the model is much larger, but only a small part of it runs for any one token.

## The catch

Both loss terms are added to the language-modelling loss, so they compete with it. [DeepSeek's answer](./04_deepseek.md) is to balance the load without any loss term.
