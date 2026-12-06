# DeepSeek's MoE

DeepSeek did not invent MoE. It found three weaknesses in the standard design and fixed each one.

| Innovation | Fixes | Introduced in |
|---|---|---|
| Fine-grained expert segmentation | Knowledge hybridity | DeepSeekMoE (Jan 2024) |
| Shared expert isolation | Knowledge redundancy | DeepSeekMoE (Jan 2024) |
| Auxiliary-loss-free load balancing | Balance loss hurting model quality | DeepSeek-V3 (Dec 2024) |

DeepSeek-V2 uses the first two. DeepSeek-V3 uses all three.

<img src="images/deepseekmoe_three_designs.svg" alt="Three MoE layers side by side. (a) Conventional top-2 routing: a router picks 2 of N large experts. (b) Fine-grained expert segmentation: 2N smaller experts, the router picks 4. (c) Shared expert isolation: one expert is always active for every token and bypasses the router, which picks 3 of the remaining experts." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: Dai et al., [DeepSeekMoE](https://arxiv.org/abs/2401.06066), Figure 2. The number of expert parameters and the compute per token are the same in all three.*

## Two problems with few experts

Older MoE models used a small number of large experts, typically 8 or 16 per layer. The DeepSeekMoE paper names two consequences.

**Knowledge hybridity.** With few experts, each one receives very different kinds of tokens. It has to pack unrelated knowledge into one set of parameters, so it becomes a generalist instead of a specialist.

**Knowledge redundancy.** Tokens sent to different experts often need the same common knowledge, such as basic grammar. Every expert ends up learning its own copy, which wastes parameters.

Both work against the goal in the paper's title: *ultimate expert specialization*.

## Fine-grained expert segmentation

**Fix for hybridity: use many small experts instead of a few large ones.**

Split each expert into `m` smaller ones:

- hidden dimension of each expert shrinks to `1/m`
- number of experts grows from `N` to `m·N`
- number of active experts grows from `K` to `m·K`

```text
Before:  N = 16 experts,  K = 2 active,  hidden size h
After:   m = 4
         64 experts,      8 active,      hidden size h/4
```

Total parameters and compute per token stay the same: `m` times as many experts, each `1/m` the size.

The layer's formula keeps its shape, only the counts change. For token `t` with input `u_t`:

$$
h\_t = \sum\_{i=1}^{mN} g\_{i,t} \\, \text{FFN}\_i(u\_t) + u\_t \qquad g\_{i,t} = \begin{cases} s\_{i,t} & \text{if } s\_{i,t} \text{ is among the } mK \text{ largest} \\\\ 0 & \text{otherwise} \end{cases}
$$

| Symbol | Meaning |
|---|---|
| `u_t` | the input of the MoE layer for token `t`. The `+ u_t` is the skip connection |
| `s_{i,t}` | the **affinity** of token `t` for expert `i`: the router's score |
| `g_{i,t}` | the **gate**: the affinity if the expert is chosen, otherwise 0 |

What changes is how finely knowledge can be divided:

- More experts means each one can cover a narrower slice of knowledge.
- A token is served by a *combination* of small experts, and there are far more combinations to choose from.

```python
import math

math.comb(16, 2)        # 120             ways to pick 2 experts of 16
math.comb(64, 8)        # 4,426,165,368   ways to pick 8 experts of 64
```

## Shared expert isolation

**Fix for redundancy: set aside a few experts that every token uses.**

Experts are split into two groups:

| | Shared experts | Routed experts |
|---|---|---|
| Active for | every token | only tokens routed to them |
| Selected by | nothing, always on | router, top-k |
| Sparse | no | yes |
| Learn | common knowledge | specialised knowledge |

```text
                 token
                   │
        ┌──────────┴──────────┐
        │                     ▼
        │                  router
        │             (top-k of routed)
        ▼                     │
   ┌─────────┐     ┌──────┬───┴──┬──────┐
   │ shared  │     ▼      ▼      ▼      ▼
   │ expert  │   ┌────┐ ┌────┐ ┌────┐ ┌────┐
   └────┬────┘   │ R1 │ │ R2 │ │ R3 │ │ R4 │ ...
        │        └────┘ └─┬──┘ └────┘ └─┬──┘
        │          off    │     off     │
        └────────► (+) ◄──┴─────────────┘
                    │
                    ▼
                  output
```

Because the shared experts hold the common knowledge, the routed experts do not need their own copies and are free to specialise.

The output is a plain sum: shared experts unweighted, routed experts weighted by their gates, plus the skip connection. With `N_s` shared and `N_r` routed experts:

$$
h\_t = u\_t + \sum\_{i=1}^{N\_s} \text{FFN}^{(s)}\_i(u\_t) + \sum\_{i=1}^{N\_r} g\_{i,t} \\, \text{FFN}^{(r)}\_i(u\_t)
$$

To keep compute constant, each shared expert replaces one routed slot. With `N_s` shared experts, the router picks `m·K − N_s` routed experts.

### The three designs side by side

All three have the same expert parameters and the same compute per token.

| Design | Experts | Active per token |
|---|---|---|
| Conventional top-2 | 16 routed | 2 routed |
| + fine-grained | 64 routed | 8 routed |
| + shared (DeepSeekMoE) | 1 shared + 63 routed | 1 shared + 7 routed |

## Auxiliary-loss-free load balancing

### The problem with a balance loss

The [load balancing loss](./03_balancing.md#load-balancing-loss) is added to the training loss:

$$
L\_{\text{total}} = L\_{\text{next token}} + \lambda \cdot N \cdot \sum\_{i} f\_i P\_i
$$

The two terms want different things. One measures how well the model predicts the next token. The other measures how evenly tokens are spread. Their gradients interfere.

| `λ` | Effect |
|---|---|
| Too small | Balance term is ignored. Experts are used unevenly, routing may collapse. |
| Too large | Balance term dominates. Next-token prediction gets worse. |

There is no good setting, only a trade-off: better balance costs model quality.

### The idea

Drop the loss term. Balance the load by nudging the router's scores directly, with a per-expert **bias** that is not trained by gradient descent.

### The mechanism

Use the same gating matrix as before:

| Token | E1 | E2 | E3 |
|---|---|---|---|
| `The` | 0 | 0.6 | 0.4 |
| `next` | 0.9 | 0 | 0.1 |
| `day` | 0 | 0.4 | 0.6 |
| `is` | 0.5 | 0 | 0.5 |

**1. Count the load of each expert**, the number of tokens routed to it.

```text
load(E1) = 2      load(E2) = 2      load(E3) = 4
```

**2. Compute the average load.**

```text
average = (2 + 2 + 4) / 3 = 2.67
```

The total is 8 because 4 tokens each go to 2 experts.

**3. Compute the load violation** of each expert: average load minus its own load.

```text
E1: 2.67 − 2 = +0.67    underloaded
E2: 2.67 − 2 = +0.67    underloaded
E3: 2.67 − 4 = −1.33    overloaded
```

**4. Update each expert's bias.** Every bias starts at 0.

$$
b\_i \leftarrow b\_i + \gamma \cdot \text{sign}\big(\overline{\text{load}} - \text{load}\_i\big)
$$

`γ` is a small constant, the **bias update speed**. Only the sign of the violation is used, so every update is a step of fixed size.

```text
E1: b1 ← b1 + γ      underloaded, raise
E2: b2 ← b2 + γ      underloaded, raise
E3: b3 ← b3 − γ      overloaded,  lower
```

**5. Add the bias to the router scores** on the next step, before top-k.

```text
scores[t, i] + b_i    →    top-k    →    selected experts
```

- `E3`'s scores drop, so it wins top-k less often and receives fewer tokens.
- `E1` and `E2`'s scores rise, so they receive more.

This repeats every training step. It is a feedback loop: whichever expert is overloaded is pushed down a little, until loads even out.

Steps 1 to 4 in code:

```python
import torch

load = torch.tensor([2.0, 2.0, 4.0])                # tokens routed to E1, E2, E3
violation = load.mean() - load                      # [ 0.67,  0.67, -1.33]
gamma = 0.001
bias = torch.zeros(3) + gamma * torch.sign(violation)
bias                                                # [ 0.001,  0.001, -0.001]
```

### The gate in DeepSeek-V3

V3 writes the whole gate as three formulas. `e_i` is the router's weight vector for expert `i`, which the paper calls its **centroid**:

$$
s\_{i,t} = \text{Sigmoid}(u\_t \cdot e\_i) \qquad g^{\prime}\_{i,t} = \begin{cases} s\_{i,t} & \text{if } s\_{i,t} + b\_i \text{ is among the } K\_r \text{ largest of } \\{ s\_{j,t} + b\_j \\} \\\\ 0 & \text{otherwise} \end{cases} \qquad g\_{i,t} = \frac{g^{\prime}\_{i,t}}{\sum\_{j} g^{\prime}\_{j,t}}
$$

Three things to read off:

- The affinity is a **sigmoid** per expert, not a softmax across experts. Each expert is scored on its own.
- The bias appears **only in the condition**. It decides which experts are chosen. The gate value that multiplies an expert's output comes from the original score `s`, without the bias.
- The gates are normalised over the **chosen** experts, so they sum to 1.

```python
def deepseek_v3_gate(u, centroids, bias, top_k):
    """u: (tokens, d) inputs. centroids: (experts, d) router weights. bias: (experts,).

    Returns the gate of each chosen expert, and which experts were chosen.
    """
    scores = torch.sigmoid(u @ centroids.T)                # s: affinity of each token to each expert
    indices = (scores + bias).topk(top_k, dim=-1).indices  # the bias only decides WHO is chosen
    chosen = scores.gather(-1, indices)                    # gate values use the ORIGINAL scores
    gates = chosen / chosen.sum(dim=-1, keepdim=True)      # normalise over the chosen experts
    return gates, indices
```

### Watching it balance

A router that is deliberately broken: it strongly prefers expert 0 and avoids expert 1. No loss, no gradient, only the bias update:

```python
torch.manual_seed(0)
num_experts, top_k, d, tokens = 16, 4, 32, 1024
centroids = torch.randn(num_experts, d) * 0.3
centroids[0] += 0.25                  # a router that strongly prefers expert 0 ...
centroids[1] -= 0.25                  # ... and avoids expert 1
bias = torch.zeros(num_experts)
gamma = 0.01                          # bias update speed

for step in range(401):
    u = torch.randn(tokens, d) + 0.5  # a fresh batch of tokens
    gates, indices = deepseek_v3_gate(u, centroids, bias, top_k)
    load = torch.bincount(indices.flatten(), minlength=num_experts).float()
    if step in (0, 50, 400):
        print(f"step {step:3d}: busiest {int(load.max()):4d}   idlest {int(load.min()):4d}")
    bias += gamma * torch.sign(load.mean() - load)  # overloaded: down, underloaded: up
```

```text
step   0: busiest  868   idlest   20
step  50: busiest  277   idlest  223
step 400: busiest  302   idlest  226
```

A fair share is `1024 × 4 / 16 = 256` tokens. Within 50 steps the busiest expert drops from 868 to 277 and the idlest rises from 20 to 223.

<img src="images/loss_free_balancing_convergence.png" alt="Line chart over 400 training steps. The busiest expert starts at 868 tokens and falls to about 300 within 40 steps. The idlest expert starts at 20 tokens and rises to about 220. Both then stay close to the fair share of 256 tokens." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: own plot of the run above.*

The loads do not settle exactly on 256. Every update moves a bias by the fixed step `γ`, so they keep wobbling around the target. A smaller `γ` wobbles less and converges more slowly.

### Why it works better

- No balance term in the loss, so **no interfering gradients**. The loss is pure next-token prediction.
- Balance is still enforced, by the bias.

DeepSeek reported both better model quality *and* better load balance than with an auxiliary loss, where previously one had to be traded for the other.

> **Note:** details from the V3 paper that the lecture skips.
>
> - V2 computed the affinity with a softmax over all experts and used it as the gate without renormalising. The sigmoid and the normalisation over the chosen experts are new in V3.
> - V3 still keeps a tiny *sequence-wise* balance loss, `α · Σ f_i P_i` with `α = 0.0001`, to prevent extreme imbalance inside a single sequence. So it is nearly, not completely, loss-free.
> - V3 used `γ = 0.001` for most of training and `γ = 0` (frozen biases) for the last 500B tokens.
> - The method was first published separately as [Loss-Free Balancing](https://arxiv.org/abs/2410.19133) (Oct 2024).
> - The released code adds two things on top: each token may only use experts from 4 of 8 groups (to limit communication between machines), and the gates are multiplied by a constant `route_scale = 2.5`.

## Results

### Fewer active parameters, same quality

From the DeepSeekMoE paper, at the 2B-parameter scale (GShard ×1.5 is deliberately 1.5× larger):

| Model | Experts | Active experts | Expert params | Active expert params |
|---|---|---|---|---|
| Dense ×16 | 16 | 16 (all) | 1.89B | 1.89B |
| GShard ×1.5 | 16 routed | 2 | 2.83B | 0.35B |
| DeepSeekMoE | 1 shared + 63 routed | 1 shared + 7 routed | 1.89B | 0.24B |

- DeepSeekMoE matches GShard ×1.5, which uses 1.5× the expert parameters and compute.
- It comes close to Dense ×16, which runs all 16 experts for every token (about 8× the active expert parameters). That dense model is the upper bound for an MoE of this size.

### Each innovation helps

The paper's ablation adds one change at a time, at equal parameters and compute:

| Configuration | Adds | Result |
|---|---|---|
| 0 shared + 2 of 16 routed | baseline (GShard) | lowest |
| 1 shared + 1 of 15 routed | shared expert | better |
| 1 shared + 3 of 31 routed | fine-grained | better again |
| 1 shared + 7 of 63 routed | finer still | best on every benchmark |

Easy to mix up:

- **Shared experts** solve **redundancy**. Common knowledge lives in one place.
- **Fine-grained experts** solve **hybridity**. Each expert covers less ground.

## Configurations in the released models

From the papers and the published model configurations, not the lectures:

| | DeepSeek-V2 | DeepSeek-V3 |
|---|---|---|
| Shared experts per layer | 2 | 1 |
| Routed experts per layer | 160 | 256 |
| Routed experts active per token | 6 | 8 |
| Hidden size of one expert | 1,536 | 2,048 |
| Layers with a plain FFN instead of MoE | the first 1 of 60 | the first 3 of 61 |
| Total parameters | 236B | 671B |
| Active parameters per token | 21B | 37B |
| Affinity score | softmax | sigmoid |
| Load balancing | auxiliary losses | bias-based, loss-free |

Both models activate under 10% of their parameters per token.

Next: [all of this in code](./05_code.md).
