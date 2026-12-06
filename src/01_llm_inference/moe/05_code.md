# Code from scratch

A sparse MoE layer in PyTorch, built in the same order as the [forward pass](./02_forward_pass.md), then dropped into a small GPT and trained.

The code follows [makeMoE](https://github.com/AviSoori1x/makeMoE) by Avinash Sooriyarachchi, with the surrounding transformer from Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
```

Three classes make up the layer:

| Class | Job |
|---|---|
| `Expert` | One expansion-contraction FFN |
| `NoisyTopkRouter` | Produces the gating matrix `G` |
| `SparseMoE` | Runs the chosen experts and combines their outputs |

## Expert

Each expert is the ordinary transformer FFN.

```python
class Expert(nn.Module):
    def __init__(self, n_embed, hidden=None, dropout=0.1):
        super().__init__()
        hidden = hidden or 4 * n_embed
        self.net = nn.Sequential(
            nn.Linear(n_embed, hidden),   # expand
            nn.ReLU(),
            nn.Linear(hidden, n_embed),   # contract
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)
```

Real LLMs use GELU or SiLU here. ReLU keeps the example simple.

## Router

### Step by step

Take the running example: 1 batch, 4 tokens, dimension 8, 3 experts, `top_k = 2`.

```python
num_experts, top_k, n_embed = 3, 2, 8

x = torch.randn(1, 4, n_embed)               # output of attention, input to MoE
router = nn.Linear(n_embed, num_experts)     # the routing matrix

logits = router(x)                           # (1, 4, 3): expert selector matrix
```

Keep the top-k per row:

```python
top_k_logits, top_k_indices = logits.topk(top_k, dim=-1)
# top_k_indices[0, t] holds the 2 expert ids chosen for token t
```

Fill everything else with `−∞` and apply softmax:

```python
sparse_logits = torch.full_like(logits, float("-inf"))
sparse_logits = sparse_logits.scatter(-1, top_k_indices, top_k_logits)

gating = F.softmax(sparse_logits, dim=-1)    # (1, 4, 3): expert selector weight matrix
```

`scatter` writes the kept logits back to their original columns. A sample result:

```text
tensor([[[0.5213, 0.0000, 0.4787],
         [0.5484, 0.0000, 0.4516],
         [0.0000, 0.5695, 0.4305],
         [0.4578, 0.0000, 0.5422]]])
```

Each row has exactly two non-zero entries that sum to 1.

### As a module

```python
class TopkRouter(nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super().__init__()
        self.top_k = top_k
        self.linear = nn.Linear(n_embed, num_experts)

    def forward(self, x):
        logits = self.linear(x)
        top_k_logits, indices = logits.topk(self.top_k, dim=-1)
        sparse_logits = torch.full_like(logits, float("-inf"))
        sparse_logits = sparse_logits.scatter(-1, indices, top_k_logits)
        return F.softmax(sparse_logits, dim=-1), indices
```

### Noisy top-k

A plain router tends to keep choosing the experts it already prefers. **Noisy top-k gating** adds Gaussian noise to the logits before top-k, so other experts get picked now and then. It is a fourth balancing trick, next to the three on the [balancing page](./03_balancing.md).

$$
H(x) = x W\_r + \epsilon \cdot \text{softplus}(x W\_{\text{noise}}) \qquad \epsilon \sim \mathcal{N}(0, 1)
$$

- A second linear layer, `W_noise`, predicts per token and per expert how much noise to add.
- `softplus` keeps that scale positive.
- Everything after this step is unchanged.

```python
class NoisyTopkRouter(nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super().__init__()
        self.top_k = top_k
        self.topkroute_linear = nn.Linear(n_embed, num_experts)
        self.noise_linear = nn.Linear(n_embed, num_experts)

    def forward(self, x):
        logits = self.topkroute_linear(x)
        if self.training:  # explore only while training
            noise = torch.randn_like(logits) * F.softplus(self.noise_linear(x))
            logits = logits + noise

        top_k_logits, indices = logits.topk(self.top_k, dim=-1)
        sparse_logits = torch.full_like(logits, float("-inf"))
        sparse_logits = sparse_logits.scatter(-1, indices, top_k_logits)
        return F.softmax(sparse_logits, dim=-1), indices
```

> **Note:** makeMoE and the lecture add the noise on every call, also after `model.eval()`, so their routing is slightly random at inference too. In the 2017 paper the noise is a training-time device, and the `if self.training:` line above follows the paper.

## The sparse MoE layer

The explanation so far went token by token: find the token's experts, weight their outputs, add. Code does the same sum the other way round, **expert by expert**:

1. For expert `i`, find every token routed to it.
2. Run the expert once on just those tokens.
3. Scale each output by that token's gate weight for expert `i`.
4. Add it into the output at that token's position.

A token routed to two experts receives two additions, which is exactly the weighted sum.

```python
class SparseMoE(nn.Module):
    def __init__(self, n_embed, num_experts, top_k, dropout=0.1):
        super().__init__()
        self.router = NoisyTopkRouter(n_embed, num_experts, top_k)
        self.experts = nn.ModuleList(
            [Expert(n_embed, dropout=dropout) for _ in range(num_experts)]
        )

    def forward(self, x):
        gating, indices = self.router(x)          # (B, T, N), (B, T, k)
        out = torch.zeros_like(x)

        flat_x = x.view(-1, x.size(-1))                    # (B*T, d)
        flat_gating = gating.view(-1, gating.size(-1))     # (B*T, N)

        for i, expert in enumerate(self.experts):
            mask = (indices == i).any(dim=-1)     # (B, T): tokens routed to expert i
            flat_mask = mask.view(-1)
            if flat_mask.any():
                expert_out = expert(flat_x[flat_mask])                 # only those tokens
                weights = flat_gating[flat_mask, i].unsqueeze(1)
                out[mask] += expert_out * weights
        return out
```

Why loop over experts:

- Each expert runs **once**, on a batch of all its tokens. Looping over tokens would mean thousands of tiny forward passes.
- Each expert only sees the tokens routed to it. This is where the compute saving comes from.

```python
moe = SparseMoE(n_embed=8, num_experts=3, top_k=2)
x = torch.randn(1, 4, 8)
print(moe(x).shape)        # torch.Size([1, 4, 8]), same as the input
```

## Inside a transformer block

The MoE layer goes exactly where the FFN was. Nothing else changes.

```python
class Block(nn.Module):
    def __init__(self, n_embed, n_head, num_experts, top_k, context_length, dropout=0.1):
        super().__init__()
        self.sa = MultiHeadAttention(n_embed, n_embed, context_length, n_head, dropout)
        self.smoe = SparseMoE(n_embed, num_experts, top_k, dropout)  # was: FeedForward(n_embed)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))      # attention + shortcut
        x = x + self.smoe(self.ln2(x))    # MoE + shortcut
        return x
```

`MultiHeadAttention` is the class from the [multi-head attention page](../../00_llm_core/attention/04_multi_head_attention.md#code), unchanged.

## The full model

The rest is a small GPT:

```text
token embedding + position embedding
        │
        ▼
  n_layer × Block
        │
        ▼
    LayerNorm
        │
        ▼
Linear(n_embed → vocab_size)   → logits → cross-entropy against the next token
```

```python
class MoEGPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_embed, n_head, n_layer, num_experts, top_k):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embed)
        self.position_embedding = nn.Embedding(block_size, n_embed)
        self.blocks = nn.ModuleList(
            [Block(n_embed, n_head, num_experts, top_k, block_size) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):                       # idx: (B, T) token ids
        positions = torch.arange(idx.shape[1], device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))                     # (B, T, vocab_size)
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
```

- **Data:** tiny Shakespeare ([`input.txt`](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt), 1.1M characters), character-level tokenisation, 90% train and 10% validation.
- **Batches:** `x` is a window of `block_size` characters, `y` is the same window shifted by one.
- **Optimiser:** AdamW.

| Hyperparameter | Value |
|---|---|
| `batch_size` | 16 |
| `block_size` (context length) | 32 |
| `n_embed` | 128 |
| `n_head` | 8 |
| `n_layer` | 8 |
| `num_experts` | 8 |
| `top_k` | 2 |
| `dropout` | 0.1 |
| `learning_rate` | 1e-3 |

```python
text = open("input.txt", encoding="utf-8").read()
chars = sorted(set(text))  # 65 characters: the vocabulary
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]

batch_size, block_size = 16, 32


def get_batch(source):
    starts = torch.randint(len(source) - block_size, (batch_size,))
    x = torch.stack([source[i:i + block_size] for i in starts])
    y = torch.stack([source[i + 1:i + block_size + 1] for i in starts])  # shifted by one
    return x, y


torch.manual_seed(1337)
model = MoEGPT(vocab_size=len(chars), block_size=block_size,
               n_embed=128, n_head=8, n_layer=8, num_experts=8, top_k=2)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

sum(p.numel() for p in model.parameters())                      # 8,996,545

for step in range(2000):
    xb, yb = get_batch(train_data)
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
```

The model has **8,996,545 parameters**, of which 8,429,568 (93.7%) are experts. Each token uses 2 of the 8 experts per block, so only a quarter of the expert parameters run per token.

One run on a laptop CPU:

| Step | Train loss | Validation loss |
|---|---|---|
| 0 | 4.289 | 4.288 |
| 20 | 2.890 | 2.914 |
| 200 | 2.364 | 2.387 |
| 500 | 2.089 | 2.126 |
| 1,000 | 1.845 | 1.959 |
| 2,000 | 1.636 | 1.776 |

At step 0 the loss is about `ln(65) = 4.17`, a uniform guess over the 65 characters. A sample after 2,000 steps:

```text
YORK:
God intering the teart.

KING S XINCENTER EDWARD II:
I
```

Training length decides everything. After 20 steps the output is noise. After about 200 it already picks up the `SPEAKER:` dialogue layout and sentence lengths. After 2,000 the words are mostly word-shaped. Readable Shakespeare-like text takes tens of thousands of steps.

> **Note:** this model has no balancing loss and no capacity limit. Only the noise in the router spreads the load, and it does not spread it well: after these 2,000 steps one expert of the last block handles 39% of the tokens and another 0.2%. The [balancing page](./03_balancing.md#what-it-does-to-a-real-model) shows the same run with a load balancing loss.

## Extensions

The lecture leaves three things as exercises.

### Balancing losses

`importance_loss` and `load_balancing_loss` are defined on the [balancing page](./03_balancing.md#the-loss). To train with the load balancing loss, the router has to return the full softmax as well, and each block's term is added to the cross-entropy:

```text
NoisyTopkRouter.forward   return gating, indices, F.softmax(logits, dim=-1)
SparseMoE.forward         self.balance = load_balancing_loss(probs.view(-1, N),
                                                             indices.view(-1, k))
training loop             loss = loss + sum(b.smoe.balance for b in model.blocks)
```

### DeepSeek-style layer

Shared experts, fine-grained routed experts, and the loss-free balancing bias from the [DeepSeek page](./04_deepseek.md):

```python
class DeepSeekMoE(nn.Module):
    def __init__(self, n_embed, n_routed, n_shared, top_k, hidden,
                 bias_update_speed=1e-3, dropout=0.1):
        super().__init__()
        self.top_k = top_k
        self.bias_update_speed = bias_update_speed
        self.shared = nn.ModuleList(
            [Expert(n_embed, hidden, dropout) for _ in range(n_shared)]
        )
        self.routed = nn.ModuleList(
            [Expert(n_embed, hidden, dropout) for _ in range(n_routed)]
        )
        self.router = nn.Linear(n_embed, n_routed, bias=False)
        # a buffer, not a parameter: updated by hand, never by the optimiser
        self.register_buffer("balance_bias", torch.zeros(n_routed))
        self.last_load = None

    def forward(self, x):
        flat_x = x.reshape(-1, x.size(-1))                 # (B*T, d)
        scores = torch.sigmoid(self.router(flat_x))        # (B*T, n_routed)

        # the bias only decides WHICH experts are picked
        indices = (scores + self.balance_bias).topk(self.top_k, dim=-1).indices

        # gate weights use the original scores, normalised over the picked experts
        gates = torch.zeros_like(scores).scatter(-1, indices, scores.gather(-1, indices))
        gates = gates / gates.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(flat_x)
        for expert in self.shared:                         # always on, unweighted
            out = out + expert(flat_x)
        for i, expert in enumerate(self.routed):           # sparse, weighted
            mask = (indices == i).any(dim=-1)
            if mask.any():
                out[mask] += expert(flat_x[mask]) * gates[mask, i].unsqueeze(1)

        self.last_load = torch.bincount(indices.flatten(), minlength=len(self.routed)).float()
        if self.training:                                  # loss-free balancing
            with torch.no_grad():
                violation = self.last_load.mean() - self.last_load
                self.balance_bias += self.bias_update_speed * torch.sign(violation)

        return out.view_as(x)
```

How it maps to the three innovations:

- **Fine-grained:** pass a small `hidden` and a large `n_routed`. Splitting each `4 × n_embed` expert into 4 gives `hidden = n_embed`.
- **Shared:** `self.shared` runs on every token and bypasses the router.
- **Loss-free balancing:** `balance_bias` rises for underloaded experts and falls for overloaded ones, using only the sign of the load violation.

A quick check with 1 shared and 15 routed experts, `top_k = 3`, and a router deliberately skewed toward one expert:

```python
torch.manual_seed(0)
moe = DeepSeekMoE(n_embed=32, n_routed=15, n_shared=1, top_k=3, hidden=32)
with torch.no_grad():
    moe.router.weight[0] += 0.1  # expert 0 now scores high for every token
moe.train()

for step in range(301):
    x = torch.randn(32, 64, 32) + 0.5               # 2,048 tokens per step
    moe(x)
    if step in (0, 300):
        print(step, int(moe.last_load.max()), int(moe.last_load.min()))
```

| | Busiest expert | Idlest expert |
|---|---|---|
| First step | 1806 tokens | 19 tokens |
| After 300 steps | 449 tokens | 377 tokens |

The average load is `2048 × 3 / 15 = 410` tokens. The bias pulls every expert toward it without any loss term.

### Capacity factor

`expert_capacity` and `apply_capacity` are on the [balancing page](./03_balancing.md#capacity-factor). To use them in `SparseMoE`, compute the mask once per forward pass and skip the dropped (token, expert) pairs in the expert loop. Those tokens then get that expert's contribution from nowhere, and move on through the shortcut.
