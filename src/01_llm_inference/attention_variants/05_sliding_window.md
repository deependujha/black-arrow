# Sliding window attention

In **sliding window attention (SWA)** a token attends only to the `W` most recent tokens, itself included, instead of to every earlier token. `W` is the **window size**.

- The keys and values of a token are needed for only `W` steps. After that they can be deleted, so the cache of the layer **stops growing**.
- Each new token costs the same attention work no matter how long the context is.
- The price: inside this layer, a token cannot see anything older than the window.

[MQA, GQA, and MLA](./intro.md) shrink what one token leaves in the cache. SWA changes **how many tokens are in it**. The two combine: Mistral 7B v0.1 used GQA and SWA together.

A layer with a sliding window is also called a **local** layer, and a layer with ordinary full attention a **global** layer. This page is about a single local layer and about stacks of them. Mixing local and global layers is the [next page](./06_hybrid_attention.md), and it is what almost every current model that uses SWA does.

This page assumes [causal attention](../../00_llm_core/attention/03_causal_attention.md), the [KV cache](../02_kv_cache.md), and [GQA](./02_gqa.md).

## The problem: everything grows with the context

With full causal attention, every token attends to all tokens up to and including itself. For a context of `S` tokens:

| What | Cost with full attention | Why |
|---|---|---|
| KV cache, per layer | `S` tokens | every later token may attend to every earlier one, so nothing can be deleted |
| Decode, attention work per new token | `S` scores per head | the new query is scored against every cached key |
| Prefill, attention work | about `S² / 2` scores per head | the sum of `1 + 2 + … + S` |

At 100,000 tokens the cache is 100,000 entries deep in **every** layer, and every generated token reads all of them in every layer.

## The idea

Most of what a token needs is close by: the current sentence, the current function, the last few lines. So limit each token to its recent past.

<img src="images/swa_mask_full_vs_sliding.svg" alt="Two 8 by 8 attention grids, rows are queries t0 to t7 and columns are keys t0 to t7. Left, full causal attention: every cell on or below the diagonal is attended, 36 scores, and row t7 reads 8 keys. Right, sliding window attention with W = 3: only a band of width 3 on and below the diagonal is attended, 21 scores, and row t7 reads only t5, t6, t7. The cells further left are in the past but outside the window." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: drawn for these notes.*

The causal mask already blocks the future. SWA adds a second rule that blocks the far past:

$$
M\_{ij} = \begin{cases} 0 & \text{if } i - W < j \le i \\\\ -\infty & \text{otherwise} \end{cases}
\qquad\qquad
\text{head} = \text{softmax}\left(\frac{Q K^{\top}}{\sqrt{H}} + M\right) V
$$

- `i` is the position of the query, `j` the position of the key.
- `j ≤ i` is the causal rule. `j > i − W` is the window rule.
- Nothing else changes. There are **no new weights**: the same `W_Q`, `W_K`, `W_V`. A sliding window is a different mask and a different cache policy.

In the picture the attended cells form a diagonal band. That is why the same thing is called **banded** or **local** attention.

**Note on the convention:** here `W` counts the current token, so a token sees itself and `W − 1` older tokens. This is what Hugging Face `transformers` implements (`kv_idx > q_idx - sliding_window`), and OpenAI's reference code for gpt-oss masks the same cells. The Mistral 7B paper writes "positions between `i − W` and `i`", which read literally is `W + 1` tokens. The difference is one token and does not matter at `W = 4096`, but it matters when comparing small examples.

## Code

The mask, written so that it also works when the queries are only the newest few tokens (which is the case with a cache):

```python
import torch
import torch.nn as nn


def sliding_window_blocked(n_new, n_keys, window=None):
    """(n_new, n_keys) boolean mask, True = blocked.

    The queries are the last `n_new` of the `n_keys` positions.
    window=None is plain causal attention.
    """
    q = torch.arange(n_keys - n_new, n_keys).unsqueeze(1)  # query positions (column)
    k = torch.arange(n_keys).unsqueeze(0)                  # key positions (row)
    blocked = k > q                                        # the future
    if window is not None:
        blocked = blocked | (k <= q - window)            # more than W - 1 tokens back
    return blocked


sliding_window_blocked(6, 6, window=3).int()
# tensor([[0, 1, 1, 1, 1, 1],
#         [0, 0, 1, 1, 1, 1],
#         [0, 0, 0, 1, 1, 1],
#         [1, 0, 0, 0, 1, 1],      <- token 3 no longer sees token 0
#         [1, 1, 0, 0, 0, 1],
#         [1, 1, 1, 0, 0, 0]])
```

The layer is the [GQA layer](./02_gqa.md#code) with two changes: the mask above, and **eviction** at the end of `forward`.

```python
class SlidingWindowAttention(nn.Module):
    """Causal GQA in which a token sees at most `window` tokens, itself included.

    window=None is full (global) attention.
    """

    def __init__(self, d_model, num_heads, num_kv_heads, window=None):
        super().__init__()
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads   # N, G
        self.head_dim = d_model // num_heads                          # H
        self.window = window                                          # W
        self.W_query = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.W_key = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.W_value = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

    def project(self, x):                        # x: (b, n, d)
        b, n, _ = x.shape
        split = lambda t, heads: t.view(b, n, heads, self.head_dim).transpose(1, 2)
        return (split(self.W_query(x), self.num_heads),      # (b, N, n, H)
                split(self.W_key(x), self.num_kv_heads),     # (b, G, n, H)
                split(self.W_value(x), self.num_kv_heads))   # (b, G, n, H)

    def attend(self, q, k, v, blocked=None):
        b, _, n_new, _ = q.shape
        group = self.num_heads // self.num_kv_heads
        k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
        scores = q @ k.transpose(2, 3) / self.head_dim ** 0.5  # (b, N, n_new, n_keys)
        if blocked is not None:
            scores = scores.masked_fill(blocked, float("-inf"))
        context = torch.softmax(scores, dim=-1) @ v
        return self.out_proj(context.transpose(1, 2).reshape(b, n_new, -1))

    def forward(self, x, cache=None):            # x: only the NEW tokens
        q, k, v = self.project(x)
        if cache is not None:
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        blocked = sliding_window_blocked(x.shape[1], k.shape[2], self.window)
        out = self.attend(q, k, v, blocked)
        if self.window is not None:      # eviction: keep only the W - 1 newest tokens
            start = max(0, k.shape[2] - (self.window - 1))
            k, v = k[:, :, start:], v[:, :, start:]
        return out, (k, v)
```

- **The mask depends only on distances** (`q − k`), so it does not matter that evicted tokens are missing from `k`. The positions in the mask are positions inside what is left.
- **`W − 1`, not `W`:** the next token brings its own key and value. Together with `W − 1` old ones that makes the `W` it is allowed to see.
- The cache holds `G` key/value heads, exactly as in GQA.

### Four checks

Setup: 8 tokens, `d = 8`, `N = 4`, `G = 2`, `W = 3`, and a full-attention layer with the same weights.

```python
torch.manual_seed(0)
x = torch.randn(1, 8, 8)                        # 8 tokens, d = 8
swa = SlidingWindowAttention(d_model=8, num_heads=4, num_kv_heads=2, window=3)
full = SlidingWindowAttention(d_model=8, num_heads=4, num_kv_heads=2, window=None)
full.load_state_dict(swa.state_dict())          # the same weights fit any window
```

**1. A window as long as the sequence is full attention.** And with a shorter window, the first `W` tokens still get the same result, because nothing is cut off for them yet.

```python
wide = SlidingWindowAttention(d_model=8, num_heads=4, num_kv_heads=2, window=8)
wide.load_state_dict(swa.state_dict())

torch.allclose(wide(x)[0], full(x)[0], atol=1e-6)               # True
torch.allclose(swa(x)[0], full(x)[0], atol=1e-6)                # False
torch.allclose(swa(x)[0][:, :3], full(x)[0][:, :3], atol=1e-6)  # True: tokens 0, 1, 2
```

**2. A token outside the window has no effect on this layer's output.** Change token 0 and see which output positions change:

```python
x2 = x.clone()
x2[0, 0] += 1.0                                                  # change token 0 only
changed = lambda a, b: (~torch.isclose(a, b, atol=1e-6).all(dim=-1))[0].int().tolist()

changed(full(x)[0], full(x2)[0])   # [1, 1, 1, 1, 1, 1, 1, 1]   every position changes
changed(swa(x)[0], swa(x2)[0])     # [1, 1, 1, 0, 0, 0, 0, 0]   only positions 0, 1, 2
```

**3. Decoding with the small cache gives the same result as a full pass.** This is the important one: the evicted keys and values were not needed.

```python
ref, _ = swa(x)                          # all 8 tokens at once
out, cache = swa(x[:, :5])               # prefill: 5 tokens
cache[0].shape                           # torch.Size([1, 2, 2, 2])   (b, G, W - 1, H)

steps = []
for t in range(5, 8):                           # decode tokens 5, 6, 7 one at a time
    o, cache = swa(x[:, t:t + 1], cache)
    steps.append(o)

torch.allclose(ref[:, 5:], torch.cat(steps, dim=1), atol=1e-6)       # True
cache[0].shape                             # torch.Size([1, 2, 2, 2])   still 2 tokens
```

**4. What the cache holds after 8 tokens.**

```python
_, cache_full = full(x)
cache_full[0].shape                             # torch.Size([1, 2, 8, 2])   8 tokens
cache_full[0].numel() + cache_full[1].numel()   # 64
cache[0].numel() + cache[1].numel()             # 16, and it stays 16 for any length
```

## Reach: how far information travels

One local layer sees `W` tokens. But layers are stacked, and each layer reads the **output** of the layer below, which already contains information from that layer's window. So the distance grows with depth.

<img src="images/swa_receptive_field.svg" alt="Four rows of ten nodes: input tokens at the bottom, then layers 1, 2 and 3, each with W = 3. The node for token 9 in layer 3 reads three positions of layer 2 (7, 8, 9). Those read five positions of layer 1 (5 to 9). Those read seven input tokens (3 to 9). Input tokens 0, 1 and 2 never reach token 9. Reach after 3 layers is 3 times (W minus 1) plus 1 = 7 tokens." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: drawn for these notes, after Figure 1 of the [Mistral 7B paper](https://arxiv.org/abs/2310.06825).*

Each layer extends the reach by `W − 1` tokens. After `k` local layers, a token can be influenced by

$$
\text{reach}(k) = k \times (W - 1) + 1 \ \text{tokens} \approx k \times W
$$

This is the **receptive field**, the same idea as in a stack of convolutions. It can be measured. A stack of attention layers with residual connections:

```python
class AttentionStack(nn.Module):
    """Attention layers with residual connections.

    `windows` has one entry per layer: an int, or None for a global layer.
    """

    def __init__(self, windows, d_model=8, num_heads=4, num_kv_heads=2):
        super().__init__()
        make = lambda w: SlidingWindowAttention(d_model, num_heads, num_kv_heads, w)
        self.layers = nn.ModuleList(make(w) for w in windows)

    def forward(self, x, caches=None):
        caches = caches or [None] * len(self.layers)
        new_caches = []
        for layer, cache in zip(self.layers, caches):
            out, cache = layer(x, cache)
            x = x + out
            new_caches.append(cache)
        return x, new_caches


def reached_by_token_0(model, n=12):
    """Which positions of the output change when only token 0 changes."""
    torch.manual_seed(1)
    x = torch.randn(1, n, 8)
    x2 = x.clone()
    x2[0, 0] += 1.0
    return changed(model(x)[0], model(x2)[0])


torch.manual_seed(0)
for depth in (1, 2, 3):                          # 1, 2, 3 local layers with W = 3
    print(reached_by_token_0(AttentionStack([3] * depth)))
# [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]      1 layer:  3 positions
# [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]      2 layers: 5
# [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]      3 layers: 7
```

The reach is 3, 5, 7 positions: exactly `k × (W − 1) + 1`. For Mistral 7B v0.1, `32 × 4096 ≈ 131K` tokens, which the paper calls the "theoretical attention span".

### Reach is not recall

The formula says which tokens **can** influence the output. It does not say how well.

- **Inside the window**, a token is read directly. One softmax, one hop.
- **Outside the window**, a token's information must be copied forward by intermediate tokens, layer after layer. A token `d` positions back needs at least `⌈d / (W − 1)⌉` hops. Every hop passes through a hidden state of fixed width that also has to carry everything else, so what arrives after many hops is at best a compressed summary. The intermediate tokens also have to carry it before anything has asked for it.
- **Beyond `L × (W − 1)`** tokens, there is no path at all. The token is invisible, however important it is.

For "find the definition 50,000 tokens back and quote it", a stack of only local layers is the wrong tool. That weakness is what [hybrid attention](./06_hybrid_attention.md) fixes, and the next page has [measurements](./06_hybrid_attention.md#what-it-costs-in-quality) of how much a model loses on long-context tasks when local layers are added carelessly.

## What it saves

With `S` tokens of context and window `W`, per layer:

| | Full attention | Sliding window | Saved when `S ≫ W` |
|---|---|---|---|
| Cache | `S` tokens | `min(S, W)` tokens | `S / W` times |
| Decode: scores per new token, per head | `S` | `min(S, W)` | `S / W` times |
| Prefill: scores per head | `S (S + 1) / 2` | about `S × W − W² / 2` | about `S / (2W)` times |

The cache formula from the [intro](./intro.md#the-one-factor-that-can-change), with the one changed factor:

$$
\text{cache size} = L \times B \times \min(S, W) \times 2 \times G \times H \times \text{bytes per number}
$$

For Mistral 7B v0.1 (`L = 32`, `G = 8`, `H = 128`, `W = 4096`), at 16 bits:

| Context `S` | Full attention | Sliding window | Ratio |
|---|---|---|---|
| 4,096 | 0.54 GB | 0.54 GB | 1× |
| 8,192 | 1.07 GB | 0.54 GB | 2× |
| 32,768 | 4.29 GB | 0.54 GB | 8× |

The last row is the paper's own claim: "On a sequence length of 32k tokens, this reduces the cache memory usage by 8x". The prefill row of the first table is consistent with the paper too: at `S = 16,384` and `W = 4096` its two formulas give 134.2M scores against 58.7M per head, a factor of 2.3, and the paper reports "a 2x speed improvement over a vanilla attention baseline" for that case, without saying exactly what was timed.

What SWA does **not** save:

- **Below the window there is no saving at all.** A request shorter than `W` runs as full attention.
- **The feed-forward layers** (or MoE) are untouched. Their cost per token was never dependent on the context length.
- **The weights.** Model size is the same.
- **The mask alone saves nothing.** If an implementation applies the banded mask but keeps the whole cache and computes all `S` scores before masking, the output is correct and no memory or time is saved. The saving needs eviction, and an attention kernel that skips the masked region.

The kernel is a real constraint, in training as well as in inference. The Mistral paper's 2× came from "changes made to FlashAttention and xFormers". The [ModernBERT paper](https://arxiv.org/abs/2412.13663), whose model has local layers, notes that when the work started Flash Attention 3 "did not include support for sliding window attention", so it runs Flash Attention 3 in its global layers and Flash Attention 2 in its local ones.

## The rolling buffer cache

The class above evicts by concatenating and slicing, which allocates a new tensor at every step. Mistral's reference implementation uses a **rolling buffer** (a ring buffer) instead: `W` slots allocated once, and position `i` is written to slot `i mod W`.

<img src="images/swa_rolling_buffer_cache.svg" alt="Left: a rolling buffer cache with 3 slots, shown after tokens 2 to 7. After token 2 the slots hold 0, 1, 2. Token 3 overwrites token 0 in slot 0, token 4 overwrites token 1 in slot 1, token 5 overwrites token 2, token 6 overwrites token 3, token 7 overwrites token 4. Always 3 entries. Right: a full cache for the same steps, growing from 3 to 8 entries." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: drawn for these notes, after Figure 2 of the [Mistral 7B paper](https://arxiv.org/abs/2310.06825).*

The token that slot `i mod W` held before was token `i − W`: exactly the one that just left the window.

```python
class RollingBufferCache:
    """The last `window` tokens. Position i lives in slot i mod window."""

    def __init__(self, window, num_kv_heads, head_dim, batch=1):
        self.window = window
        self.k = torch.zeros(batch, num_kv_heads, window, head_dim)  # allocated once
        self.v = torch.zeros(batch, num_kv_heads, window, head_dim)  # never grows
        self.seen = 0                                                # tokens written

    def write(self, k, v):                       # k, v: (b, G, 1, H), one new token
        slot = self.seen % self.window
        self.k[:, :, slot], self.v[:, :, slot] = k[:, :, 0], v[:, :, 0]
        self.seen += 1
        filled = min(self.seen, self.window)
        return self.k[:, :, :filled], self.v[:, :, :filled]


buf = RollingBufferCache(window=3, num_kv_heads=2, head_dim=2)
outs = []
for t in range(8):
    q, k, v = swa.project(x[:, t:t + 1])
    k_all, v_all = buf.write(k, v)            # overwrites the oldest token
    outs.append(swa.attend(q, k_all, v_all))  # no mask: every slot is in the window

torch.allclose(swa(x)[0], torch.cat(outs, dim=1), atol=1e-6)         # True
buf.k.shape                                # torch.Size([1, 2, 3, 2])   after 8 tokens
```

Two things this shows:

- **When decoding one token at a time, no mask is needed.** After the write, the buffer holds exactly the window.
- **The slots are out of order** (after token 7 they hold positions 6, 7, 5), and the result is still right. Attention is a weighted sum over a set of keys. It does not care in which order they are stored. Position is carried by the positional encoding, and with [RoPE](../../00_llm_core/positional_encoding/03_rope.md) each key is rotated by its own position **before** it is written to the cache.

Implementations differ in the details:

| | How it evicts | Cache per layer |
|---|---|---|
| [Mistral reference code](https://github.com/mistralai/mistral-inference/blob/main/src/mistral_inference/cache.py) | ring buffer, slot `i mod W`. Put back into order (`unrotate`) only when a multi-token chunk is prefilled. Read as stored when decoding one token | `W` |
| Hugging Face [`DynamicSlidingWindowLayer`](https://github.com/huggingface/transformers/blob/main/src/transformers/cache_utils.py) | concatenate, then keep the last `W − 1` | `W − 1` |

## Prefill in chunks

During decode a local layer handles one query at a time. During prefill, the scores of a prompt of `S` tokens form an `S × S` matrix per head, which is a large temporary tensor for a long prompt if it is built in full. With a sliding window, most of that matrix is masked anyway. So the prompt can be fed in **chunks**: each chunk attends to the cache and to itself, then the cache is trimmed. The Mistral paper does this "to limit memory usage" and suggests the window size as the chunk size.

<img src="images/swa_prefill_chunking.svg" alt="Left: a 12-token prompt split into four chunks of 3. While chunk 3 (tokens 6, 7, 8) is processed, tokens 0 to 3 are already evicted, tokens 4 and 5 are in the cache, and tokens 9 to 11 are not processed yet. Right: the mask for chunk 3, 3 rows (queries 6, 7, 8) by 5 columns (keys 4, 5 from the cache and 6, 7, 8 from the chunk). Query 6 attends 4, 5, 6. Query 7 attends 5, 6, 7. Query 8 attends 6, 7, 8. 3 by 5 scores per head instead of 12 by 12." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: drawn for these notes, after Figure 3 of the [Mistral 7B paper](https://arxiv.org/abs/2310.06825).*

`SlidingWindowAttention.forward` already supports this, because `x` may hold any number of new tokens:

```python
torch.manual_seed(1)
long = torch.randn(1, 12, 8)
ref, _ = swa(long)                         # one pass: a 12 x 12 score matrix per head

cache, outs = None, []
for start in range(0, 12, 3):                    # chunk size = W = 3
    o, cache = swa(long[:, start:start + 3], cache)
    outs.append(o)

torch.allclose(ref, torch.cat(outs, dim=1), atol=1e-6)               # True

sliding_window_blocked(3, 5, window=3).int()  # chunks 2, 3, 4: 2 cached + 3 new
# tensor([[0, 0, 0, 1, 1],
#         [1, 0, 0, 0, 1],
#         [1, 1, 0, 0, 0]])
```

The largest score matrix is `W × (2W − 1)` instead of `S × S`, whatever the length of the prompt.

## Using it

### Evicted tokens are gone

A full cache can be cut back to any earlier point: drop the tail, and continue from there. A sliding window cache cannot. To continue from position `p`, a local layer needs the keys and values of the `W − 1` tokens before `p`. Once generation has moved past `p`, the oldest of those are exactly the entries that were evicted.

This matters for:

- **Editing or regenerating an earlier turn** of a chat, and branching several continuations from one cached prefix.
- **Decoding methods that step back.** Assisted (speculative) decoding lets a draft model run ahead and then discards the rejected tokens. Hugging Face `transformers` refuses this on a sliding window layer that has reached its window: "`crop` was called, but the current layer does not track past states, and the sliding window size was already reached. Call `activate_past_recording` before `crop` to be able to rollback the cache." Its assisted generation calls `activate_past_recording` first, which makes the layer keep the older states until `crop` is called.
- **Prompt caching in servers.** llama.cpp states the limit in the [change that added SWA support](https://github.com/ggml-org/llama.cpp/pull/13194): "advanced cache operations such as removing tokens or shifting their positions are not possible when using SWA cache, because token information becomes lost when the window slides."

llama.cpp offers both ways out, and they show the trade. The quotes are from the [pull request that added the checkpoints](https://github.com/ggml-org/llama.cpp/pull/15293):

| Option | What it does | Cost |
|---|---|---|
| `--swa-full` | keeps the full cache in the sliding window layers, with no eviction: "we can branch from any past positions of the context" | "the SWA memory size is much larger" |
| context checkpoints (`--ctx-checkpoints N`, introduced as `--swa-checkpoints`) | saves a snapshot of the sliding window part of the cache each time a prompt has been processed, "to minimize the amount of context reprocessing" when a later prompt branches off | one copy of the sliding window part per snapshot: "relatively small (proportional to the SWA window that the model uses)" |

So the memory saving and the freedom to rewind are a trade. Decide per deployment which one is needed.

### Check what the checkpoint and the runtime really do

- **The config decides.** In Hugging Face configs the field is `sliding_window`. A number is the window. `null` means full attention. A config that leaves the field out gets the default of its class, and for Mistral that default is `4096`.
- **The window can be turned off between versions of the same model.** That is what happened to Mistral 7B, see below. A fine-tune inherits whatever its base model had.
- **Verify that the runtime evicts.** Measure the memory of a request several times longer than `W`. In a model with only local layers it must stop growing. In a hybrid model it keeps growing, but with the slope of the global layers alone: the fraction `L_g / L` of an all-global model ([next page](./06_hybrid_attention.md#cache-size)). If it grows like an all-global model, only the mask is implemented.

### Changing `W` at inference

The window has no parameters, so it can be changed without retraining. The [Gemma 2 paper](https://arxiv.org/abs/2408.00118) (Table 10) did this to a 9B model trained with `W = 4096`, where every other layer is local:

| Window at inference | 4096 | 2048 | 1024 |
|---|---|---|---|
| Perplexity (validation) | 1.63 | 1.63 | 1.64 |

Shrinking the window four times changed almost nothing, which suggests that those layers were mostly using nearby tokens anyway. This is one model, measured by perplexity, with global layers in between. It is a hint that windows can be small, not a licence to shrink any model's window.

I would expect the other direction (a larger window than in training) to be less safe, because the layer has never been trained on those distances. I have not seen it measured.

### Choosing `W` when designing a model

| Larger `W` | Smaller `W` |
|---|---|
| more is read directly, in one hop | smaller cache, less work per token |
| fewer layers needed for the same reach | more reliance on depth, or on global layers |

Mistral 7B v0.1, which had no global layers, used 4,096, and so did Gemma 2. Later models with global layers go much lower: 1,024 or 512 (Gemma 3 and 4), 512 (Laguna), 128 (gpt-oss). The global layers take over the long-range work, so the window only has to cover the immediate context. Smaller is not automatically worse: in Poolside's ablation for Laguna, a window of 512 scored higher than 1,024 on the 32K and 128K benchmarks, and the same within noise at 4K. See the [table](./06_hybrid_attention.md#in-real-models) and the [ablation](./06_hybrid_attention.md#what-it-costs-in-quality) on the next page.

## Mistral 7B: the model that tried pure SWA

Mistral 7B v0.1 (September 2023) is the well-known case of a decoder-only LLM with a sliding window in **every** layer.

| | v0.1 | v0.2 and v0.3 |
|---|---|---|
| `sliding_window` in `config.json` | `4096` | `null` |
| `rope_theta` | 10,000 | 1,000,000 |
| Context | 8K in the paper, 32,768 positions in the config | 32K |
| Layers, heads, KV heads | 32, 32, 8 | the same |

The `Mistral-7B-Instruct-v0.2` model card lists the changes in three lines: "32k context window (vs 8k context in v0.1)", "Rope-theta = 1e6", "No Sliding-Window Attention".

**Note:** the model card gives no reason for dropping it, and I did not find one published elsewhere. What can be said from the numbers: v0.1's window (4,096) was half of the context length in the paper (8,192), so the saving was at most 2×, and at 32K a model with only local layers would depend on multi-hop reach for most of its context. Every later model on the next page that uses a sliding window keeps some global layers.

## Summary

- A token attends to the last `W` tokens, itself included. The mask is a band: `i − W < j ≤ i`.
- No new parameters. The same weights work with any window.
- The cache of a local layer holds `min(S, W)` tokens and stops growing. Decode work per token stops growing too.
- Stacked local layers reach `k × (W − 1) + 1` tokens after `k` layers, but only through multiple hops. Tokens further than that are invisible.
- The rolling buffer stores position `i` in slot `i mod W`. Storage order does not matter, because position is in the keys.
- Evicted tokens cannot be recovered, so a sliding window cache cannot be rewound.
- Pure SWA (Mistral 7B v0.1) was dropped by its own authors. The form that lasted is the [hybrid](./06_hybrid_attention.md): local layers interleaved with global ones.
