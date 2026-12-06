# Hybrid attention

**Hybrid attention** mixes two kinds of layers in one model:

- **Local layers** use [sliding window attention](./05_sliding_window.md). They are cheap, and their cache stops growing at `W` tokens.
- **Global layers** use ordinary full attention. They see the whole context, and their cache grows with it.

The two kinds alternate in a fixed repeating pattern: one global layer after every one to five local ones, depending on the model. The model keeps direct access to everything it has read, and pays the full cache price in only a fraction of its layers.

The name is from the Gemma 4 model card: a "hybrid attention mechanism that interleaves local sliding window attention with full global attention". Other sources describe the same thing as "interleaving of local/global layers" (Gemma 3 report), a "mixed SWA and global attention layout" (Laguna model cards), or blocks that "alternate between banded window and fully dense patterns" (gpt-oss model card).

This page assumes [sliding window attention](./05_sliding_window.md) and reuses its code.

## Two designs that each fail at one thing

| | Every layer global | Every layer local |
|---|---|---|
| Cache | grows with the context in **every** layer | fixed |
| Work per new token | grows with the context in every layer | fixed |
| A fact 50,000 tokens back | read directly, in one hop | must be relayed through many hops, or is out of reach |
| Example | Llama 3, DeepSeek-V3, Mistral 7B v0.2 and v0.3 | Mistral 7B v0.1 |

The left column is [the memory problem](../02_kv_cache.md#the-cost-memory) this whole section is about. The right column is [reach is not recall](./05_sliding_window.md#reach-is-not-recall).

## The idea

The two kinds of work a layer does are not equally common:

- Most of it is **local**: grammar, the current statement, which bracket is open, what the last sentence said.
- Some of it is **long-range**: the definition of a function from an earlier file, an instruction from the system prompt, a name introduced ten pages ago.

So do not make every layer pay for the whole context. Give some layers a small window, and let the others look at everything.

<img src="images/hybrid_information_path.svg" alt="Two diagrams of 16 tokens and 4 layers, showing what the last token of the top layer is built from. Left, four local layers with W = 3: the reach widens by 2 tokens per layer and ends at input token 7, so tokens 0 to 6 are invisible. Right, three local layers then one global layer: layer 4 reads all 16 positions of layer 3 directly, so the last token is built from every input token." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: drawn for these notes.*

One global layer changes the picture completely:

- It reads **every** earlier position directly. Any token is one hop away, at any distance.
- What it reads at those positions is not the raw token but the output of the local layers below: each position already summarizes its own neighbourhood.
- The local layers above it then work with the result in their own neighbourhood.

A useful way to hold it: local layers build and refine a description of each position from its surroundings, and global layers move information between far-apart positions. A model alternates between the two several times. The [Longformer paper](https://arxiv.org/abs/2004.05150), an early model that combined the two kinds of attention, describes the same split: "the local attention is primarily used to build contextual representations, while the global attention allows Longformer to build full sequence representations for prediction". (In Longformer a few chosen tokens attend globally, not whole layers.)

Checked with the [`AttentionStack`](./05_sliding_window.md#reach-how-far-information-travels) of the previous page. `None` means a global layer.

```python
torch.manual_seed(0)
local_only = AttentionStack([3, 3, 3, 3])        # four local layers, W = 3
hybrid = AttentionStack([3, 3, 3, None])         # three local, then one global

reached_by_token_0(local_only, 16)  # [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
reached_by_token_0(hybrid, 16)      # [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
```

With only local layers, token 0 reaches positions 0 to 8 (`4 × 2 + 1 = 9`) and no further. With one global layer it reaches all 16. Putting the global layer first (`[None, 3, 3, 3]`) gives the same result.

## What each layer keeps

Every layer has its own cache with its own policy. Global layers keep all `S` tokens. Local layers keep the last `W`.

<img src="images/hybrid_cache_per_layer.svg" alt="The KV cache of an 8-layer hybrid model after 24 tokens with W = 4. Layers 4 and 8 are global and keep all 24 tokens. Layers 1, 2, 3, 5, 6, 7 are local and keep only the last 4 tokens, the other 20 are evicted. Kept: 2 times 24 plus 6 times 4 = 72 token-layers. With 8 global layers it would be 8 times 24 = 192." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: drawn for these notes.*

The same in code. Decode with per-layer caches, compare with a full pass, and look at the cache lengths:

```python
torch.manual_seed(1)
x = torch.randn(1, 16, 8)
ref, _ = hybrid(x)                               # all 16 tokens at once

out, caches = hybrid(x[:, :10])                  # prefill: 10 tokens
steps = []
for t in range(10, 16):                          # decode 6 tokens, one at a time
    o, caches = hybrid(x[:, t:t + 1], caches)
    steps.append(o)

torch.allclose(ref[:, 10:], torch.cat(steps, dim=1), atol=1e-5)      # True
[c[0].shape[2] for c in caches]                  # [2, 2, 2, 16]   tokens per layer
```

The global layer holds all 16 tokens. The three local layers hold `W − 1 = 2` each: between two steps one entry fewer than the window is enough, because [the next token brings its own](./05_sliding_window.md#code).

## Cache size

With `L_g` global layers and `L_l` local layers:

$$
\text{cache size} = B \times \big( L\_g \times S + L\_l \times \min(S, W) \big) \times 2 \times G \times H \times \text{bytes per number}
$$

Compared with the same model with every layer global (`L = L_g + L_l`):

$$
\frac{\text{hybrid}}{\text{all global}} = \frac{L\_g}{L} + \frac{L\_l}{L} \times \frac{\min(S, W)}{S} \ \xrightarrow{\ S \gg W\ } \ \frac{L\_g}{L}
$$

Three things to read from this:

- **For long contexts the cache is the fraction of global layers.** One global layer in six gives a cache six times smaller. The window size hardly matters any more.
- **The cache still grows linearly with the context.** Hybrid attention lowers the slope. It does not make the cache flat, as pure SWA does.
- **For short contexts (`S ≤ W`) there is no saving**, as with pure SWA.

<img src="images/hybrid_cache_vs_context.svg" alt="Line chart of KV cache size in GB against context length from 0 to 128K tokens, for a model with the shape of Gemma 3 27B: 62 layers, 16-bit numbers. Every layer global: a straight line reaching 66.6 GB at 128K. Hybrid with 52 local and 10 global layers and W = 1024: a straight line with a much lower slope, reaching 11.2 GB at 128K. Every layer local: flat at 0.52 GB after 1,024 tokens." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: drawn for these notes from the formula above, with Gemma 3 27B's published configuration.*

| Context | Every layer global | Hybrid (52 local + 10 global, `W = 1024`) | Every layer local |
|---|---|---|---|
| 1,024 | 0.52 GB | 0.52 GB | 0.52 GB |
| 8,192 | 4.16 GB | 1.11 GB | 0.52 GB |
| 32,768 | 16.64 GB | 3.12 GB | 0.52 GB |
| 131,072 | 66.57 GB | 11.17 GB | 0.52 GB |

At 128K, the 52 local layers together hold 0.44 GB. The other 10.74 GB is the 10 global layers. **After going hybrid, the cache is the global layers.**

```python
def hybrid_cache_gb(tokens, global_layers, local_layers, window, kv_global,
                    kv_local=None, bytes_per_number=2):
    """KV cache of one request, in GB.

    kv_*: numbers one token leaves in one layer of that kind (2 x G x H).
    """
    kv_local = kv_local or kv_global
    in_global = global_layers * tokens * kv_global
    in_local = local_layers * min(tokens, window) * kv_local
    return (in_global + in_local) * bytes_per_number / 1e9


kv = 2 * 16 * 128                              # Gemma 3 27B: 16 KV heads x 128
hybrid_cache_gb(131_072, 10, 52, 1024, kv)     # 11.17   hybrid, as released
hybrid_cache_gb(131_072, 62, 0, 1024, kv)      # 66.57   every layer global
hybrid_cache_gb(131_072, 0, 62, 1024, kv)      # 0.52    every layer local
```

### Checking the formula against the papers

The formula counts only the key and value tensors of one request. Three published sets of numbers to hold it against.

**1. Gemma 3 report, Figures 5 and 6: reproduced.** [Figure 6](https://arxiv.org/abs/2503.19786) plots the cache of a 2B model against the context length. Read off the chart at 128K: about 7,000 MB with every layer global, and a little over 1,000 MB with 5 : 1 and `W = 1024`.

```python
kv_2b = 2 * 4 * 256                                    # Gemma 2 2B: 4 KV heads x 256
int8 = dict(bytes_per_number=1)
hybrid_cache_gb(131_072, 26, 0, 1024, kv_2b, **int8)   # 6.98   26 layers, all global
hybrid_cache_gb(131_072, 4, 22, 1024, kv_2b, **int8)   # 1.12   26 layers, 5 : 1
```

This takes two things that the report does not state: that its "2B" ablation model has the shape of Gemma 2 2B (26 layers, 4 KV heads of dimension 256), and that the cache entries are 8-bit. With both, the formula lands on the curves, and on the bars of Figure 5 as well.

**2. Gemma 4 report, Table 3: reproduced, if a global layer stores one tensor per token.** The [table](https://arxiv.org/abs/2607.02770) gives the cache at 32K with int8 entries for all five models.

```python
# cached global layers, cached local layers, W, numbers per token: global, local
gemma4 = {
    "E2B":     (3, 12, 512, 2 * 1 * 512, 2 * 1 * 256),  # 15 of 35 layers keep a cache
    "E4B":     (4, 20, 512, 2 * 2 * 512, 2 * 2 * 256),  # 24 of 42
    "12B":     (8, 40, 1024, 2 * 1 * 512, 2 * 8 * 256),
    "26B-A4B": (5, 25, 1024, 2 * 2 * 512, 2 * 8 * 256),
    "31B":     (10, 50, 1024, 2 * 4 * 512, 2 * 16 * 256),
}
for name, (lg, ll, w, kv_g, kv_l) in gemma4.items():
    both = hybrid_cache_gb(32_768, lg, ll, w, kv_g, kv_l, **int8)
    once = hybrid_cache_gb(32_768, lg, ll, w, kv_g // 2, kv_l, **int8)
    print(f"{name:8s} {both:.2f} {once:.2f}")
```

| Model | Reported | Formula, keys and values both stored | Formula, one tensor per token in global layers |
|---|---|---|---|
| E2B | 0.05 GB | 0.10 GB | 0.05 GB |
| E4B | 0.14 GB | 0.28 GB | 0.14 GB |
| 12B | 0.28 GB | 0.44 GB | 0.30 GB |
| 26B-A4B | 0.28 GB | 0.44 GB | 0.27 GB |
| 31B | 1.10 GB | 1.76 GB | 1.09 GB |

- The last column matches the report within 8% for all five models. The shapes are the ones in the Hugging Face configs, explained [further down](#shape-per-layer-type).
- For 12B, 26B-A4B and 31B, one tensor instead of two is what reusing keys as values allows. That is half the cache of a global layer, where the report's text says 37.5%. With 37.5% the 31B would come to 1.26 GB.
- For E2B and E4B I cannot explain the last column: according to the report they do not reuse keys as values.

**3. Gemma 3 report, Table 3: not reproduced.** For the 27B model at 32K, with the cache "quantized in 8 bits", the table lists 54.0 GB without the cache and 72.7 GB with it, so 18.7 GB of cache.

```python
hybrid_cache_gb(32_768, 10, 52, 1024, kv, **int8)      # 1.56   Gemma 3 27B at 32K
```

The table is 12 times larger than the formula, for all four model sizes in it (1B, 4B, 12B, 27B), while the figures of the same report fit. The report does not say how the table was measured, and I cannot explain the factor.

Use the formula for comparing designs, and measure a real runtime for capacity planning.

### Compute

The same split applies to attention work. A new token computes `S` scores per head in each global layer and `min(S, W)` in each local layer:

$$
\text{scores per new token, per head} = L\_g \times S + L\_l \times \min(S, W)
$$

The feed-forward or MoE layers are unchanged. So the speed-up of the whole model is smaller than the reduction of the cache, and it grows with the context length.

## The design knobs

Every hybrid model is a choice of these:

| Knob | Choices seen in released models | What it trades |
|---|---|---|
| **Ratio** local : global | 1 : 1, 3 : 1, 4 : 1, 5 : 1 | cache slope against how often far-apart positions can exchange information |
| **Window** `W` | 128, 512, 1024, 4096 | cost of the local layers against how much each reads directly |
| **Placement** | global layer at the start or at the end of each group | whether layer 1 sees everything, and whether the last layer does |
| **Position encoding** | different RoPE settings for the two kinds of layer, or none at all in global layers | see below |
| **Shape** | different head counts or head sizes for the two kinds of layer | see below |

<img src="images/hybrid_layer_patterns.svg" alt="One row per model, one cell per layer, blue for global and orange for local. Llama 3 8B: 32 layers, all global. Mistral 7B v0.1: 32 layers, all local, W = 4096. Gemma 2 9B: 42 layers alternating local, global, starting local, W = 4096. Gemma 3 27B: 62 layers, five local then one global, W = 1024. Gemma 4 31B: 60 layers, five local then one global, W = 1024. gpt-oss-20b: 24 layers alternating local, global, W = 128. Laguna XS.2: 40 layers, one global then three local, W = 512. Laguna S 2.1: 48 layers, one global then three local, W = 512." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: drawn for these notes from each model's published `config.json`.*

### Placement

- **Gemma and gpt-oss start each group with local layers** and end it with the global one. In Gemma 2, Gemma 4 and gpt-oss the last layer of the model is global. (The Hugging Face config class of Gemma 4 enforces it: "Last layer must use `full_attention`".) In Gemma 3 27B it is not: 62 is not a multiple of 6, so layers 61 and 62 are local.
- **Laguna starts each group with the global layer.** Layer 1 is global, and the last three layers are local.

I did not find a published comparison of the two orders. Both give every token a path to every earlier token after the first group.

### Position encoding per layer type

A local layer only ever compares positions less than `W` apart. A global layer compares positions at any distance up to the context length. The two need different things from [RoPE](../../00_llm_core/positional_encoding/03_rope.md). Command R7B, Gemma 3, Gemma 4 and Laguna treat the two kinds of layer differently. Gemma 2 and gpt-oss use one setting everywhere.

| Model | Local layers | Global layers |
|---|---|---|
| Gemma 2 | base 10,000, the same in every layer | the same |
| Command R7B | RoPE | no positional encoding at all |
| Gemma 3 | base 10,000 | base 1,000,000, with positions rescaled by 8 to go from 32K in training to 128K |
| Gemma 4 | base 10,000, all dimensions rotated | base 1,000,000, a quarter of the dimensions rotated ("p-RoPE with p = 0.25") |
| Laguna XS.2 | base 10,000, all dimensions rotated | base 500,000, half of the dimensions rotated, YaRN for context extension |
| gpt-oss | base 150,000 with YaRN, the same in every layer | the same |

Three ideas are at work:

- **A larger base in global layers** (Gemma 3). The base sets how slowly the [slowest pair](../../00_llm_core/positional_encoding/03_rope.md#fast-and-slow-pairs) of dimensions turns. With base 10,000 it completes a full turn in somewhat less than `2π × 10,000 ≈ 63,000` positions, which is far more than any window but less than a 128K context. With base 1,000,000 the slowest wavelength is roughly a hundred times longer. The Gemma 3 report: "We increase RoPE base frequency from 10k to 1M on global self-attention layers, and keep the frequency of the local layers at 10k."
- **Less rotation in global layers** (Command R7B, Gemma 4, Laguna). Part of every head in a global layer is not rotated. Those dimensions carry no position: there the query and the key are compared on content alone, at any distance. The local layers keep full rotation. The three models take it to different lengths:
  - **Laguna** rotates half of each head, and that half still covers the whole range of speeds, fast to slow.
  - **Gemma 4** rotates a quarter of each head, and it is the fastest quarter. In the Hugging Face implementation, the slowest pair that still rotates in a global layer of the 31B model completes a turn in about 190 positions. So these layers encode position only at a fine scale, and the base of 1,000,000 does not give them long wavelengths.
  - **Command R7B** rotates nothing in its global layers.
- **Context extension only where it is needed.** Only global layers ever see large offsets. Poolside's report on Laguna XS.2: both context-extension stages (4K to 32K, then to 128K) "apply YaRN to global attention layers only", and the last step to 256K was done "without any training by doubling the RoPE scale in the global attention layers". Gemma 3's rescaling by 8 is likewise applied to the global layers only. gpt-oss is the exception in code but not in effect: its model card says YaRN is there to "extend the context length of dense layers to 131,072 tokens", and the reference implementation uses the same RoPE in every layer, including the local ones that never see an offset above 127.

### Shape per layer type

Since the cache is now almost entirely the global layers, they are where a smaller per-token footprint pays, and the local layers can afford to be generous. Two models use this.

**Laguna XS.2** gives the local layers more query heads: 64 against 48 in the global layers, with 8 KV heads in both. The cache per token is the same in both kinds of layer. The extra query heads cost compute only inside the window.

**Gemma 4** shrinks what a token leaves in a global layer, in two ways (31B numbers):

| | Local layer | Global layer |
|---|---|---|
| KV heads × head dimension | 16 × 256 | 4 × 512 |
| Keys and values | separate projections | one projection: "values = keys" |
| RoPE | all dimensions | a quarter of the dimensions |
| Numbers per token, stored separately | 8,192 | 4,096 |
| Numbers per token, with the report's 37.5% | | 2,560 |

The [Gemma 4 report](https://arxiv.org/abs/2607.02770): "We improve memory efficiency by re-using keys as values in the global attention layers (except in E2B and E4B), i.e., values = keys. We encode position with p-RoPE with p = 0.25 on global attention layers and with RoPE on local attention layers, effectively reducing the global KV cache by 37.5%."

<img src="images/gemma4_shared_key_value_cache.svg" alt="One token in a Gemma 4 global layer, where keys equal values and a quarter of the key is rotated. Stored separately: a key (one quarter rotated, three quarters not rotated) and a value (not rotated), 2.0 in total. Stored once: the value, plus only the rotated quarter of the key, because the rest of the key is the value. 1.25 in total, which is 37.5 percent less than 2.0." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: drawn for these notes.*

The report gives the 37.5% without the arithmetic. This reading reproduces it exactly: the key and the value come from the same projection, and the key differs from the value only where it is rotated, which is a quarter of it. So a runtime can store the value, plus the rotated quarter of the key: 1.25 instead of 2, and `0.75 / 2 = 37.5%`.

**Note:** how much of this is realised depends on the runtime.

- The Hugging Face implementation computes the key and the value from one projection but puts both tensors in the cache: no saving. They are also normalized separately there (the key with a learned per-dimension scale, the value without), so "the rest of the key is the value" holds up to that fixed scale.
- The report's own memory table fits a third accounting, one stored tensor per token, which is a saving of 50%. See [the check above](#checking-the-formula-against-the-papers).

For Gemma 4 31B at its full 262,144 tokens:

```python
S = 262_144
local, glob = 2 * 16 * 256, 2 * 4 * 512        # 8,192 and 4,096 numbers per token
hybrid_cache_gb(S, 60, 0, 1024, local)         # 257.70   all global, local shape
hybrid_cache_gb(S, 10, 50, 1024, local)        # 43.79    hybrid 5 : 1, one shape
hybrid_cache_gb(S, 10, 50, 1024, glob, local)  # 22.31    + 4 wide KV heads in global
hybrid_cache_gb(S, 10, 50, 1024, 2560, local)  # 14.26    + 37.5% less in global
```

The hybrid layout gives 5.9×, fewer KV heads in the global layers another 2×, and the reuse of keys as values another 1.6×. This is [GQA's lever](./02_gqa.md) pulled only where it matters.

## In real models

Layer counts, windows and patterns are from each model's published `config.json`. The Hugging Face fields are `layer_types` and `sliding_window`, or `sliding_window_pattern` in older Gemma 3 configs.

- Google's Gemma 2 and Gemma 3 repositories are gated, so their values were read from two public mirrors. The mirrors agree with each other, and with the reports where the reports give the value. The window of 512 in Gemma 3 1B is in the configs only.
- The configs of Mistral 7B and Gemma 2 hold only the window. That every layer of Mistral 7B v0.1 uses it, and that Gemma 2 starts with a local layer, is how the `transformers` implementation of each model reads the config.

| Model | Layers | Local | Global | Window `W` | Pattern | Max context |
|---|---|---|---|---|---|---|
| Mistral 7B v0.1 | 32 | 32 | 0 | 4096 | all local | 32,768 |
| Gemma 2 9B | 42 | 21 | 21 | 4096 | local, global | 8,192 |
| Gemma 3 1B | 26 | 22 | 4 | 512 | 5 local, 1 global | 32,768 |
| Gemma 3 27B | 62 | 52 | 10 | 1024 | 5 local, 1 global | 131,072 |
| Gemma 4 E2B | 35 | 28 | 7 | 512 | 4 local, 1 global | 131,072 |
| Gemma 4 31B | 60 | 50 | 10 | 1024 | 5 local, 1 global | 262,144 |
| gpt-oss-20b | 24 | 12 | 12 | 128 | local, global | 131,072 |
| gpt-oss-120b | 36 | 18 | 18 | 128 | local, global | 131,072 |
| Laguna XS.2 | 40 | 30 | 10 | 512 | 1 global, 3 local | 262,144 |
| Laguna S 2.1 | 48 | 36 | 12 | 512 | 1 global, 3 local | 1,048,576 |
| Laguna M.1 | 70 | 0 | 70 | none | all global | 262,144 |

The KV cache of one request at the maximum context, 16-bit, from `hybrid_cache_gb`:

| Model | Context | As released | If every layer were global | Smaller by |
|---|---|---|---|---|
| Mistral 7B v0.1 | 32,768 | 0.54 GB | 4.29 GB | 8.0× |
| Gemma 2 9B | 8,192 | 2.11 GB | 2.82 GB | 1.3× |
| Gemma 3 27B | 131,072 | 11.17 GB | 66.57 GB | 6.0× |
| Gemma 4 31B | 262,144 | 22.31 GB | 236.22 GB | 10.6× |
| gpt-oss-20b | 131,072 | 3.22 GB | 6.44 GB | 2.0× |
| gpt-oss-120b | 131,072 | 4.84 GB | 9.66 GB | 2.0× |
| Laguna XS.2 | 262,144 | 10.80 GB | 42.95 GB | 4.0× |
| Laguna S 2.1 | 1,048,576 | 51.62 GB | 206.16 GB | 4.0× |

- "If every layer were global" keeps each layer's own shape.
- For Mistral 7B v0.1, 32,768 is `max_position_embeddings` in the config and the sequence length of the paper's 8× example. The paper's own table gives the context as 8,192, where it is 0.54 GB against 1.07 GB: 2×.
- Where all layers have one shape, the factor is close to `L / L_g`, as the formula predicts: 6.2 for Gemma 3 27B, 2 for gpt-oss, 4 for Laguna.
- Gemma 4 31B gains more than its `L / L_g = 6` because its global layers are also slimmer. The row counts keys and values separately. With the report's 37.5% it is 14.26 GB.
- Gemma 2 gains less than its `L / L_g = 2` because its window is half of its context.

### Gemma: from 1 : 1 to 5 : 1

- **Gemma 2** (2024) alternates local and global layers, with `W = 4096` and a context of 8,192. The window is half the context, so the saving is small (1.3×).
- **Gemma 3** (2025) raised the context to 128K, and the [report](https://arxiv.org/abs/2503.19786) names the cache as the reason for changing the architecture: "A challenge with long context is the memory explosion of the KV cache during inference. To reduce this issue, we interleave multiple local layers between each global layer, and assign a smaller span of only 1024 tokens to the local layers." The ratio went to 5 : 1 and the window from 4,096 to 1,024 (512 in the 1B model).
- **Gemma 4** (2026) keeps the layout: "We conserve a 5:1 ratio of local sliding window to global self-attention (4:1 for the 2.3B model)", the 2.3B model being E2B. The window is 1,024 in the 12B, 26B and 31B models and 512 in E2B and E4B. What changed is the global layers:
  - In 12B, 26B and 31B they have fewer KV heads and reuse keys as values, [as shown above](#shape-per-layer-type).
  - In E2B and E4B, keys and values are instead **shared across layers**: "we share the KV cache with ratios of 20/35 and 18/42 for the E2B and E4B model". The last 20 of E2B's 35 layers (18 of 42 in E4B) compute no keys and values of their own. They attend over those of the last earlier layer of the same kind, and they keep no cache.

### gpt-oss: the smallest window

OpenAI's open-weight models alternate 1 : 1, starting with a local layer, with a window of only **128** tokens. The [model card](https://arxiv.org/abs/2508.10925) describes it in one sentence: "Following GPT-3, attention blocks alternate between banded window and fully dense patterns, where the bandwidth is 128 tokens." Both layer types have 64 query heads of dimension 64 and 8 KV heads, and in OpenAI's reference code both use the same RoPE settings. The model card has no ablation of the layout.

With half of the layers global, the cache is halved and no more. The tiny window makes the local half almost free: at 131,072 tokens the 12 local layers of gpt-oss-20b hold 0.003 GB of the 3.22 GB.

### Laguna: global first, different heads

Poolside's Laguna XS.2 and S 2.1 are MoE coding models with a 3 : 1 layout. Their larger and earlier sibling, Laguna M.1, has global attention in all 70 layers. The [technical report](https://poolside.ai/assets/laguna/laguna-m1-xs2-technical-report.pdf) lists the hybrid layout as the first of four changes from M.1 to XS.2: "the more efficient attention mechanism described above replaces global attention on every layer in LAGUNA M.1." The XS.2 model card gives the purpose: sliding window attention "in 30 out of 40 layers for fast inference and low KV cache requirements".

What is specific to Laguna, from the report, the configs and the model code:

- **The global layer comes first in each group of four.** `layer_types` starts `full_attention, sliding_attention, sliding_attention, sliding_attention`.
- **More query heads in local layers**: 64 against 48 in XS.2, and 72 against 48 in S 2.1, with 8 KV heads of dimension 128 everywhere (`num_attention_heads_per_layer`).
- **Separate RoPE per layer type**, as in the [table above](#position-encoding-per-layer-type) (`rope_parameters.full_attention` and `rope_parameters.sliding_attention`).
- **A gate on each head's output.** After attention, the output of every head is multiplied by `softplus(g_proj(x))`: one number per head, computed from the token's own hidden state. Gating is not specific to the hybrid layout. M.1 has it too, with one gate per element of the output instead of one per head.
- **The choices came out of an ablation**, including the window size. The numbers are in [the quality section](#what-it-costs-in-quality).

The S 2.1 model has a context of 1,048,576 tokens. With 12 global layers out of 48 its cache at full context is 51.6 GB at 16 bits instead of 206 GB. The XS.2 model card also lists a "KV cache in FP8": 8 bits per number instead of 16, which halves the cache again. The report, about Poolside's own training runs at 131,072 tokens: "at this context length the KV cache dominates inference-replica memory, and storing it in FP8 roughly doubles the number of concurrent trajectories a single replica can carry."

### Command R7B: global layers without position

Cohere's Command R7B (December 2024) is a 3 : 1 model. Its repository is gated, so it is missing from the tables above. What is public is its implementation in `transformers` (model type `cohere2`):

- The config class defaults to `sliding_window = 4096` and to one global layer after every three local ones.
- The documentation: "The model features three layers with sliding window attention and ROPE for efficient local context modeling and relative positional encoding. A fourth layer uses global attention without positional embeddings, enabling unrestricted token interactions across the entire sequence."
- In the code, RoPE is applied only in layers that have a window.

So its global layers match on content alone. Gemma 4 and Laguna later moved in the same direction, without going all the way.

### An encoder does it too

[ModernBERT](https://arxiv.org/abs/2412.13663) (an encoder, so not causal) uses the same recipe: "every third layer employs global attention with a RoPE theta of 160,000 and the remaining layers use a 128 token, local sliding window attention with a RoPE theta of 10,000". An encoder has no KV cache. There the gain is compute and memory on long inputs.

## What it costs in quality

Three published pieces of evidence.

### Gemma 3: perplexity hardly moves

The [Gemma 3 report](https://arxiv.org/abs/2503.19786) (Section 5.2) varies the layout on small text-only models and measures perplexity on a validation set:

| Ablation | Result, in the report's words |
|---|---|
| Ratio from 1 : 1 to 7 : 1, on 2B and 9B models (Figure 3) | "The impact is minimal, even with 7-to-1 local to global." |
| Window from 4,096 down to 512, on two 2B models (Figure 4) | "The sliding window can be reduced significantly without impacting perplexity." |
| Memory at 32K context, on a 2B model (Figure 5) | every layer global: the KV cache is "a memory overhead of 60%" on top of the model. With 3 local layers per global one and `W = 1024` (the report writes this ratio as "1:3"): "less than 15%" |

In the two perplexity figures the plotted change stays within a few hundredths. [Gemma 2's result](./05_sliding_window.md#changing-w-at-inference) that the window can be cut from 4,096 to 1,024 after training points the same way.

**Note:** perplexity is an average over all tokens, and most tokens are predicted from nearby context. Tasks that depend on precise long-range retrieval are the ones a hybrid layout could hurt, and they move the average least. Read "no loss" here as "no loss in average next-token prediction".

### Laguna: a controlled ablation with long-context benchmarks

Poolside's [report](https://poolside.ai/assets/laguna/laguna-m1-xs2-technical-report.pdf) (Appendix A.2, Table 9) is the most direct test I found. It has six variants of one 22-layer MoE model (16.6B parameters, 2.3B active), and "only the attention design (window, gating, θswa, RoPE coverage, head allocation) varies between rows". Each row adds to the row above. Higher is better.

| Architecture, as labelled in the report | 4K avg | 32K avg | 128K avg |
|---|---|---|---|
| Dense GA, full RoPE, full gating | 0.5389 | 0.308 | 0.290 |
| + SWA-1024 (interleaved 3:1) | 0.5292 | 0.274 | 0.267 |
| + per-head gating, θswa = 10,000 | 0.5328 | 0.267 | 0.272 |
| + GA Partial RoPE (50%) | 0.5425 | 0.266 | 0.284 |
| + SWA-512 | 0.5449 | 0.285 | 0.304 |
| + 48 GA / 64 SWA Q-heads, k_dense = 1 (final ablation architecture) | 0.5455 | 0.305 | 0.296 |

- GA is global attention. SWA-1024 is a sliding window of 1,024 tokens. θswa is the RoPE base of the local layers. The report does not define k_dense. I read it as the number of dense (non-MoE) layers at the bottom of the model, which the report says went from 3 in M.1 to 1 in XS.2.
- The 4K average is over 10 standard benchmarks (among them MMLU, HellaSwag, MultiPL-E). The 32K and 128K averages are over 4 long-context tasks each (APTBench, RULER QA, GSMInfinite, LongBenchV2-Academic).
- Noise: "Five reruns of the baseline give a standard deviation of ∼0.0026 on the 4K Avg, so we treat differences below ∼0.005 as within noise." No figure is given for the two long-context averages.

What the table shows:

- **Adding local layers, and nothing else, costs quality at every length.** The second row is below the first by 0.010 at 4K, twice the noise threshold, and it drops from 0.308 to 0.274 at 32K and from 0.290 to 0.267 at 128K.
- **The loss was recovered without going back to global layers.** The final row is above the all-global baseline at 4K (0.5455 against 0.5389, more than the noise threshold) and at 128K (0.296 against 0.290), and just below it at 32K (0.305 against 0.308).
- **Three steps did the recovering, each on different columns.** Partial RoPE in the global layers: +0.010 at 4K and +0.012 at 128K. The smaller window: +0.019 at 32K and +0.020 at 128K. The last row, with the head counts and k_dense: +0.020 at 32K, and −0.008 at 128K.
- **A smaller window was better here**, not worse, at 32K and 128K. At 4K the two windows are within noise of each other.

**Note:** the rows are cumulative, in one order, so the table does not say what each change would do on its own. The last row changes two things at once. The long-context averages are single runs over four tasks with no noise estimate, so gaps of a few thousandths there mean little. And this is one proxy model. What it does show: a hybrid layout is not free by default, and in this model the loss could be made up by tuning the rest of the attention design (base, partial rotation, window, head counts) instead of adding global layers back.

### Gemma 4: hybrid models that retrieve at 128K

The [Gemma 4 report](https://arxiv.org/abs/2607.02770) (Table 9, "without thinking") has long-context scores for two 5 : 1 models with `W = 1024`:

| Benchmark | Context | Gemma 3 27B | Gemma 4 31B |
|---|---|---|---|
| RULER, accuracy | 32K | 91.1 | 96.8 |
| RULER, accuracy | 128K | 66.0 | 96.4 |
| LOFT text retrieval, recall | 128K | 8.6 | 79.5 |

A 5 : 1 layout does not prevent strong long-range retrieval (Gemma 4 31B), and it does not guarantee it (Gemma 3 27B at 128K).

**Note:** this is not an ablation. The two generations differ in training, data, positional encoding and size, and neither is compared with an all-global version of itself.

## Using it

### Plan memory with the right formula

Three regimes for one request:

| Context | Cache behaves like |
|---|---|
| `S ≤ W` | a model with every layer global. No saving |
| `S` a few times `W` | in between. Compute it |
| `S ≫ W` | `L_g / L` of an all-global model |

For capacity planning (how many concurrent requests fit), use the third row only when requests really are long. A server full of 500-token chats on a Gemma 3 model gains nothing from the layout.

### The global layers are the remaining cost

Anything that shrinks the cache further should be aimed at them: fewer KV heads or shared keys and values in global layers (Gemma 4), or a cache in 8 bits (Laguna). Making the window smaller helps very little once `S ≫ W`. In the Gemma 3 27B example, halving the window to 512 would save 0.22 GB out of 11.17.

### Rewinding and prompt caching

The [limits of a sliding window cache](./05_sliding_window.md#evicted-tokens-are-gone) apply to the local layers of a hybrid model. The global layers could be truncated to any earlier point, but the local layers cannot, and a model's state is only usable if all layers are at the same position. So a hybrid model's cache can only move forward, unless the runtime keeps the full local caches (llama.cpp's `--swa-full`) or snapshots of them (its context checkpoints).

### Check the runtime

- **Per-layer cache policy.** The runtime must keep a different number of tokens per layer. Hugging Face `transformers` builds the cache from `layer_types`, with a `DynamicSlidingWindowLayer` for each local layer. llama.cpp uses two caches, "one for the non-SWA and one for the SWA layers of the model".
- **Per-layer everything else.** Laguna needs a different number of query heads per layer, Gemma 4 a different head size and KV head count, and Laguna and Gemma different RoPE tables per layer type. A runtime written for uniform layers needs explicit support for each such model.
- **Measure.** Run a request much longer than `W` and compare memory with the formula.

### When designing or choosing a model

| Situation | What fits |
|---|---|
| Long contexts, memory-bound serving, on-device | hybrid, with a high local : global ratio |
| Short contexts only | the layout does not matter. Pick on quality |
| Precise retrieval over a very long context is the main task | check long-context benchmarks (RULER and similar), not perplexity. If a hybrid model is weak there, the alternatives are more global layers, or all global |
| Unbounded streams where old context may be forgotten | pure SWA is the only layout with a flat cache |

If you design one: do not only swap the mask. The Laguna ablation suggests tuning the RoPE of both layer types, the window, and the head counts together with the layout, and judging on long-context tasks.

### Combining with the rest of this section

Hybrid attention is independent of how keys and values are stored:

| Technique | Shrinks | Used in |
|---|---|---|
| [GQA](./02_gqa.md) | numbers per token, per layer | every decoder in the tables above |
| Sliding window | tokens per layer | all of them except Laguna M.1 |
| Hybrid layout | the number of layers that keep every token | Gemma, Command R7B, gpt-oss, Laguna XS and S |
| Keys reused as values | numbers per token in global layers | Gemma 4 12B, 26B, 31B |
| KV sharing across layers | the number of layers that keep anything | Gemma 4 E2B, E4B |
| Cache in 8 bits | bytes per number | Laguna (FP8). The Gemma reports also quote their cache sizes for 8-bit entries |
| [MLA](./03_mla.md) | numbers per token, per layer | DeepSeek, with all layers global |

They multiply. No model on this page combines MLA with a hybrid layout.

## Timeline

| Year | Work | Contribution |
|---|---|---|
| 2019 | [Sparse Transformers](https://arxiv.org/abs/1904.10509) (Child et al.) | attention restricted to fixed sparse patterns, including a band of previous positions |
| 2020 | [Longformer](https://arxiv.org/abs/2004.05150) (Beltagy et al.) | sliding window attention in an encoder, with a few tokens that attend globally |
| 2020 | [GPT-3](https://arxiv.org/abs/2005.14165) | "alternating dense and locally banded sparse attention patterns in the layers of the transformer" |
| 2023 Sep | [Mistral 7B](https://arxiv.org/abs/2310.06825) v0.1 | SWA in every layer of an open LLM, and the rolling buffer cache |
| 2023 Dec | Mistral 7B v0.2 | sliding window removed |
| 2024 | [Gemma 2](https://arxiv.org/abs/2408.00118) | 1 : 1 local and global layers, `W = 4096` |
| 2024 Dec | Command R7B (Cohere) | 3 : 1, `W = 4096`, global layers without positional encoding |
| 2024 Dec | [ModernBERT](https://arxiv.org/abs/2412.13663) | the same recipe in an encoder |
| 2025 Mar | [Gemma 3](https://arxiv.org/abs/2503.19786) | 5 : 1, `W = 1024`, separate RoPE bases, perplexity ablations |
| 2025 Aug | [gpt-oss](https://arxiv.org/abs/2508.10925) | 1 : 1, `W = 128` |
| 2026 | [Gemma 4](https://arxiv.org/abs/2607.02770) | slimmer global layers: fewer KV heads, keys reused as values, partial RoPE |
| 2026 | [Laguna XS.2](https://poolside.ai/assets/laguna/laguna-m1-xs2-technical-report.pdf) | 3 : 1, different head counts and RoPE per layer type, ablation with long-context benchmarks |

## Sources

Everything on this page and the previous one was read from these, on 2026-12-06:

- **Papers and reports:** [Mistral 7B](https://arxiv.org/abs/2310.06825), [Gemma 2](https://arxiv.org/abs/2408.00118), [Gemma 3](https://arxiv.org/abs/2503.19786), [Gemma 4](https://arxiv.org/abs/2607.02770), [gpt-oss model card](https://arxiv.org/abs/2508.10925), [Laguna M.1/XS.2 technical report](https://poolside.ai/assets/laguna/laguna-m1-xs2-technical-report.pdf), [ModernBERT](https://arxiv.org/abs/2412.13663), [Longformer](https://arxiv.org/abs/2004.05150), [GPT-3](https://arxiv.org/abs/2005.14165), [Sparse Transformers](https://arxiv.org/abs/1904.10509).
- **Configurations and model cards** on Hugging Face: `mistralai/Mistral-7B-v0.1`, `Mistral-7B-Instruct-v0.2` and `-v0.3`, `google/gemma-4-*`, `openai/gpt-oss-20b` and `-120b`, `poolside/Laguna-XS.2`, `Laguna-S-2.1` and `Laguna-M.1`, `answerdotai/ModernBERT-base`, and mirrors of Gemma 2 and Gemma 3.
- **Code:** Hugging Face `transformers` ([`cache_utils.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/cache_utils.py), [`masking_utils.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/masking_utils.py), and the Gemma 3, Gemma 4, gpt-oss and Cohere models with their documentation), Mistral's [`cache.py`](https://github.com/mistralai/mistral-inference/blob/main/src/mistral_inference/cache.py) and `transformer_layers.py`, OpenAI's [gpt-oss reference model](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py), Poolside's `modeling_laguna.py`, and llama.cpp pull requests [13194](https://github.com/ggml-org/llama.cpp/pull/13194) and [15293](https://github.com/ggml-org/llama.cpp/pull/15293).

## Summary

- Hybrid attention interleaves local (sliding window) layers with global (full attention) layers: one global layer after every one to five local ones.
- One global layer puts every token one hop away. Local layers do the nearby work at a fixed cost.
- Cache: `L_g × S + L_l × min(S, W)` tokens. For long contexts that is the fraction `L_g / L` of an all-global model. It still grows with the context, with a lower slope.
- After going hybrid, the global layers are nearly all of the cache. That is where Gemma 4 uses fewer KV heads and reuses keys as values.
- Local and global layers differ in more than the mask: RoPE base and how much of a head is rotated (Gemma, Laguna, Command R7B), head counts (Laguna), KV shape (Gemma 4).
- Released layouts: 1 : 1 (Gemma 2, gpt-oss), 3 : 1 (Command R7B, Laguna XS and S), 4 : 1 (Gemma 4 E2B), 5 : 1 (Gemma 3 and the other Gemma 4 models), with windows from 128 to 4,096.
- Quality: perplexity hardly moves (Gemma 3). On long-context benchmarks a naive hybrid lost, and a tuned one came back to the level of the all-global model (Laguna's ablation on one proxy model).
- The cache of a hybrid model cannot be rewound unless the runtime keeps the full local caches or snapshots of them.
