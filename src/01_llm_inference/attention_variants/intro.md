# Shrinking the KV cache

The [KV cache](../02_kv_cache.md) makes generation fast and pays for it in memory. For long contexts and many users that memory is the limit. This section covers the attention designs that make the cache smaller. The first four pages cover three of them, in the order they were invented:

- **Multi-query attention (MQA):** all heads share one key and one value.
- **Grouped-query attention (GQA):** heads share keys and values in groups.
- **Multi-head latent attention (MLA):** every head keeps its own keys and values, but they are rebuilt from one small cached vector.

All three keep the cache. They change **what** a token leaves in it.

The last two pages pull a different lever, **how many tokens** a layer keeps:

- **Sliding window attention (SWA):** a layer attends to, and caches, only the last `W` tokens.
- **Hybrid attention:** some layers use a sliding window and the others stay global. In recent models most are local.

## The one factor that can change

From the [KV cache page](../02_kv_cache.md#the-cost-memory), for plain multi-head attention:

$$
\text{cache size} = \underbrace{L \times B \times S}\_{\text{given}} \times \underbrace{2 \times N \times H}\_{\text{per token, per layer}} \times \text{bytes per number}
$$

| Symbol | Meaning | Who decides |
|---|---|---|
| `L` | layers | the model's depth |
| `B` | batch size | how many requests are served |
| `S` | sequence length | the context |
| `2 × N × H` | one key and one value for each of `N` heads of dimension `H` | **the attention design** |

Depth, load, and context are what they are. The first thing an attention design controls is how many numbers **one token leaves in one layer**. Pages 1 to 4 are about that number.

The second thing is less obvious: `S` is the context, but a layer does not have to **keep** all of it. A layer that only attends to the last `W` tokens caches `min(S, W)` of them. Pages 5 and 6 are about that. The two levers are independent and multiply.

## The four designs

<img src="images/mha_gqa_mqa_mla_cached.png" alt="Four panels. Multi-head attention: 8 queries, 8 keys, 8 values, all keys and values cached. Grouped-query attention: 8 queries share 4 keys and 4 values. Multi-query attention: 8 queries share 1 key and 1 value. Multi-head latent attention: 8 queries, 8 keys, 8 values, but the keys and values are projected from one compressed latent, and only that latent is cached." style="background: #fff; padding: 8px; border-radius: 6px;">

*Image: DeepSeek-AI, [DeepSeek-V2](https://arxiv.org/abs/2405.04434), Figure 3. Hatched boxes are what is cached during inference.*

| Design | What one token leaves in the cache, per layer | Numbers | Toy example | DeepSeek-V3 shape |
|---|---|---|---|---|
| Multi-head (MHA) | a key and a value for every head | `2 × N × H` | 16 | 32,768 |
| [Grouped-query](./02_gqa.md) (GQA) | a key and a value for every **group** of heads | `2 × G × H` | 8 | 2,048 |
| [Multi-query](./01_mqa.md) (MQA) | one key and one value | `2 × H` | 4 | 256 |
| [Latent](./03_mla.md) (MLA) | one latent vector, plus [one small positional key](./04_mla_rope.md) | `d_c + d_R` | 4 + 2 | 512 + 64 = 576 |

- Toy example: `N = 4`, `H = 2`, `G = 2`, `d_c = 4`, `d_R = 2`.
- DeepSeek-V3 shape: `N = 128`, `H = 128`, `d_c = 512`, `d_R = 64`. The GQA column uses `G = 8`.

Two different ways of getting there:

| | MQA and GQA | MLA |
|---|---|---|
| Method | **share**: several heads use the same key and value | **compress**: one small vector, expanded into different keys and values for every head |
| Heads | tied together | all different |
| Cost | model quality | a little extra computation |

### At full size

One request with 100,000 tokens of context, on a model with DeepSeek-V3's shape (61 layers), 16-bit numbers:

| Design | Per token | Whole cache |
|---|---|---|
| MHA | 4.0 MB | 399.8 GB |
| GQA, 8 groups | 250 KB | 25.0 GB |
| MQA | 31 KB | 3.1 GB |
| MLA (what DeepSeek uses) | 70 KB | 7.0 GB |

The first three rows are hypothetical. DeepSeek-V3 only exists with MLA.

```python
def kv_cache_gb(numbers_per_token_per_layer, layers=61, tokens=100_000, bytes_per_number=2):
    return numbers_per_token_per_layer * layers * tokens * bytes_per_number / 1e9


kv_cache_gb(2 * 128 * 128)      # 399.8   MHA:  a key and a value in each of 128 heads
kv_cache_gb(2 * 8 * 128)        # 25.0    GQA:  8 key heads and 8 value heads
kv_cache_gb(2 * 1 * 128)        # 3.1     MQA:  1 key head and 1 value head
kv_cache_gb(512 + 64)           # 7.0     MLA:  one latent plus one positional key
```

## What it costs in quality

The DeepSeek-V2 paper trained the same 7B model three times, changing only the attention (Appendix D.1, higher is better):

| Benchmark | MQA | GQA, 8 groups | MHA |
|---|---|---|---|
| BBH | 33.2 | 35.6 | 37.0 |
| MMLU | 37.9 | 41.2 | 45.2 |
| C-Eval | 30.0 | 37.7 | 42.9 |
| CMMLU | 34.6 | 38.4 | 43.5 |

And MLA against MHA at two scales (Appendix D.2):

| | Small MoE, MHA | Small MoE, MLA | Large MoE, MHA | Large MoE, MLA |
|---|---|---|---|---|
| KV cache per token (numbers) | 110.6K | 15.6K | 860.2K | 34.6K |
| BBH | 37.9 | 39.0 | 46.6 | 50.7 |
| MMLU | 48.7 | 50.0 | 57.5 | 59.0 |
| C-Eval | 51.6 | 50.9 | 57.9 | 59.2 |
| CMMLU | 52.3 | 53.4 | 60.7 | 62.5 |

- Sharing costs quality: MQA is below GQA, which is below MHA, on every benchmark.
- MLA matches or beats MHA on seven of the eight comparisons, with a cache 7 to 25 times smaller.

**Note:** the lectures state the ordering "MHA best, GQA middle, MQA worst" without numbers. These tables are the evidence, and they are one lab's ablation. Other papers find smaller gaps: the [MQA paper](https://arxiv.org/abs/1911.02150) reports "only minor quality degradation", and the [GQA paper](https://arxiv.org/abs/2305.13245) reports GQA "close to multi-head attention".

## Reading order

| # | Page | What it adds |
|---|---|---|
| 1 | [Multi-query attention](./01_mqa.md) | One key head and one value head for all query heads. Smallest cache, largest quality cost |
| 2 | [Grouped-query attention](./02_gqa.md) | Key and value heads shared per group. The general class that contains MHA and MQA as special cases |
| 3 | [Multi-head latent attention](./03_mla.md) | Cache one compressed latent, rebuild keys and values from it, and the absorption trick that makes this cheap |
| 4 | [MLA with RoPE](./04_mla_rope.md) | Why rotary encoding breaks the trick, and DeepSeek's decoupled RoPE. The full layer as DeepSeek-V2 and V3 use it |
| 5 | [Sliding window attention](./05_sliding_window.md) | Attending to the last `W` tokens only: the mask, the rolling buffer cache, reach across layers, and Mistral 7B |
| 6 | [Hybrid attention](./06_hybrid_attention.md) | Local and global layers interleaved, the cache formula, and how Gemma, gpt-oss, and Laguna set the knobs |

Before starting: [KV cache](../02_kv_cache.md) and [multi-head attention](../../00_llm_core/attention/04_multi_head_attention.md). Page 4 also needs [RoPE](../../00_llm_core/positional_encoding/03_rope.md). Pages 5 and 6 build only on page 2 (GQA) and can be read without pages 3 and 4. Page 6 also uses RoPE.

## One running example

Pages 1 to 4 use the same toy setup (pages 5 and 6 need longer sequences and use 8 to 16 tokens with the same `d`, `N`, `H`):

- 5 tokens: `the`, `next`, `day`, `is`, `bright`
- model width `d = 8`
- `N = 4` heads of dimension `H = 2`, so the attention width is `N × H = 8`
- one layer, one sequence

```python
import torch

torch.manual_seed(0)
x = torch.randn(1, 5, 8)        # (batch, tokens, d): the input of the attention layer
```

Weights are random and untrained. The examples show shapes, what is cached, and that the cached versions give the same result as the full computation.

## Symbols

The lectures and the DeepSeek papers use different letters. These pages use the letters of the [KV cache page](../02_kv_cache.md):

| Here | Lectures | DeepSeek papers | Meaning |
|---|---|---|---|
| `d` | `d`, `d_model` | `d` | model width |
| `N` | `n`, `N` | `n_h` | number of attention heads (query heads) |
| `H` | `h`, `H` | `d_h` | dimension of one head |
| `G` | `g` | `n_g` | number of key/value heads (groups) in GQA |
| `d_c` | `d_L` | `d_c` | width of the key-value latent in MLA |
| `d_q` | `d_c'` | `d_c'` | width of the query latent in MLA |
| `d_R` | `d_h^R` | `d_h^R` | RoPE dimensions per head in MLA |
| `L`, `B`, `S` | `L`, `B`, `S` | `l` | layers, batch size, sequence length |
| `W` | | | window size of sliding window attention, counting the current token |
| `L_g`, `L_l` | | | number of global and of local layers in a hybrid model |

All formulas use the row-vector convention of the rest of this book: `X` has one row per token, and weights multiply from the right (`Q = X · W_Q`). The papers write column vectors (`q = W^Q h`), so their matrix shapes are the transposes of the ones here.

## Vocabulary

| Term | Meaning |
|---|---|
| Query head | One of the `N` parallel attention computations. Every design keeps `N` of them |
| Key/value head | A set of keys and values that query heads attend over. `N` in MHA, `G` in GQA, 1 in MQA |
| Group | The query heads that share one key/value head |
| Latent | A small vector that stands in for something larger. In MLA, the compressed vector `c` from which keys and values are rebuilt |
| Down-projection | A matrix that maps to a smaller dimension (`W_DKV`: `d → d_c`) |
| Up-projection | A matrix that maps back to a larger dimension (`W_UK`, `W_UV`: `d_c → N × H`) |
| Low-rank | A wide matrix that is the product of two narrow ones. It has many entries but few degrees of freedom |
| Absorption | Multiplying two fixed weight matrices together ahead of time, so one step replaces two |
| Decoupled RoPE | Splitting queries and keys into a part without position and a small part with RoPE |
| Window | The `W` most recent tokens, the only ones a sliding window layer attends to |
| Local layer | A layer with sliding window attention. Its cache holds at most `W` tokens |
| Global layer | A layer with ordinary full attention. Its cache holds every token |
| Eviction | Deleting a token's keys and values from a cache once no later token can attend to them |
| Receptive field (reach) | The input tokens that can influence one output position, through all layers |

## Timeline

| Year | Work | Contribution |
|---|---|---|
| 2017 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Multi-head attention |
| 2019 | [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) (Shazeer) | Multi-query attention |
| 2023 | [GQA](https://arxiv.org/abs/2305.13245) (Ainslie et al.) | Grouped-query attention, and converting multi-head checkpoints to it |
| 2023 to 2024 | Llama 2 70B, Mistral 7B, Llama 3 | GQA becomes the default in open models |
| 2024 May | [DeepSeek-V2](https://arxiv.org/abs/2405.04434) | Multi-head latent attention with decoupled RoPE |
| 2024 Dec | [DeepSeek-V3](https://arxiv.org/abs/2412.19437) | Keeps the same MLA |

Sliding window and hybrid attention have their own history, from Sparse Transformers to Gemma 4. It is in the [timeline of the hybrid attention page](./06_hybrid_attention.md#timeline).

## Source

Pages 1 to 4 follow five lectures of Vizuara's [Build DeepSeek from Scratch](https://www.youtube.com/playlist?list=PLPTV0NXA_ZSiOpKKlHCyOq9lnp-dLvlms) playlist:

1. [Multi-Query Attention Explained](https://www.youtube.com/watch?v=Z6B51Odtn-Y)
2. [Understand Grouped Query Attention (GQA)](https://www.youtube.com/watch?v=kx3rETIxo4Q)
3. [Multi-Head Latent Attention From Scratch](https://www.youtube.com/watch?v=NlDQUj1olXM)
4. [Multi-Head Latent Attention Coded from Scratch in Python](https://www.youtube.com/watch?v=mIaWmJVrMpc)
5. [How DeepSeek exactly implemented Latent Attention: MLA + RoPE](https://www.youtube.com/watch?v=m1x8vA_Tscc)

Pages 5 and 6 (sliding window and hybrid attention) are not from the lectures. They are written from the papers and reports of Mistral 7B, Gemma 2, 3 and 4, gpt-oss and Laguna, from the models' published configurations, from the code of Mistral, OpenAI, Hugging Face `transformers` and Poolside, and from two llama.cpp pull requests. The full list is at the [end of the hybrid attention page](./06_hybrid_attention.md#sources).

Where a lecture is loose or a paper says something more precise, the notes follow the paper and mark it with **Note**. Model configurations quoted on these pages were read from each model's published `config.json` (for Gemma 2 and Gemma 3, whose repositories are gated, from public mirrors). All example outputs come from running the code shown.
