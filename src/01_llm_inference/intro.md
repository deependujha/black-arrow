# LLM Inference

How a trained LLM is run: what a request costs, where the time goes, and the architecture changes that make large models cheaper to serve.

This section assumes the basics from [LLM Core](../00_llm_core/intro.md).

## Pages

| # | Page | What it covers |
|---|---|---|
| 1 | [Terminologies](./01_terminologies.md) | Prefill, decode, TTFT, TPOT |
| 2 | [KV cache](./02_kv_cache.md) | Why generation repeats work, what is cached, the speedup, and the memory cost |
| 3 | [Shrinking the KV cache](./attention_variants/intro.md) | Attention designs that leave less in the cache, in six pages: |
| 3.1 | [Multi-query attention](./attention_variants/01_mqa.md) | One key and one value head shared by all query heads |
| 3.2 | [Grouped-query attention](./attention_variants/02_gqa.md) | Key and value heads shared per group, the default in open models |
| 3.3 | [Multi-head latent attention](./attention_variants/03_mla.md) | Caching one compressed latent, and the absorption trick |
| 3.4 | [MLA with RoPE](./attention_variants/04_mla_rope.md) | Decoupled RoPE: the attention layer as DeepSeek-V2 and V3 use it |
| 3.5 | [Sliding window attention](./attention_variants/05_sliding_window.md) | Attending to and caching only the last `W` tokens, the rolling buffer, reach across layers |
| 3.6 | [Hybrid attention](./attention_variants/06_hybrid_attention.md) | Local and global layers interleaved, as in Gemma, gpt-oss, and Laguna |
| 4 | [Mixture of Experts](./moe/intro.md) | Replacing the single feed-forward network with many experts, a few active per token, in five pages: |
| 4.1 | [Intuition](./moe/01_intuition.md) | Where MoE sits in the transformer, sparsity, what experts learn |
| 4.2 | [Forward pass](./moe/02_forward_pass.md) | Router, top-k, softmax, weighted sum, with a worked example |
| 4.3 | [Balancing](./moe/03_balancing.md) | Auxiliary loss, load balancing loss, capacity factor, and their effect on a real model |
| 4.4 | [DeepSeek's MoE](./moe/04_deepseek.md) | Loss-free balancing, shared experts, fine-grained experts |
| 4.5 | [Code from scratch](./moe/05_code.md) | The full layer in PyTorch inside a small trainable GPT, plus the DeepSeek variant |
| 5 | [A DeepSeek block](./03_deepseek_block.md) | MLA and MoE assembled into one block, where DeepSeek-V3's 671B parameters are, and a map from the lecture series to these notes |

The two ideas of the section, side by side:

| | Shrinking the KV cache | Mixture of Experts |
|---|---|---|
| Changes | the attention sub-layer | the feed-forward sub-layer |
| Saves | **memory** per request: what every token leaves in the cache | **compute** per token: how many parameters run |
| Helps most with | long contexts, many concurrent users | very large models |

## Resources

- [LLM inference lecture playlist](https://www.youtube.com/playlist?list=PL5vCjAyS9QP_Pze76CYAlidc0hpdTXFLV)
- Vizuara, [Build DeepSeek from Scratch](https://www.youtube.com/playlist?list=PLPTV0NXA_ZSiOpKKlHCyOq9lnp-dLvlms): the lecture series behind the KV cache, attention variant, and MoE pages
