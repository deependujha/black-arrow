# Black Arrow

To-the-point notes and reference on ML performance engineering.

## Sections

| Section | What it covers | Pages |
|---|---|---|
| [LLM Core](./00_llm_core/intro.md) | How an LLM works on the inside | [Journey of a token](./00_llm_core/01_journey_of_token.md), [Attention](./00_llm_core/attention/intro.md), [Positional encoding](./00_llm_core/positional_encoding/intro.md) |
| [LLM Inference](./01_llm_inference/intro.md) | How a trained LLM is run efficiently | [Terminologies](./01_llm_inference/01_terminologies.md), [KV cache](./01_llm_inference/02_kv_cache.md), [Shrinking the KV cache](./01_llm_inference/attention_variants/intro.md), [Mixture of Experts](./01_llm_inference/moe/intro.md), [A DeepSeek block](./01_llm_inference/03_deepseek_block.md) |

## Suggested reading order

1. [Journey of a token](./00_llm_core/01_journey_of_token.md): the whole architecture in one page.
2. [Attention](./00_llm_core/attention/intro.md): the core mechanism, built up step by step.
3. [Positional encoding](./00_llm_core/positional_encoding/intro.md): how the model learns word order, from sinusoids to RoPE.
4. [Terminologies](./01_llm_inference/01_terminologies.md): prefill, decode, TTFT.
5. [KV cache](./01_llm_inference/02_kv_cache.md): why generation is fast, and what it costs in memory.
6. [Shrinking the KV cache](./01_llm_inference/attention_variants/intro.md): multi-query, grouped-query, and latent attention.
7. [Mixture of Experts](./01_llm_inference/moe/intro.md): how large models keep the cost per token low.
8. [A DeepSeek block](./01_llm_inference/03_deepseek_block.md): all of it assembled into one modern transformer block.

Each section's first page lists its pages and the order to read them in.

## How the pages are written

Every topic page has the same three ingredients:

- **The concept**, introduced from the problem it solves.
- **The formulas**, with every symbol explained.
- **Code** that runs the idea on a small example. Worked examples show the output of the code on the same page.

Most of the material follows Vizuara's [Build DeepSeek from Scratch](https://www.youtube.com/playlist?list=PLPTV0NXA_ZSiOpKKlHCyOq9lnp-dLvlms) lecture series. [A DeepSeek block](./01_llm_inference/03_deepseek_block.md#from-the-lectures-to-these-notes) maps each lecture to its page. Where a lecture is loose or a paper is more precise, the page says so in a **Note**.
