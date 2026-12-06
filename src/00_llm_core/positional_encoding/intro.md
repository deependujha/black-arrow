# Positional encoding

**Positional encoding** is how a transformer is told where each token sits in the sequence.

[Attention](../attention/intro.md) has no sense of order. It treats its input as a bag of vectors: `dog bites man` and `man bites dog` give it the same three vectors. Something has to add the position, and there are two places to do it:

```text
token IDs
   │
   ▼
token embedding ──(+ position)──► X        option 1: add a position vector
                                  │                   to the input, once
                                  ▼
                      ┌── transformer block ──┐
                      │  Q = X·W_Q            │
                      │  K = X·W_K            │
                      │  rotate Q and K  ◄────┼──  option 2: inject position
                      │  scores = Q·Kᵀ        │              inside attention,
                      └───────────────────────┘              in every block
```

- **Option 1** is what the original Transformer and GPT-2 do. [Journey of a token](../01_journey_of_token.md#step-3-positional-embedding) shows GPT-2's version: a learned table with one row per position.
- **Option 2** is **RoPE**, used by almost every current LLM, including Llama, Mistral, and DeepSeek.

These pages build up to RoPE in the order the ideas depend on each other.

## Reading order

| # | Page | What it adds |
|---|---|---|
| 1 | [Integer and binary encodings](./01_integer_binary.md) | Why attention is blind to order, the two simplest encodings, and why both fail |
| 2 | [Sinusoidal encoding](./02_sinusoidal.md) | The sin-cos formula of the original Transformer, why it has that shape, and its limits |
| 3 | [Rotary encoding (RoPE)](./03_rope.md) | Rotating queries and keys so that attention scores depend on relative position |

## The schemes at a glance

| Scheme | The value for position `p` | Where it goes | Trained | Main weakness |
|---|---|---|---|---|
| Integer | `p`, repeated in every dimension | added to the token embedding | no | unbounded, drowns the token embedding |
| Binary | the bits of `p` | added to the token embedding | no | values jump, neighbours are unevenly spaced |
| Sinusoidal | `sin` and `cos` of `p` at `d/2` frequencies | added to the token embedding | no | mixed into the content vector, relative offset is lost in the attention projections |
| Learned (GPT-2, BERT) | row `p` of a trained table | added to the token embedding | yes | hard limit on the context length, no built-in structure |
| **RoPE** | rotate pairs of the query and key by `p × θ_i` | inside every attention layer | no | (the current default) |

## The two formulas

Sinusoidal, from *Attention Is All You Need*:

$$
PE(pos, 2i) = \sin\left(\frac{pos}{10000^{2i/d}}\right) \qquad PE(pos, 2i+1) = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

RoPE, from the RoFormer paper. Each pair of numbers in a query or key at position `m` is rotated by the angle `m θ_i`:

$$
\begin{bmatrix} x^{\prime}\_{2i} \\\\ x^{\prime}\_{2i+1} \end{bmatrix} = \begin{bmatrix} \cos m\theta\_i & -\sin m\theta\_i \\\\ \sin m\theta\_i & \cos m\theta\_i \end{bmatrix} \begin{bmatrix} x\_{2i} \\\\ x\_{2i+1} \end{bmatrix} \qquad \theta\_i = 10000^{-2i/d}
$$

Both use the same set of frequencies. The difference is what they do with them: one **adds** a vector to the input, the other **rotates** the queries and keys.

## Two ideas that run through every page

- **Position and index.** Every encoding is a function of two things: the **position** of the token in the sequence, and the **index** of the dimension inside the vector.
- **Fast and slow dimensions.** Low indexes change quickly from one position to the next. High indexes change slowly. A clock works the same way: the second hand tells nearby moments apart, the hour hand tells you roughly where you are in the day. Together they pin down the time.

This pattern shows up first in binary encoding, and the sinusoidal and rotary encodings keep it.

## Vocabulary

| Term | Meaning |
|---|---|
| Position | Where the token sits in the sequence: 0, 1, 2, ... |
| Index (dimension) | One of the `d` numbers inside a vector |
| Pair index `i` | Sinusoidal and rotary encodings work on pairs of dimensions `(2i, 2i+1)`. `i` runs from 0 to `d/2 − 1` |
| Frequency `ω_i` or `θ_i` | How many radians the angle of pair `i` advances per position: `10000^(−2i/d)` |
| Wavelength | Positions needed for one full cycle of a pair: `2π / ω_i` |
| Absolute encoding | Encodes "this token is at position 7" |
| Relative encoding | Encodes "this token is 3 positions after that one" |
| Additive encoding | A position vector is added to the token embedding (integer, binary, sinusoidal, learned) |
| Rotary encoding | The query and key are rotated by a position-dependent angle (RoPE) |
| Context length | The largest number of tokens the model reads in one pass |

"Encoding" and "embedding" are used interchangeably for positions, here and in the lectures.

## Timeline

| Year | Work | Contribution |
|---|---|---|
| 2017 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al.) | Sinusoidal encoding, added to the input embedding. Notes that learned embeddings work about as well |
| 2018 | [GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf), [BERT](https://arxiv.org/abs/1810.04805) | Learned absolute position embeddings |
| 2018 | [Relative position representations](https://arxiv.org/abs/1803.02155) (Shaw et al.) | Position enters the attention score as a learned term per relative offset |
| 2021 | [RoFormer](https://arxiv.org/abs/2104.09864) (Su et al.) | Rotary position embedding (RoPE) |
| 2023 | [LLaMA](https://arxiv.org/abs/2302.13971) | RoPE in a large open decoder-only model. It becomes the default |
| 2024 | [DeepSeek-V2](https://arxiv.org/abs/2405.04434) | Decoupled RoPE, so that RoPE works together with [multi-head latent attention](../../01_llm_inference/attention_variants/04_mla_rope.md) |

## Source

These notes follow three lectures of Vizuara's [Build DeepSeek from Scratch](https://www.youtube.com/playlist?list=PLPTV0NXA_ZSiOpKKlHCyOq9lnp-dLvlms) playlist:

1. [Integer and Binary Positional Encodings](https://www.youtube.com/watch?v=rP0CoTxe5gU)
2. [All about Sinusoidal Positional Encodings](https://www.youtube.com/watch?v=bQCQ7VO-TWU)
3. [Rotary Positional Encodings, Explained Visually](https://www.youtube.com/watch?v=a17DlNxkv2k)

The lectures take their ladder (integer, binary, sinusoidal, rotary) from Christopher Fleetwood's [You could have designed state of the art positional encoding](https://huggingface.co/blog/designing-positional-encoding), which is worth reading alongside.

Where a lecture is loose or a paper says something more precise, the notes follow the paper and mark it with **Note**. All numbers on these pages were produced by running the code shown, and the plots use the same functions.
