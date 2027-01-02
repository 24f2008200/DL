# Transformer Architecture: End-to-End Intuition, Math & Parameter Counting

A step-by-step study guide covering the complete data flow inside a Transformer Encoder–Decoder (from raw one-hot words to final Softmax probabilities), written with GitHub-compatible LaTeX notation and exam-ready parameter counting rules.

---

## Table of Contents
1. [The Big Picture: End-to-End Data Flow](#1-the-big-picture-end-to-end-data-flow)
2. [Step 1: Token Embeddings ($W_E$) — Capturing Meaning](#2-step-1-token-embeddings-w_e--capturing-meaning)
3. [Step 2: Positional Encodings ($PE$) — Capturing Word Order](#3-step-2-positional-encodings-pe--capturing-word-order)
4. [Step 3: Query ($Q$), Key ($K$), and Value ($V$) Projections](#4-step-3-query-q-key-k-and-value-v-projections)
5. [Step 4: Scaled Dot-Product Attention & Causal Masking ($M$)](#5-step-4-scaled-dot-product-attention--causal-masking-m)
6. [Step 5: Multi-Head Attention & Output Projection ($W_O$)](#6-step-5-multi-head-attention--output-projection-w_o)
7. [Step 6: Encoder–Decoder Cross-Attention](#7-step-6-encoderdecoder-cross-attention)
8. [Step 7: Add & Norm, Feed-Forward Network (FFN), and Final Softmax](#8-step-7-add--norm-feed-forward-network-ffn-and-final-softmax)
9. [Complete Parameter-Counting Formula Sheet](#9-complete-parameter-counting-formula-sheet)
10. [Exam Traps & Worked Past-Year Question (PYQ)](#10-exam-traps--worked-past-year-question-pyq)

---

## 1. The Big Picture: End-to-End Data Flow

Unlike RNNs, which process tokens sequentially one step at a time, a Transformer processes **all tokens in a sequence in parallel**. To trace a target sentence like `["<START>", "dog", "bites", "man"]` (or translating English `"The dog bites the man"` into Tamil `"<START> நாய் மனிதனை கடிக்கிறது"`), each token travels through the following pipeline:

```text
One-Hot Word x_i  ──►  (× W_E)  ──►  Token Embedding (E_i)
                                              +
                                     Positional Encoding (P_pos)
                                              │
                                              ▼
                                      Input Vector (x_i)
                                ┌─────────────┼─────────────┐
                             (× W_Q)       (× W_K)       (× W_V)
                                ▼             ▼             ▼
                               q_i           k_i           v_i
                                └──────┬──────┘             │
                                       ▼                    │
                            Scores = (Q^T K) / √d_k         │
                                       + M (Causal Mask)    │
                                       ▼                    │
                            Weights A = Softmax(...)        │
                                       └─────────┬──────────┘
                                                 ▼
                                      Head Output Z = V A^T
                                                 │
                                                 ▼
                         Concatenate Heads & Project (× W_O)
                                                 │
                                                 ▼
                                           Add & LayerNorm
                                                 │
                                                 ▼
                          [Decoder Only: Cross-Attention with Encoder E]
                                                 │
                                                 ▼
                          Position-Wise FFN  ──►  Add & LayerNorm
                                                 │
                                                 ▼
                         Linear (× W_D)  ──►  Softmax  ──►  Next Token
```

---

## 2. Step 1: Token Embeddings ($W_E$) — Capturing Meaning

### What It Is
* **One-Hot Vector ($x_{	ext{word}} \in \mathbb{R}^{|V|}$):** A sparse vector of vocabulary size $|V|$ with a single `1` at the word's dictionary index and `0` everywhere else. Different words are orthogonal ($x_i^T x_j = 0$), so one-hot vectors carry zero semantic similarity.
* **Token Embedding ($E_{	ext{word}} \in \mathbb{R}^{d_{	ext{model}}}$):** A dense, continuous vector of dimension $d_{	ext{model}}$ (e.g., $d_{	ext{model}} = 4$ in toy examples, $512$ in standard Transformers) representing the learned semantic and grammatical profile of the word.

### Mathematical Formulation
Given a **learned** embedding matrix $W_E \in \mathbb{R}^{d_{	ext{model}} 	imes |V|}$ (where columns correspond to vocabulary words):

$$E_{	ext{word}} = W_E \, x_{	ext{word}}$$

Multiplying by the one-hot vector $x_{	ext{word}}$ simply plucks out that word's column from $W_E$.

### Worked Mini-Example ($d_{	ext{model}} = 4$)
* $E_{	ext{start}} = [0.1, \; 0.0, \; 0.2, \; 0.1]^T$
* $E_{	ext{dog}} = [0.8, \; 0.2, \; -0.4, \; 0.5]^T$
* $E_{	ext{bites}} = [-0.3, \; 0.9, \; 0.1, \; 0.4]^T$
* $E_{	ext{man}} = [0.7, \; 0.1, \; -0.2, \; 0.6]^T$

> **Key Property:** $E_{	ext{dog}}$ depends **only** on the word `"dog"`, never on where `"dog"` sits in a sentence.

---

## 3. Step 2: Positional Encodings ($PE$) — Capturing Word Order

### Why It Is Needed
Self-attention is **permutation-invariant**—without position information, `"dog bites man"` and `"man bites dog"` look like the exact same bag of vectors.

### Mathematical Formulation
For a token at position index $	ext{pos} \in \{0, 1, 2, \dots, T-1\}$ and embedding dimension index $k \in \{0, 1, \dots, d_{	ext{model}}-1\}$:

$$PE_{(	ext{pos}, 2i)} = \sin\left(rac{	ext{pos}}{10000^{2i / d_{	ext{model}}}}ight)$$

$$PE_{(	ext{pos}, 2i+1)} = \cos\left(rac{	ext{pos}}{10000^{2i / d_{	ext{model}}}}ight)$$

*(Angles are in **radians**. Even dimensions use $\sin$; odd dimensions use $\cos$.)*

### Worked Calculation ($d_{	ext{model}} = 4$)
With $d_{	ext{model}} = 4$, the two frequency denominators are:
* For $i = 0$ (Dims 0 & 1): $10000^{0/4} = 1$
* For $i = 1$ (Dims 2 & 3): $10000^{2/4} = \sqrt{10000} = 100$

| Position ($	ext{pos}$) | Token | Dim 0: $\sin(	ext{pos}/1)$ | Dim 1: $\cos(	ext{pos}/1)$ | Dim 2: $\sin(	ext{pos}/100)$ | Dim 3: $\cos(	ext{pos}/100)$ |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0** | `"<START>"` | $0.0000$ | $1.0000$ | $0.0000$ | $1.0000$ |
| **1** | `"dog"` | $0.8415$ | $0.5403$ | $0.0100$ | $1.0000$ |
| **2** | `"bites"` | $0.9093$ | $-0.4161$ | $0.0200$ | $0.9998$ |
| **3** | `"man"` | $0.1411$ | $-0.9900$ | $0.0300$ | $0.9996$ |

### Combining Embedding + Position (Element-Wise Addition)
We add the permanent word vector and the fixed position vector element-by-element to form the input vector $x_{	ext{pos}}$:

$$x_1 = E_{	ext{dog}} + P_1 = egin{bmatrix} 0.8 \ 0.2 \ -0.4 \ 0.5 \end{bmatrix} + egin{bmatrix} 0.84 \ 0.54 \ 0.01 \ 0.99 \end{bmatrix} = egin{bmatrix} 1.64 \ 0.74 \ -0.39 \ 1.49 \end{bmatrix}$$

### Lifecycle & Backpropagation Summary
1. **No Carry-Over Across Sentences:** $P_0, P_1, \dots$ are like numbered chairs on a stage. In `"man bites dog"`, `"man"` receives $E_{	ext{man}} + P_1$ (previous $P_3$ from another sentence is never retained inside $E_{	ext{man}}$).
2. **Retained vs. Transient:** The master $PE$ table is permanently kept in memory (0 trainable parameters), while the sum $x_{	ext{pos}} = E_{	ext{word}} + P_{	ext{pos}}$ is transient for a single forward pass.
3. **Gradient Flow to $W_E$:** Because $rac{\partial (E_{	ext{word}} + P_{	ext{pos}})}{\partial E_{	ext{word}}} = 1$, backpropagation passes $rac{\partial L}{\partial x_{	ext{pos}}}$ straight through to update **only** that word's column in $W_E$:

$$E_{	ext{word}}^{	ext{new}} = E_{	ext{word}}^{	ext{old}} - \eta rac{\partial L}{\partial x_{	ext{pos}}}$$

---

## 4. Step 3: Query ($Q$), Key ($K$), and Value ($V$) Projections

Every token vector $x_j \in \mathbb{R}^{d_{	ext{model}}}$ is projected into three specialized roles using three **learned** weight matrices $W_Q, W_K \in \mathbb{R}^{d_k 	imes d_{	ext{model}}}$ and $W_V \in \mathbb{R}^{d_v 	imes d_{	ext{model}}}$ (typically $d_q = d_k = d_v = d_{	ext{model}} / h$):

* **Query ($q_j = W_Q x_j$):** *"What information am I searching for in other tokens?"*
* **Key ($k_j = W_K x_j$):** *"What label/attribute do I advertise to other tokens?"*
* **Value ($v_j = W_V x_j$):** *"What actual content do I pass along if attended to?"*

Stacking all $T$ token vectors side-by-side as columns into $X \in \mathbb{R}^{d_{	ext{model}} 	imes T}$ computes all projections in parallel:

$$Q = W_Q X \in \mathbb{R}^{d_k 	imes T}, \qquad K = W_K X \in \mathbb{R}^{d_k 	imes T}, \qquad V = W_V X \in \mathbb{R}^{d_v 	imes T}$$

---

## 5. Step 4: Scaled Dot-Product Attention & Causal Masking ($M$)

### 1. Raw Similarity Scores & Scaling
We measure compatibility between every Query $q_i$ and Key $k_j$ via dot products, scaled by $rac{1}{\sqrt{d_k}}$ to prevent large dot products from pushing Softmax into regions with vanishing gradients:

$$	ext{Scaled Scores} = rac{Q^T K}{\sqrt{d_k}} \in \mathbb{R}^{T 	imes T}$$

### 2. Causal Mask ($M$) in the Decoder
During training (**Teacher Forcing**), the entire target sequence is fed in parallel. To prevent token $i$ from peeking at future tokens $j > i$, we add an upper-triangular mask matrix $M \in \mathbb{R}^{T 	imes T}$ before Softmax:

$$M_{ij} = egin{cases} 0 & 	ext{if } j \le i \quad (	ext{past or current token}) \ -\infty & 	ext{if } j > i \quad (	ext{future token}) \end{cases}$$

$$M = egin{bmatrix} 0 & -\infty & -\infty & -\infty \ 0 & 0 & -\infty & -\infty \ 0 & 0 & 0 & -\infty \ 0 & 0 & 0 & 0 \end{bmatrix}$$

*(Note: In the **Encoder**, $M = \mathbf{0}$ everywhere so every source token can attend to both past and future source tokens.)*

### 3. Attention Weights ($A$) & Contextualized Output ($Z$)
Applying row-wise Softmax converts $-\infty$ entries into exact $0$ probabilities ($e^{-\infty} = 0$):

$$A = 	ext{softmax}\left(rac{Q^T K}{\sqrt{d_k}} + Might) \in \mathbb{R}^{T 	imes T}$$

Each row of $A$ sums to $1$. Multiplying by the Value vectors produces the updated, context-aware vectors:

$$Z_{	ext{rows}} = A V^T \in \mathbb{R}^{T 	imes d_v} \qquad 	ext{or in column-vector form:} \qquad Z_{	ext{cols}} = V A^T \in \mathbb{R}^{d_v 	imes T}$$

For a single token $i$, its output vector is simply the weighted sum of all Value vectors:

$$z_i = \sum_{j=0}^{T-1} A_{ij} \, v_j$$

---

## 6. Step 5: Multi-Head Attention & Output Projection ($W_O$)

Instead of performing a single attention pass, Multi-Head Attention runs $h$ independent attention heads in parallel so the model can capture **multiple perspectives simultaneously** (e.g., Head 1 tracks syntactic subject–verb links while Head 2 tracks pronoun–noun coreference).

1. **Parallel Heads ($i = 1, \dots, h$):**
   Each head has its own matrices $W_Q^{(i)}, W_K^{(i)}, W_V^{(i)}$ with dimension $d_k = d_v = d_{	ext{model}} / h$:
   $$	ext{head}_i = 	ext{Attention}\!\left(W_Q^{(i)} X, \; W_K^{(i)} X, \; W_V^{(i)} Xight) \in \mathbb{R}^{T 	imes d_v}$$

2. **Concatenate & Blend ($W_O$):**
   All $h$ head outputs are concatenated and projected back to $d_{	ext{model}}$ using a learned output matrix $W_O \in \mathbb{R}^{d_{	ext{model}} 	imes (h \cdot d_v)}$:
   $$Z_{	ext{concat}} = 	ext{Concat}(	ext{head}_1, \dots, 	ext{head}_h) \in \mathbb{R}^{T 	imes (h \cdot d_v)}$$
   $$	ext{MultiHead}(X) = W_O \, Z_{	ext{concat}}^T \in \mathbb{R}^{d_{	ext{model}} 	imes T}$$

---

## 7. Step 6: Encoder–Decoder Cross-Attention

A **Decoder layer** has **three** sub-layers (compared to two in the Encoder):
1. **Masked Multi-Head Self-Attention:** Processes target sequence (e.g., Tamil) $ightarrow$ outputs contextualized target vectors $S = [s_1, \dots, s_{T_{	ext{tgt}}}]$.
2. **Multi-Head Cross-Attention:** Connects the Decoder to the Encoder's final top-layer output $E = [e_1, \dots, e_{T_{	ext{src}}}]$.
3. **Position-Wise Feed-Forward Network (FFN).**

### How Cross-Attention Mixes $Q$, $K$, and $V$
Using a separate set of learned matrices ($W_{Q2}, W_{K2}, W_{V2}$):
* **Queries come from the Decoder ($S$):** $Q_2 = W_{Q2} S$ *(What the target language needs next)*
* **Keys come from the Encoder ($E$):** $K_2 = W_{K2} E$ *(What each source word offers)*
* **Values come from the Encoder ($E$):** $V_2 = W_{V2} E$ *(Source content to translate)*

$$	ext{CrossAttention}(S, E) = 	ext{softmax}\!\left(rac{Q_2^T K_2}{\sqrt{d_k}}ight) V_2^T$$

* **No Causal Mask ($M$):** The decoder can attend to the **entire** source sentence at every step (allowing word-order reordering such as English SVO $ightarrow$ Tamil SOV).

---

## 8. Step 7: Add & Norm, Feed-Forward Network (FFN), and Final Softmax

### 1. Add & Norm (Wrapping Every Sub-Layer)
Every sub-layer (Self-Attention, Cross-Attention, FFN) is followed by a **residual skip connection** and **Layer Normalization**:

$$	ext{Output} = 	ext{LayerNorm}ig(x + 	ext{Sublayer}(x)ig)$$

For a single token's feature vector $v = [v_1, \dots, v_H]$ where $H = d_{	ext{model}}$:

$$\mu_l = rac{1}{H} \sum_{i=1}^{H} v_i, \qquad \sigma_l^2 = rac{1}{H} \sum_{i=1}^{H} (v_i - \mu_l)^2$$

$$\hat{v}_i = rac{v_i - \mu_l}{\sqrt{\sigma_l^2 + \epsilon}}, \qquad \hat{y}_i = \gamma_i \hat{v}_i + eta_i$$

* **Why LayerNorm over BatchNorm?** Normalizing across the feature dimension $H$ of each individual token makes it independent of batch size (works when batch size $= 1$ during inference) and variable sentence lengths.
* **Learnable Parameters per LayerNorm:** $2 	imes d_{	ext{model}}$ (scale $\gamma$ and shift $eta$).

### 2. Position-Wise Feed-Forward Network (FFN)
Applied independently and identically to each token position $z_i \in \mathbb{R}^{d_{	ext{model}}}$, expanding to $d_{ff}$ (typically $4 	imes d_{	ext{model}}$) with ReLU and projecting back:

$$	ext{FFN}(z_i) = \max(0, \; z_i W_1 + b_1) W_2 + b_2$$

where $W_1 \in \mathbb{R}^{d_{	ext{model}} 	imes d_{ff}}$, $b_1 \in \mathbb{R}^{d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff} 	imes d_{	ext{model}}}$, and $b_2 \in \mathbb{R}^{d_{	ext{model}}}$.

### 3. Final Output Projection & Softmax
At the top of the $N$-th decoder layer, each vector is projected to target vocabulary size $|V|$ using $W_D \in \mathbb{R}^{d_{	ext{model}} 	imes |V|}$ and passed through Softmax to predict the next token:

$$P(y_t \mid y_{<t}, X_{	ext{src}}) = 	ext{softmax}(z_t^{(N)} W_D)$$

---

## 9. Complete Parameter-Counting Formula Sheet

Let:
* $d_{	ext{model}}$ = Model / embedding dimension
* $h$ = Number of attention heads
* $d_k = d_v$ = Dimension per head (usually $d_{	ext{model}} / h$)
* $d_{ff}$ = FFN inner hidden dimension
* $N_{	ext{enc}}, N_{	ext{dec}}$ = Number of Encoder and Decoder layers
* $|V|$ = Vocabulary size

| Component | Weight Matrices & Biases | Formula (Without Bias) | Formula (With Bias) |
| :--- | :--- | :--- | :--- |
| **Positional Encoding ($PE$)** | Fixed $\sin/\cos$ table | $0$ | $0$ |
| **Token Embedding ($W_E$)** | $d_{	ext{model}} 	imes \|V\|$ | $d_{	ext{model}} \cdot \|V\|$ | $d_{	ext{model}} \cdot \|V\|$ |
| **1 Multi-Head Attention (MHA)** | $h 	imes (W_Q^{(i)}, W_K^{(i)}, W_V^{(i)}) + W_O$ | $3 h (d_{	ext{model}} d_k) + (h d_v) d_{	ext{model}}$ *( $= 4 d_{	ext{model}}^2$ if $h d_k = d_{	ext{model}}$)* | Add $3(h d_k) + d_{	ext{model}}$ *( $= 4 d_{	ext{model}}$)* |
| **1 Feed-Forward Network (FFN)** | $W_1, W_2$ (+ $b_1, b_2$) | $2 (d_{	ext{model}} \cdot d_{ff})$ | $2 (d_{	ext{model}} \cdot d_{ff}) + d_{ff} + d_{	ext{model}}$ |
| **1 LayerNorm** | $\gamma, eta \in \mathbb{R}^{d_{	ext{model}}}$ | $2 d_{	ext{model}}$ | $2 d_{	ext{model}}$ |
| **1 Encoder Layer** | $1 	imes 	ext{MHA} + 1 	imes 	ext{FFN}$ | $	ext{MHA} + 	ext{FFN}$ | $	ext{MHA} + 	ext{FFN} + 2 	imes 	ext{LayerNorm}$ |
| **1 Decoder Layer** | $2 	imes 	ext{MHA} + 1 	imes 	ext{FFN}$ | $2 \cdot 	ext{MHA} + 	ext{FFN}$ | $2 \cdot 	ext{MHA} + 	ext{FFN} + 3 	imes 	ext{LayerNorm}$ |
| **Output Linear Layer ($W_D$)** | $d_{	ext{model}} 	imes \|V\|$ (+ $b_D$) | $d_{	ext{model}} \cdot \|V\|$ | $d_{	ext{model}} \cdot \|V\| + \|V\|$ |

---

## 10. Exam Traps & Worked Past-Year Question (PYQ)

### Critical Exam Rules to Check First
1. **Check the $W_O$ Note:**
   * **Standard convention:** Include $W_O$ of size $(h \cdot d_v) 	imes d_{	ext{model}}$ ($\implies 4 d_{	ext{model}}^2$ per MHA block).
   * **IITM PYQ convention:** Some questions explicitly state *"concatenating the outputs from the individual heads does not cost any additional parameters."* When you see this note, **omit $W_O$** ($\implies 3 d_{	ext{model}}^2$ per MHA block).
2. **Ignore Sequence Length ($T$) and Batch Size ($B$):**
   * Weight matrices are shared across all time steps. $T$ and $B$ change activation/memory size, **never** the parameter count.
3. **Check What Is Included:**
   * Unless explicitly mentioned, standard exam questions ask only for the linear transformation matrices in MHA and FFN (excluding embeddings $W_E$, output head $W_D$, biases, and LayerNorm $\gamma, eta$).

### Worked PYQ Example
> **Problem:** Calculate the total number of parameters in a Transformer decoder with $N_{	ext{dec}} = 2$ layers, $d_{	ext{model}} = 16$, $h = 2$ heads, $d_k = 8$, and $d_{ff} = 32$. Assume no biases, and assume concatenating head outputs adds no additional parameters ($W_O$ omitted).

**Step-by-Step Solution:**
1. **Single MHA Block (no $W_O$, no bias):**
   $$	ext{Params}_{	ext{MHA}} = 3 	imes h 	imes (d_{	ext{model}} 	imes d_k) = 3 	imes 2 	imes (16 	imes 8) = 6 	imes 128 = 768$$
2. **Two MHA Blocks per Decoder Layer (Masked Self-Attention + Cross-Attention):**
   $$	ext{Params}_{	ext{2 MHA}} = 2 	imes 768 = 1,536$$
3. **Single FFN Block per Decoder Layer (no bias):**
   $$	ext{Params}_{	ext{FFN}} = 2 	imes (d_{	ext{model}} 	imes d_{ff}) = 2 	imes (16 	imes 32) = 2 	imes 512 = 1,024$$
4. **Total for 1 Decoder Layer:**
   $$	ext{Params}_{	ext{1 layer}} = 1,536 + 1,024 = 2,560$$
5. **Total for $N_{	ext{dec}} = 2$ Decoder Layers:**
   $$	ext{Total Params} = 2 	imes 2,560 = \mathbf{5,120}$$
