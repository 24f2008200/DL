The arithmetic is actually the easiest part of attention. The difficult part is understanding **why we calculate these numbers and how they help the decoder translate a sentence.**

Let's build the translation process from scratch using your example:

> English: "I am happy"\
> French: "Je suis heureux" (three words, for illustration)

The key idea is:

**The encoder reads and understands the English sentence. The decoder generates the French sentence one word at a time. Attention helps the decoder look back at the relevant English words while generating each French word.**

## **1. First, what does the encoder do?**

The encoder is an RNN. It reads the English sentence one word at a time.

## **Encoder: reading the English sentence**

**I**

**am**

**happy**

**RNN**

Step 1

**h₁**

&#x20;(0.1, 0.3)

**RNN**

Step 2

**h₂**

&#x20;(0.4, 0.5)

**RNN**

Step 3

**h₃**

&#x20;(0.6, 0.9)

Conceptual diagram: each RNN step produces an encoder hidden state.

Now, what is \\(h_i\\)?

### **Role of&#x20;**\\(h_i\\)**: Encoder hidden state**

Each \\(h_i\\) is a numerical representation of the information the encoder has processed up to that word.

For example:

- \\(h_1\\): information after reading "I".
- \\(h_2\\): information after reading "I am".
- \\(h_3\\): information after reading "I am happy".

An important detail: because an RNN carries information forward, \\(h_3\\) may contain information about all three words, not just "happy".

In your question, the values are supplied:

\\[ h_1=(0.1,0.3) \\]

\\[ h_2=(0.4,0.5) \\]

\\[ h_3=(0.6,0.9) \\]

These are not manually assigned meanings such as subject, verb, or adjective. They are learned numerical representations.

**Think of the three hidden states as three information-rich bookmarks in the encoder's reading process.**

## **2. Now, what does the decoder do?**

The decoder is another RNN. Its job is to generate the French sentence.

It generates one word at a time.

For example:

## **Decoder: generating French**

1. **Step 1: Generate "Je"**

   First decoder step
2. **Step 2: Generate "suis"**
3. **Step 3: Generate "heureux"**

But here is the problem with a basic encoder-decoder architecture:

When the decoder generates French words, how does it know which English words are relevant?

For example:

- To generate "Je", it should pay attention to "I".
- To generate "suis", it should pay attention to "am".
- To generate "heureux", it should pay attention to "happy".

This is where **attention** comes in.

## **3. What is attention actually doing?**

At every decoder step, attention asks:

> Given the French word I am about to generate, which parts of the English sentence should I focus on?

It calculates a relevance score between:

- The current decoder hidden state.
- Each encoder hidden state.

Let's introduce the remaining terms.

### **Role of&#x20;**\\(e\_{ij}\\)**: Alignment score**

The alignment score measures how relevant encoder state \\(h_j\\) is to decoder step \\(i\\).

In simple terms:

\\[ e\_{ij}=\text{relevance of input word }j \text{ to output step }i \\]

The two subscripts matter:

- \\(i\\): decoder step.
- \\(j\\): encoder position.

For the first decoder step, your question gives:

| Encoder word | Alignment score   |
| ------------ | ----------------- |
| I            | \\(e\_{11}=0.5\\) |
| am           | \\(e\_{12}=1.5\\) |
| happy        | \\(e\_{13}=2.5\\) |

Higher score means greater relevance.

In this example, the model assigns the highest relevance to "happy".

**Where do these scores come from?**

In a real attention network, they are calculated using a learned alignment function. One common form is:

\\[ e\_{ij}=v^T\tanh(W_s s\_{i-1}+W_h h_j) \\]

Here:

- \\(s\_{i-1}\\) is the previous decoder hidden state.
- \\(h_j\\) is an encoder hidden state.
- \\(W_s,W_h,v\\) are learned parameters.

Your question skips this calculation and directly supplies the scores.

### **Role of&#x20;**\\(\alpha\_{ij}\\)**: Attention weight**

Alignment scores can be any real numbers. We convert them into weights using Softmax.

\\[ \alpha\_{ij}= \frac{\exp(e\_{ij})}{\sum_k\exp(e\_{ik})} \\]

Why Softmax?

Because we want weights that:

1. Are positive.
2. Add up to 1.
3. Give relatively more weight to higher alignment scores.

For your example:

| English word | Alignment score | Attention weight |
| ------------ | --------------- | ---------------- |
| I            | 0.5             | 0.0899           |
| am           | 1.5             | 0.2447           |
| happy        | 2.5             | 0.6652           |
| **Total**    |                 | **1.0000**       |

So, for the first decoder step:

- "I" gets about 9% attention.
- "am" gets about 24% attention.
- "happy" gets about 67% attention.

Notice the distinction:

- \\(e\_{ij}\\) is the raw relevance score.
- \\(\alpha\_{ij}\\) is the normalized attention weight.

## **4. Role of&#x20;**\\(c_i\\)**: Context vector**

Now comes the most important part.

The attention weights tell us *where to look*.

But the decoder needs actual information from the encoder.

Therefore, we calculate the context vector:

\\[ \boxed{c_i=\sum_j\alpha\_{ij}h_j} \\]

In words:

**Take all encoder hidden states, multiply each by its attention weight, and add them together.**

For the first decoder step:

\\[ c_1=0.0899h_1+0.2447h_2+0.6652h_3 \\]

We calculated:

\\[ \boxed{c_1=(0.5060,0.7481)} \\]

This context vector is a weighted summary of the encoder's information, with greater contribution from the third hidden state.

The decoder uses this context to help generate its next French word.

One subtlety: \\(c_1\\) is not the translation of "I". It is a numerical summary used by the decoder when producing its first output.

## **5. Put everything together**

Here is the complete architecture.

## **Encoder-decoder with attention**

**English input**

**I**

**am**

**happy**

**Encoder RNN**

## **h₁**

Hidden state

## **h₂**

Hidden state

## **h₃**

Hidden state

**Attention mechanism**

Compares the current decoder state with each encoder state

**Alignment scores** \\(e\_{ij}\\)

**Softmax weights** \\(\alpha\_{ij}\\)

**Context vector** \\(c_i\\)

**Decoder RNN**

Uses context, its previous state and previous output word

**Je**

**suis**

**heureux**

Simplified conceptual flow. The attention and decoder computations repeat at every output step.

The real process repeats for every French word:

| Decoder step | Output being generated | Attention calculation                        |
| ------------ | ---------------------- | -------------------------------------------- |
| 1            | Je                     | \\(e\_{1j}\\), \\(\alpha\_{1j}\\), \\(c_1\\) |
| 2            | suis                   | \\(e\_{2j}\\), \\(\alpha\_{2j}\\), \\(c_2\\) |
| 3            | heureux                | \\(e\_{3j}\\), \\(\alpha\_{3j}\\), \\(c_3\\) |

At each step, the decoder has a new hidden state, so the attention scores and context vector can change.

## **6. How does the network learn all this?**

This is an important missing piece.

During training, we give the network pairs of sentences:

- Input: "I am happy"
- Expected output: "Je suis heureux"

The network tries to generate the French sentence.

Initially, its predictions may be poor. We calculate the loss by comparing predicted words with the expected words.

Backpropagation then adjusts:

- Encoder RNN weights.
- Decoder RNN weights.
- Attention scoring parameters.
- Output-layer weights.

After training on many sentence pairs, the network learns representations and attention patterns that help it translate.

Crucially, we do not normally tell it manually that "I" corresponds to "Je". The attention mechanism learns useful alignments through the translation training objective.

## **7. Check your understanding**

Let's test whether the roles of the terms are clear.

**Four quick questions**

0/4 answered

**1. Which quantity represents the encoder's numerical representation after processing an input word?**

eᵢⱼ

hⱼ

αᵢⱼ

cᵢ

**2. What does eᵢⱼ represent?**

The generated French word

The normalized attention weight

The relevance score between decoder step i and encoder position j

The context vector

**3. Why do we apply Softmax to the alignment scores?**

To generate a word

To turn scores into positive weights that sum to 1

To calculate encoder hidden states

To calculate the loss

**4. What is the context vector cᵢ?**

The previous French word

The final encoder hidden state only

The weighted sum of all encoder hidden states

The sum of alignment scores

Check answersReset

**The one big idea to remember:** The encoder creates a collection of representations \\(h_j\\). Attention selects how much to use from each representation through \\(\alpha\_{ij}\\). The context vector \\(c_i\\) combines that information, and the decoder uses it to generate the next word.
