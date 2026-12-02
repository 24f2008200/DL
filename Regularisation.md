# Regularisation: Revision Notes

Math is written for GitHub rendering: inline as $`...`$ and display as ```` ```math ````.

## 1. Why regularise

A model with high complexity fits the training data (including its noise) very well but generalises poorly: **low bias, high variance**. Regularisation is any change to the learning algorithm intended to reduce **test error, not training error**. In bias-variance terms, it trades a small increase in bias for a large drop in variance.

```math
\text{Expected test error} = \text{Bias}^2 + \text{Variance} + \sigma^2
```

The techniques fall into four groups:

| Group | Techniques |
| --- | --- |
| Add information or data | Dataset augmentation, noise on inputs, noise on outputs |
| Constrain the model | L1 / L2 penalty, parameter sharing and tying |
| Control training | Early stopping |
| Combine models | Ensembles, dropout (a cheap ensemble) |

> The slide title reads "12 regularization". I have assumed this is **L2** (and L1) regularisation and included it first as section 2.0. Check against your slides.

## 2. Techniques: need, idea, limitation

### 2.0 L1 and L2 regularisation (weight penalties)

- **Need:** large weights make the function very sensitive to small input changes, which is what overfitting looks like.
- **Idea:** add a penalty on the weights to the loss.

```math
J(w) = L(w) + \frac{\lambda}{2}\lVert w \rVert_2^2 \quad \text{(L2, weight decay)}, \qquad
J(w) = L(w) + \lambda \lVert w \rVert_1 \quad \text{(L1)}
```

- L2 gradient step: $`w \leftarrow (1 - \eta\lambda)\, w - \eta \nabla L`$. The weights are shrunk ("decayed") a little every step.
- **L2** shrinks all weights smoothly. **L1** drives many weights exactly to zero, giving sparse models and implicit feature selection.
- Bayesian view: L2 is a Gaussian prior on weights, L1 is a Laplace prior.
- **Limitation:** $`\lambda`$ must be tuned. L1 is not differentiable at 0. L2 alone does not give sparsity.

### 2.1 Dataset augmentation

- **Need:** the best fix for overfitting is more data, but collecting and labelling it is expensive.
- **Idea:** create new training examples by applying **label-preserving transformations** to existing ones: flips, crops, rotations, scaling, colour jitter for images; noise or time-shift for audio; synonym replacement for text.
- **Effect:** increases effective dataset size, teaches invariance to the transformations, reduces variance.
- **Limitation:**
  - Needs domain knowledge: the transformation must not change the label (flipping or rotating a "6" can turn it into a "9").
  - Unrealistic augmentations can hurt.
  - Increases training time.
  - Cannot create genuinely new information, only variations.

### 2.2 Parameter sharing and tying

- **Need:** too many free parameters means high capacity and high variance.
- **Idea:** force groups of parameters to be **equal**, so fewer independent parameters are learned.
  - **Parameter sharing:** the same weights are reused in several places. In a CNN, one filter is slid across the whole image; in an RNN, the same weights are used at every time step.
  - **Parameter tying:** two models or layers are constrained to have equal (or closely related) parameters, e.g. tied encoder and decoder weights in an autoencoder, $`W_{dec} = W_{enc}^{\top}`$.
- **Effect:** fewer parameters to train (a 3x3 filter has 9 weights regardless of image size), plus built-in translation equivariance.
- **Limitation:** it is a hard assumption. If the shared structure is wrong for the task (e.g. features that depend on absolute position), it adds bias and hurts accuracy.

### 2.3 Adding noise to the inputs

- **Need:** the network may memorise exact training inputs.
- **Idea:** during training, perturb each input with random noise.

```math
\tilde{x} = x + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, \sigma^2 I)
```

- **Effect:** the model must give the same output for nearby inputs, so the learned function is smoother. For a linear model with squared loss, input noise is equivalent to an **L2 penalty** on the weights (strength set by $`\sigma^2`$). This is also the idea behind denoising autoencoders.
- It can be seen as a form of dataset augmentation.
- **Limitation:** $`\sigma`$ must be tuned. Too little does nothing; too much destroys the signal and causes underfitting. Does not suit inputs where small changes carry meaning (e.g. discrete or categorical features).

### 2.4 Adding noise to the outputs (labels)

- **Need:** labels may be wrong, and a model trained with hard 0/1 targets becomes overconfident, since it tries to push probabilities to exactly 0 or 1 (which needs unbounded weights).
- **Idea:** soften the targets. **Label smoothing** with $`K`$ classes and smoothing $`\alpha`$:

```math
y_{\text{smooth}} = (1 - \alpha)\, y_{\text{hard}} + \frac{\alpha}{K}
```

  Equivalent to assuming the label is correct only with probability $`1-\alpha`$.
- **Effect:** stops the weights growing without bound, reduces overconfidence, and is robust to mislabelled examples.
- **Limitation:** predicted probabilities are no longer true probabilities (less calibrated in some uses), and $`\alpha`$ must be tuned. Does not help regression targets directly.

### 2.5 Early stopping

- **Need:** training error keeps falling, but validation error eventually starts to rise as the model begins to overfit.
- **Idea:** monitor validation loss every epoch, keep the parameters from the best epoch, and stop when validation loss has not improved for a set number of epochs (the **patience**).
- **Effect:** limits how far the weights move from their small initial values. For a quadratic loss, early stopping after $`\tau`$ steps with learning rate $`\eta`$ behaves like L2 regularisation with $`\lambda \approx 1/(\tau\eta)`$. Fewer steps means stronger regularisation.
- **Advantages:** almost free, needs no change to the loss, and works with any model.
- **Limitation:**
  - Needs a held-out validation set, so less data for training.
  - The validation curve is noisy, so patience must be tuned.
  - It stops optimising the training loss, so it mixes "fit" and "regularise" into one knob.

### 2.6 Ensemble methods

- **Need:** a single model has variance; its errors depend on the particular training sample and random initialisation.
- **Idea:** train several models and **average** their predictions (or vote). **Bagging** trains each model on a bootstrap resample of the data. If each model has error variance $`v`$ and the errors have covariance $`c`$ between models, the ensemble of $`k`$ models has variance:

```math
\frac{1}{k}\, v + \frac{k-1}{k}\, c
```

- If errors are independent ($`c = 0`$) variance falls as $`v/k`$. If errors are perfectly correlated ($`c = v`$) there is no gain, so models must be made **different** (different data samples, initialisations, architectures).
- Boosting is also an ensemble, but it mainly reduces bias by training models sequentially on previous errors.
- **Limitation:** $`k`$ times the training cost, memory and inference time. Gains shrink if models are correlated.
- **Fixed by:** dropout, which gives an ensemble-like effect at the cost of one model.

### 2.7 Dropout

- **Need:** training many large networks as an ensemble is too expensive; also, neurons can **co-adapt**, relying on specific partners instead of learning robust features.
- **Idea:** during training, each hidden (or input) unit is kept with probability $`p`$ and set to zero otherwise, with a fresh random mask every mini-batch.

```math
\tilde{h} = m \odot h, \qquad m_i \sim \text{Bernoulli}(p)
```

- **At test time** all units are used. The activations are scaled by $`p`$ so the expected input to the next layer matches training. (**Inverted dropout** instead divides by $`p`$ during training, so nothing changes at test time. This is the common implementation.)
- **Effect:** each mini-batch trains a different "thinned" sub-network. With $`n`$ units there are $`2^n`$ possible sub-networks sharing weights, so dropout approximates averaging a huge ensemble. Neurons cannot rely on any single partner, so features become more robust.
- Typical values: keep probability $`p = 0.5`$ for hidden layers, around $`0.8`$ for the input layer.
- **Limitation:**
  - Training is noisier and needs more epochs to converge.
  - $`p`$ must be tuned; too much dropout underfits.
  - Less effective in convolutional layers (neighbouring activations are correlated) and often redundant when batch normalisation is used.
  - The test-time scaling is an approximation of the true ensemble average.

## 3. How the techniques relate

- **Noise on inputs** is a generalised form of **dataset augmentation**, and for linear models it equals **L2**.
- **Early stopping** is a cheap, automatic stand-in for tuning the L2 strength.
- **Dropout** is noise on hidden units, and gives the benefit of an **ensemble** without training many models.
- **Parameter sharing** reduces capacity by structure (a hard constraint), while L1/L2 reduce it by a soft penalty.
- All of them lower **variance** and slightly raise **bias**. They should be judged by **validation or test** error, not training error. Training error will often go up.

## 4. Exam revision summary

| Technique | Problem it solves | Mechanism | Limitation |
| --- | --- | --- | --- |
| L2 (weight decay) | Large weights, overfitting | $`+\frac{\lambda}{2}\lVert w\rVert^2`$ shrinks weights | Tune $`\lambda`$; no sparsity |
| L1 | Need sparse model | $`+\lambda\lVert w\rVert_1`$ zeros out weights | Not differentiable at 0 |
| Dataset augmentation | Too little data | Label-preserving transforms | Needs domain knowledge; may change label |
| Parameter sharing / tying | Too many parameters | Reuse or equate weights | Wrong assumption adds bias |
| Input noise | Memorising exact inputs | $`x + \varepsilon`$; equals L2 for linear models | Tune $`\sigma`$ |
| Output noise (label smoothing) | Overconfidence, label errors | $`(1-\alpha)y + \alpha/K`$ | Less calibrated probabilities |
| Early stopping | Overfitting with more epochs | Stop at best validation loss | Needs validation set; noisy |
| Ensembles | High variance of one model | Average many models | $`k\times`$ cost; correlated errors |
| Dropout | Co-adaptation, costly ensembles | Randomly drop units; scale at test | Slower convergence; tune $`p`$ |

**Common exam questions**

| Question | Short answer |
| --- | --- |
| Which error does regularisation aim to reduce? | Test (generalisation) error, by reducing variance |
| What happens to training error when regularising? | Usually rises slightly; test error falls |
| L1 vs L2 | L1 gives sparse weights; L2 shrinks all weights smoothly |
| Why is input noise like L2? | For a linear model, expected loss under noise adds a $`\sigma^2\lVert w\rVert^2`$ term |
| How does dropout act as an ensemble? | Each mini-batch trains a different sub-network; at test all are averaged by weight scaling |
| What is inverted dropout? | Divide by $`p`$ during training so test time needs no scaling |
| When does an ensemble not help? | When member errors are highly correlated ($`c \approx v`$) |
| Why can early stopping replace L2? | Fewer steps keeps weights near initial small values, like a penalty |
| Why parameter sharing in CNNs? | Same filter at every position: fewer parameters and translation equivariance |
