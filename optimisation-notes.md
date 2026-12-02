# Optimisation Techniques: Revision Notes

Math is written for GitHub rendering: inline as $`...`$ and display as ```` ```math ````.

## 1. Why we need optimisers

Training minimises a loss $`L(\theta)`$. Plain gradient descent (GD) is the baseline; every later optimiser patches one of its weaknesses.

```math
\theta_{t+1} = \theta_t - \eta \, \nabla_\theta L(\theta_t)
```

**GD variants (by data used per step)**

- **Batch GD**: whole dataset per update. Exact gradient, but slow and memory-heavy.
- **Stochastic GD (SGD)**: one sample per update. Fast, escapes shallow minima, but very noisy.
- **Mini-batch GD**: batch of 32 to 256. Balances noise and speed; the practical default.

**Core problems of vanilla GD**

1. **Ravines / ill-conditioned surfaces**: steep across the valley, shallow along it, so GD oscillates across and crawls along.
2. **One global learning rate $`\eta`$** for all parameters. Sparse and frequent features need different step sizes.
3. **Choosing $`\eta`$ is hard**: too large diverges, too small is slow.
4. **Plateaus and saddle points**: near-zero gradient stalls progress.
5. **Noisy mini-batch gradients** cause zig-zag updates.

## 2. Evolution of optimisers: problem, fix, limitation

Each step fixes the limitation of the one before it and introduces a new one.

### 2.1 SGD (mini-batch)

- **Need:** full-batch GD is too slow and memory-hungry.
- **Limitation:** noisy, oscillates in ravines, one fixed $`\eta`$, slow on plateaus.
- **Fixed by:** Momentum.

### 2.2 Momentum

- **Need:** damp oscillation across a ravine, speed up along it.
- **Idea:** keep an exponentially decaying average of past gradients (a velocity). Consistent directions add up; oscillating components cancel.
- **Limitation:** can overshoot the minimum since it cannot slow down before a rise. Still one global $`\eta`$.
- **Fixed by:** NAG.

### 2.3 Nesterov Accelerated Gradient (NAG)

- **Need:** momentum is blind; it computes the gradient at the current point, then applies the velocity.
- **Idea:** look ahead. Compute the gradient at $`\theta - \gamma v`$ so the update self-corrects before overshooting.
- **Limitation:** still one global learning rate.
- **Fixed by:** adaptive learning-rate methods (AdaGrad onwards).

### 2.4 AdaGrad

- **Need:** sparse features get few updates and need larger steps; frequent ones need smaller steps.
- **Idea:** divide $`\eta`$ by the square root of the accumulated sum of squared gradients, per parameter.
- **Limitation:** the accumulator only grows, so the effective rate shrinks monotonically and training stalls. Still needs a global $`\eta`$.
- **Fixed by:** RMSProp and AdaDelta.

### 2.5 RMSProp

- **Need:** stop AdaGrad's rate decaying to zero.
- **Idea:** replace the running sum with an exponential moving average of squared gradients (decay $`\rho \approx 0.9`$), so old gradients are forgotten.
- **Limitation:** still needs a hand-picked $`\eta`$; update units do not match the units of $`\theta`$.
- **Fixed by:** AdaDelta.

### 2.6 AdaDelta

- **Need:** remove the global learning rate and fix the unit mismatch.
- **Idea:** two moving averages: $`v_t`$ of squared gradients and $`u_t`$ of squared updates. The step is the ratio $`\sqrt{u}/\sqrt{v}`$ times the gradient, so no $`\eta`$ is needed.
- **Limitation:** no momentum-style averaging of the gradient direction; first steps are tiny, set only by $`\epsilon`$.
- **Fixed by:** Adam.

**Behaviour of $`u`$ and $`v`$ in AdaDelta.** They are *not* momentum terms; both are moving averages of squares. What matters is the ratio $`\sqrt{u}/\sqrt{v}`$, the effective learning rate.

- Large (steep) gradients: $`v`$ grows, ratio shrinks, step is damped (prevents overshoot).
- Small (shallow) gradients: $`v`$ decays, ratio grows, step is boosted (moves through plateaus).
- $`u > v`$ (ratio above 1): recent updates were large relative to recent gradients, typically a steep region followed by a plateau. The optimiser accelerates.
- $`u < v`$ (ratio below 1): recent gradients are large relative to recent updates, typically at the start (since $`u_0 = 0`$) or after a gradient spike. Steps are damped.

### 2.7 Adam

- **Need:** combine momentum (direction) with RMSProp (per-parameter scale).
- **Idea:** first moment $`m_t`$ (mean of gradients) and second moment $`v_t`$ (mean of squared gradients), both bias-corrected because they start at zero.
- **Limitation:** may fail to converge in some settings because $`v_t`$ can shrink and let the step size rise again. Sometimes generalises worse than SGD with momentum.
- **Fixed by:** AdaMax, NAdam, AMSGrad.

### 2.8 Adam variants

- **AdaMax:** replaces the $`L_2`$ norm in $`v_t`$ with the $`L_\infty`$ norm (a running max). More stable with large gradient outliers.
- **NAdam:** Adam with Nesterov momentum (look-ahead).
- **AMSGrad:** keeps the maximum of all past $`v_t`$, so the denominator never shrinks. Restores the convergence guarantee Adam lacks.

## 3. Learning rate schemes

Three families: epoch-based, validation-based, and gradient-based (section 2).

### 3.1 Based on epochs (fixed schedule)

**Need:** large $`\eta`$ early for fast progress, small $`\eta`$ late to settle in a minimum.

| Scheme | Idea | Limitation |
| --- | --- | --- |
| Step decay | Drop $`\eta`$ by a factor every $`k`$ epochs | Drop points and factor hand-tuned; sudden jumps |
| Exponential decay | Smooth continuous decay | Decays regardless of progress; $`k`$ must be tuned |
| Cyclical | $`\eta`$ oscillates between lower and upper bounds | Bounds and cycle length chosen by hand; can disturb a good solution |
| Cosine annealing | $`\eta`$ follows half a cosine from $`\eta_{\max}`$ to $`\eta_{\min}`$ | Needs total epochs in advance |
| Warm restart | Cosine annealing, then reset to $`\eta_{\max}`$ and repeat | Restart period is another hyperparameter |

Why cyclical and warm restarts: a decaying $`\eta`$ can trap training in a sharp local minimum. Periodically raising $`\eta`$ helps escape to a flatter, better-generalising one.

### 3.2 Based on validation

**Need:** epoch schedules ignore how training is going; here $`\eta`$ is chosen using validation loss.

- **Line search:** try candidates on a *linear* grid, keep the best validation loss. Limitation: most trials land in the same order of magnitude.
- **Log search:** try candidates on a *logarithmic* grid (e.g. $`10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}`$). Covers several orders of magnitude cheaply, which suits $`\eta`$ since it acts multiplicatively. Limitation: one full training run per candidate; coarse answer.

All of the above still need a human to pick the schedule or range. AdaGrad, RMSProp, AdaDelta and Adam adapt the rate automatically, per parameter.

## 4. Formulas with remarks

Notation: $`g_t = \nabla L(\theta_{t-1})`$ is the gradient, $`\eta`$ the learning rate, $`\epsilon \approx 10^{-8}`$ a stability constant, $`t`$ the step. All operations are element-wise.

### 4.1 Optimisers

**SGD**

```math
\theta_t = \theta_{t-1} - \eta\, g_t
```

Simplest. Noisy, one global $`\eta`$, oscillates in ravines.

**Momentum** ($`\gamma \approx 0.9`$)

```math
v_t = \gamma v_{t-1} + \eta g_t, \qquad \theta_t = \theta_{t-1} - v_t
```

Velocity accumulates consistent directions. Can overshoot.

**NAG**

```math
v_t = \gamma v_{t-1} + \eta \nabla L(\theta_{t-1} - \gamma v_{t-1}), \qquad \theta_t = \theta_{t-1} - v_t
```

Gradient taken at the look-ahead point; corrects overshoot.

**AdaGrad**

```math
G_t = G_{t-1} + g_t^2, \qquad \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{G_t} + \epsilon}\, g_t
```

$`G`$ only grows, so the effective rate decays to zero. Good for sparse data.

**RMSProp** ($`\rho \approx 0.9`$)

```math
E_t = \rho E_{t-1} + (1-\rho) g_t^2, \qquad \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{E_t} + \epsilon}\, g_t
```

Moving average fixes AdaGrad's decay. Still needs $`\eta`$.

**AdaDelta**

```math
v_t = \rho v_{t-1} + (1-\rho) g_t^2
```

```math
\Delta\theta_t = -\frac{\sqrt{u_{t-1} + \epsilon}}{\sqrt{v_t + \epsilon}}\, g_t, \qquad
u_t = \rho u_{t-1} + (1-\rho)\, \Delta\theta_t^2, \qquad
\theta_t = \theta_{t-1} + \Delta\theta_t
```

No $`\eta`$. The step is the ratio of RMS of past updates to RMS of gradients, so units match $`\theta`$.

**Adam** ($`\beta_1 = 0.9,\ \beta_2 = 0.999`$)

```math
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2
```

```math
\hat m_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^t}, \qquad
\theta_t = \theta_{t-1} - \frac{\eta\, \hat m_t}{\sqrt{\hat v_t} + \epsilon}
```

Bias correction is needed because $`m`$ and $`v`$ start at 0.

**AdaMax**

```math
u_t = \max(\beta_2 u_{t-1},\ |g_t|), \qquad \theta_t = \theta_{t-1} - \frac{\eta\, \hat m_t}{u_t}
```

$`L_\infty`$ version of Adam ($`m_t`$ as in Adam). No bias correction needed for $`u`$. This $`u`$ is not AdaDelta's $`u`$.

**NAdam**

```math
\theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{\hat v_t} + \epsilon}\left(\beta_1 \hat m_t + \frac{(1-\beta_1) g_t}{1-\beta_1^t}\right)
```

Adam with Nesterov look-ahead.

**AMSGrad**

```math
\hat v_t = \max(\hat v_{t-1},\ v_t), \qquad \theta_t = \theta_{t-1} - \frac{\eta\, m_t}{\sqrt{\hat v_t} + \epsilon}
```

The denominator never shrinks, which restores the convergence guarantee.

### 4.2 Learning rate schedules

**Step decay** ($`d`$ = drop factor, $`k`$ = epochs between drops)

```math
\eta_t = \eta_0 \cdot d^{\lfloor t/k \rfloor}
```

**Exponential decay**

```math
\eta_t = \eta_0\, e^{-kt}
```

**Cosine annealing** ($`T`$ = total epochs)

```math
\eta_t = \eta_{\min} + \tfrac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\frac{\pi t}{T}\right)
```

**Warm restart:** cosine annealing with $`t`$ reset to 0 every $`T_i`$ epochs; $`\eta`$ jumps back to $`\eta_{\max}`$ at each restart.

**Cyclical:** $`\eta`$ oscillates linearly between $`\eta_{\min}`$ and $`\eta_{\max}`$; cycle length is a hyperparameter.

> Check against your lecture slides: some courses write Momentum as $`v_t = \gamma v_{t-1} + (1-\gamma) g_t`$, or fold $`\eta`$ into the update step. Behaviour is the same; only the scaling of $`\eta`$ differs.

## 5. Exam revision summary

**One-line story:** each optimiser fixes the main flaw of the previous one.

1. **SGD:** noisy, oscillates, one $`\eta`$ for all parameters.
2. **Momentum:** adds a velocity to damp oscillation. Can overshoot.
3. **NAG:** gradient at the look-ahead point stops overshoot.
4. **AdaGrad:** per-parameter rate from the sum of squared gradients. Rate dies over time.
5. **RMSProp:** moving average instead of sum, so the rate does not die. Still needs $`\eta`$.
6. **AdaDelta:** adds a moving average of squared updates, so no $`\eta`$ is needed.
7. **Adam:** momentum ($`m`$) plus RMSProp ($`v`$), with bias correction.
8. **AdaMax / NAdam / AMSGrad:** $`L_\infty`$ norm, Nesterov look-ahead, non-shrinking $`v`$ for guaranteed convergence.

**Common exam questions**

| Question | Short answer |
| --- | --- |
| Why does AdaGrad stop learning? | $`\sum g^2`$ only grows, so $`\eta/\sqrt{G}`$ shrinks to zero |
| How does RMSProp fix it? | Exponential moving average forgets old gradients |
| What does AdaDelta remove? | The global learning rate. Step $`= (\sqrt{u}/\sqrt{v})\, g`$ |
| In AdaDelta, are $`u`$ and $`v`$ momentum? | No. Both are moving averages of squares: $`v`$ of gradients, $`u`$ of updates |
| AdaDelta with large vs small gradients | Large $`g`$ raises $`v`$, ratio falls, step damped. Small $`g`$ lowers $`v`$, ratio rises, step boosted |
| Why bias correction in Adam? | $`m`$ and $`v`$ start at 0, so early estimates are biased low. Divide by $`1-\beta^t`$ |
| Momentum vs NAG | Momentum takes the gradient at $`\theta`$. NAG takes it at $`\theta - \gamma v`$ |
| Why can Adam fail to converge? | $`v`$ can shrink, so the step grows. AMSGrad uses a running max of $`v`$ |
| Why cyclical or warm-restart rates? | Higher $`\eta`$ periodically escapes sharp minima and finds flatter ones |
| Line search vs log search | Log search samples $`\eta`$ on a log scale, covering many orders of magnitude |

**Memorise**

- Defaults: $`\gamma = 0.9`$, $`\rho = 0.9`$, $`\beta_1 = 0.9`$, $`\beta_2 = 0.999`$, $`\epsilon \approx 10^{-8}`$.
- Adaptive methods divide by $`\sqrt{\text{running average of } g^2}`$. Large gradient history means a smaller step.
- Momentum-type methods smooth the direction. Adaptive methods rescale the magnitude. Adam does both.
- Truncate intermediate values only when the question says so (as in the CNN numericals).
