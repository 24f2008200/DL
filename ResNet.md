# ResNet (Residual Networks)

He et al., 2015 ("Deep Residual Learning for Image Recognition"). Won ILSVRC 2015 with 152 layers.

## The problem that motivated it

Going deeper should help, since a deeper net can at least copy a shallower one. In practice, plain networks beyond about 20 layers showed a surprising result: **training error itself got worse**, not just test error.

This is the **degradation problem**, and it is not overfitting (overfitting would show low training error). It is also not mainly vanishing gradients, since batch norm and good initialization had largely fixed that. The issue is **optimization difficulty**: a stack of nonlinear layers struggles to learn even the identity mapping. If extra layers only needed to do nothing, a deeper net would match the shallow one, yet SGD fails to find that solution.

## Core idea: learn the residual

Instead of asking a block to learn the desired mapping $H(x)$ directly, let it learn the **residual**

$$F(x) = H(x) - x \quad\Rightarrow\quad y = F(x) + x$$

The $+x$ is a **skip (shortcut) connection** that adds the block's input to its output. A basic block:

```
x ──┬─► Conv3x3 → BN → ReLU → Conv3x3 → BN ─► (+) ─► ReLU ─► y
    └──────────────── identity shortcut ──────────┘
```

**Why this is easier:** if the optimal block is close to identity, the weights only need to be pushed toward $F(x) = 0$, which is easy (weights near zero). Fitting a small perturbation around identity is easier than building identity out of nonlinear layers.

## Why it helps gradient flow

For $y = x + F(x)$:

$$\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x}$$

Stacking blocks and backpropagating:

$$\frac{\partial L}{\partial x_l} = \frac{\partial L}{\partial x_L}\left(I + \frac{\partial}{\partial x_l}\sum_{i=l}^{L-1} F(x_i)\right)$$

The identity term $I$ gives the gradient a **direct path** from the loss to every earlier layer, unattenuated by weight matrices or activation derivatives. Even if the $F$ branches have tiny gradients, the signal still arrives. This ties in with your earlier question on early layers barely updating: skip connections are another remedy for that.

An alternative view (Veit et al., 2016): a ResNet behaves like an **ensemble of many paths** of different depths, and most of the gradient comes from relatively short paths.

## Handling dimension changes

Addition needs matching shapes. When channels or spatial size change:

- **Projection shortcut:** $y = F(x) + W_s x$, with $W_s$ a 1x1 conv (stride 2 to halve resolution).
- **Zero-padding** the extra channels (parameter-free, used in the paper's option A).

## Bottleneck block (ResNet-50/101/152)

To keep deep versions affordable, the block uses the 1x1 bottleneck idea from your earlier question:

```
x → 1x1 conv (reduce) → 3x3 conv → 1x1 conv (restore) → + x
```

For example 256 → 64 → 64 → 256 channels, so the 3x3 conv operates on a narrow representation.

## Variants

| Variant | Change |
|---|---|
| **Pre-activation ResNet** (ResNet v2) | BN and ReLU placed before the convs, leaving the shortcut path a pure identity; trains 1000+ layers more easily |
| **ResNeXt** | Grouped convolutions in the residual branch |
| **Wide ResNet** | Fewer layers, more channels per layer |
| **DenseNet** | Concatenates instead of adds; every layer sees all earlier features |
| **Stochastic depth** | Randomly drops residual branches in training |

Residual connections are also standard in Transformers (around every attention and MLP sublayer).

## Limitations

- **Diminishing returns with depth.** Going from 152 to 1000+ layers gives little or no accuracy gain (the 1202-layer CIFAR net in the paper was slightly worse than the 110-layer one), and can overfit.
- **Many layers contribute little.** Veit et al. found that deleting individual blocks barely hurts accuracy, which suggests much of the depth is redundant, and effective depth is smaller than nominal depth.
- **Cost and memory.** Deep ResNets are compute heavy, and activations must be stored for backprop. Inference is sequential in depth, so latency grows with layers.
- **Not a full fix for optimization.** Skip connections ease training but do not remove the need for batch norm, good initialization and sensible learning rates. Adding $x$ also makes activation variance grow with depth unless the residual branch is scaled or initialized small.
- **Shape constraints.** Dimension mismatches need projection shortcuts, which add parameters and are less "clean" than identity.
- **Feature reuse is limited.** Information is combined by summation, which can mix features in ways later layers cannot separate (one motivation for DenseNet's concatenation).
- **Architectural inductive bias.** For many modern vision tasks, transformer-based or hybrid models match or exceed ResNets at scale, though ResNets remain strong, simple baselines.

## Runnable check

This builds a residual block, confirms the identity gradient path, and compares gradients at the first layer of a deep plain vs. residual stack:

```python
import torch, torch.nn as nn

class Block(nn.Module):
    def __init__(self, d, residual):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, d))
        self.residual = residual
    def forward(self, x):
        return x + self.f(x) if self.residual else torch.tanh(self.f(x))

def first_layer_grad(residual, depth=50, d=32, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(*[Block(d, residual) for _ in range(depth)])
    x = torch.randn(16, d)
    net(x).pow(2).mean().backward()
    return net[0].f[0].weight.grad.abs().mean().item()

print(f"plain    (50 blocks) first-layer |grad|: {first_layer_grad(False):.2e}")
print(f"residual (50 blocks) first-layer |grad|: {first_layer_grad(True):.2e}")

# Identity is easy to represent: zero residual branch -> block == identity
blk = Block(8, True)
for p in blk.f.parameters(): nn.init.zeros_(p)
x = torch.randn(4, 8)
print("zero-weight residual block equals identity:", torch.allclose(blk(x), x))
```

Expected: the plain stack's first-layer gradient is many orders of magnitude smaller than the residual stack's, and the zero-weight block reproduces the input exactly. Exact magnitudes depend on the seed and initialization. Note that this demonstrates gradient flow, not the full degradation effect, which appears in training error on real deep networks.
