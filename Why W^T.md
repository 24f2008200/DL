# Why $W^\top$ and not $W^{-1}$?

**Backprop is not "running the layer in reverse."** It is the chain rule, and the chain rule produces the transpose of the Jacobian, not its inverse. The two ideas answer different questions.

## Two different questions

- **Inverse:** "Given the output $z$, what input $h$ produced it?" This solves $z = Wh + b$ for $h$.
- **Backprop:** "If I nudge $h$ slightly, how much does the loss $L$ change?" This is a sensitivity question about $L$, and it never asks us to recover $h$ from $z$.

## Derivation

Let $z = Wh + b$ with $W \in \mathbb{R}^{m\times n}$, $h \in \mathbb{R}^n$, $z \in \mathbb{R}^m$. Component-wise:

$$z_i = \sum_{j} W_{ij}\, h_j + b_i \quad\Rightarrow\quad \frac{\partial z_i}{\partial h_j} = W_{ij}$$

So the Jacobian $J = \partial z/\partial h$ is just $W$. The chain rule says $h_j$ affects $L$ through **every** $z_i$ it feeds into:

$$\frac{\partial L}{\partial h_j} = \sum_{i=1}^{m} \frac{\partial L}{\partial z_i}\,\frac{\partial z_i}{\partial h_j} = \sum_{i=1}^{m} W_{ij}\,\frac{\partial L}{\partial z_i}$$

Look at the index: we sum over the **first** index $i$ of $W_{ij}$, which is a column of $W$ dotted with $\partial L/\partial z$. That is exactly a row of $W^\top$:

$$\boxed{\frac{\partial L}{\partial h} = W^\top\,\frac{\partial L}{\partial z}}$$

Intuition: the forward pass **fans out** (each $h_j$ is sent to all $z_i$ with weight $W_{ij}$). The backward pass **collects** the blame arriving back along those same connections, with the same weights. Transposing just reverses which index you sum over.

## Why the inverse would be wrong (and often impossible)

1. **$W$ is usually not square.** A layer from 784 to 256 units has a $256\times784$ matrix, and non-square matrices have no inverse.
2. **Even if square, it may be singular or ill-conditioned.** Inverting is unstable and costs $O(n^3)$, whereas $W^\top v$ costs $O(n^2)$ and is free (just a different indexing).
3. **It would give the wrong answer.** $W^{-1}$ undoes the map, so it answers the first question above. The gradient is a **covector** (a row vector acting on perturbations), and covectors pull back through a linear map by the transpose, not the inverse.

## Dimension check

$\partial L/\partial z \in \mathbb{R}^m$ and $W^\top \in \mathbb{R}^{n\times m}$, so $W^\top \partial L/\partial z \in \mathbb{R}^n$, matching $h$. With $W^{-1}$ (if it existed) the shapes would only work when $m = n$, a coincidence rather than a principle.

## When do they coincide?

If $W$ is **orthogonal**, $W^{-1} = W^\top$. That is why orthogonal initialization keeps gradient norms stable across layers: $\|W^\top v\| = \|v\|$. This is a special case, not the general rule.

## Same logic for the weights

$$\frac{\partial L}{\partial W_{ij}} = \frac{\partial L}{\partial z_i}\, h_j \quad\Rightarrow\quad \frac{\partial L}{\partial W} = \frac{\partial L}{\partial z}\, h^\top$$

An outer product, again with no inverse anywhere.

## Runnable check

```python
import torch

torch.manual_seed(0)
m, n = 3, 5                       # non-square: W has no inverse
W = torch.randn(m, n)
b = torch.randn(m)
h = torch.randn(n, requires_grad=True)

z = W @ h + b
L = (torch.sin(z) ** 2).sum()     # any scalar loss
L.backward()

dL_dz = (2 * torch.sin(z) * torch.cos(z)).detach()   # computed by hand
print("autograd dL/dh :", h.grad)
print("W^T dL/dz      :", W.T @ dL_dz)               # matches
print("match:", torch.allclose(h.grad, W.T @ dL_dz))

# Square, non-orthogonal W: the inverse gives a DIFFERENT (wrong) answer
Ws = torch.randn(4, 4)
v = torch.randn(4)
print("\nW^T v      :", Ws.T @ v)
print("W^{-1} v   :", torch.linalg.inv(Ws) @ v)       # differs

# Orthogonal W: they coincide
Q, _ = torch.linalg.qr(torch.randn(4, 4))
print("\northogonal: W^T v == W^{-1} v ?", torch.allclose(Q.T @ v, torch.linalg.inv(Q) @ v, atol=1e-5))
```

Expected output: autograd and $W^\top\,\partial L/\partial z$ match even though $W$ is $3\times5$ and has no inverse. For a generic square $W$, $W^\top v \neq W^{-1}v$. For orthogonal $Q$ the two agree.
