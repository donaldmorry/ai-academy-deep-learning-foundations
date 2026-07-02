# Section 14.8: Implementation

> **Source:** *Deep Learning* - Goodfellow, Bengio & Courville, Chapter 14 (implementation synthesis)  
> **Prerequisites:** [Sections 14.1-14.7](./section-01-undercomplete-autoencoders.md); [Chapter 09 - Convolutional Networks](../chapter-09-convolutional-networks/README.md)  
> **Vocabulary:** [GLOSSARY.md](../../GLOSSARY.md)  
> **Math conventions:** [MATH_CONVENTIONS.md](../../MATH_CONVENTIONS.md)

---

## From Equations to Training Loops

Theory without implementation leaves autoencoders as diagrams. This section synthesizes Chapter 14 into **production-minded PyTorch patterns**: MLP and convolutional autoencoders, training loops, diagnostics, and hooks for denoising, sparsity, and VAE-style heads.

Analogy: previous sections taught grammar; here you write complete paragraphs - encoder shapes, loss wiring, and the debugging checklist when reconstructions look like gray mush.

Lab 14 ([lab-14.md](./section-lab-14-autoencoders.md)) extends these patterns to MNIST with noise corruption and anomaly detection.

---

## MLP Autoencoder Template

Architecture recipe for vector data (tabular, flattened MNIST):

| Layer block | Encoder | Decoder |
|-------------|---------|---------|
| Shape flow | $n \to h_1 \to h_2 \to d$ | $d \to h_2 \to h_1 \to n$ |
| Activations | ReLU (hidden), none/ sigmoid (code/out) | Mirror encoder |
| Output | Code $h \in \mathbb{R}^d$ | $\hat{x}$ matching input domain |

$$
\hat{x} = g_\phi(f_\theta(x)), \quad \mathcal{L} = \mathrm{BCE}(\hat{x}, x) \text{ or } \|\hat{x}-x\|^2
$$
> **Readable form:** Forward through encoder then decoder; loss matches output activation to input representation (sigmoid+BCE for [0,1], linear+MSE for standardized data).

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class MLPAutoencoder(nn.Chapter):
    def __init__(self, dims=(784, 256, 64, 32), out_activation=nn.Sigmoid()):
        super().__init__()
        e_dims, d_dims = dims, list(reversed(dims))
        def mlp(shape, act=nn.ReLU):
            layers = []
            for i in range(len(shape) - 1):
                layers += [nn.Linear(shape[i], shape[i+1])]
                if i < len(shape) - 2:
                    layers += [act()]
            return nn.Sequential(*layers)
        self.encoder = mlp(e_dims)
        self.decoder = nn.Sequential(*list(mlp(d_dims).children())[:-0])  # rebuild
        self.decoder = mlp(d_dims)
        self.out_act = out_activation

    def encode(self, x):
        return self.encoder(x)

    def decode(self, h):
        return self.out_act(self.decoder(h))

    def forward(self, x):
        h = self.encode(x)
        return self.decode(h), h

def train_ae(model, loader, epochs=20, lr=1e-3, device="cpu"):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    for epoch in range(epochs):
        total = 0.0
        for (x,) in loader:
            x = x.to(device).view(x.size(0), -1)
            x_hat, _ = model(x)
            loss = nn.functional.mse_loss(x_hat, x)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * x.size(0)
        print(f"epoch {epoch+1}: loss={total/len(loader.dataset):.4f}")
```

---

## Convolutional Autoencoder for Images

Preserve spatial structure with Conv2d encoder and ConvTranspose2d (or upsample + Conv) decoder:

```
Encoder:  (B,1,28,28) → Conv stride2 → Conv stride2 → (B,C,h,w) → Flatten → d
Decoder:  d → Unflatten → ConvTranspose stride2 → ConvTranspose stride2 → (B,1,28,28)
```

$$
h = f_{\text{cnn}}(x), \quad \hat{x} = g_{\text{cnn}}(h)
$$
> **Readable form:** Convolutional encoder shrinks spatial size while growing channels; decoder reverses the process.

```python
class ConvAE(nn.Chapter):
    def __init__(self, code_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, code_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(code_dim, 64 * 7 * 7), nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid(),
        )

    def forward(self, x):
        h = self.encoder(x)
        return self.decoder(h), h
```

Verify output shape matches input: `assert x_hat.shape == x.shape`.

---

## Wiring Regularizers

Modular loss composition:

```python
def autoencoder_step(model, x, mode="plain", lam=1e-4, beta=1.0, noise=0.3):
    if mode == "denoise":
        x_in = (x + noise * torch.randn_like(x)).clamp(0, 1)
        target = x
    else:
        x_in, target = x, x
    x_hat, h = model(x_in)
    loss = nn.functional.mse_loss(x_hat, target)
    if mode == "sparse":
        rho_hat = h.mean(0)
        rho = torch.tensor(0.05, device=h.device)
        kl = (rho * torch.log(rho / rho_hat.clamp(1e-8)) +
              (1-rho) * torch.log((1-rho) / (1-rho_hat).clamp(1e-8))).sum()
        loss = loss + beta * kl
    if mode == "contractive":
        x_in.requires_grad_(True)
        h = model.encode(x_in)
        grads = torch.autograd.grad(h.sum(), x_in, create_graph=True)[0]
        loss = loss + lam * (grads ** 2).sum(1).mean()
    return loss
```

Switch `mode` per Section 14.2-14.5; log separate loss components in TensorBoard.

---

## Training Loop with Validation and Checkpointing

```python
def validate(model, loader, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for (x,) in loader:
            x = x.view(x.size(0), -1).to(device)
            x_hat, _ = model(x)
            total += nn.functional.mse_loss(x_hat, x, reduction="sum").item()
    return total / len(loader.dataset)

best_val, patience, bad = float("inf"), 10, 0
for epoch in range(max_epochs):
    model.train()
    for (x,) in train_loader:
        x = x.view(x.size(0), -1).to(device)
        loss = autoencoder_step(model, x, mode="denoise")
        opt.zero_grad(); loss.backward(); opt.step()
    val = validate(model, val_loader, device)
    if val < best_val:
        best_val, bad = val, 0
        torch.save(model.state_dict(), "best_ae.pt")
    else:
        bad += 1
        if bad >= patience:
            break
```

Save **best validation** weights - reconstruction overfits quickly on small sets.

---

## Convolutional Shape Reference (MNIST 28×28)

| Stage | Shape | Operation |
|-------|-------|-----------|
| Input | (B, 1, 28, 28) | - |
| Enc conv1 | (B, 32, 14, 14) | stride 2 |
| Enc conv2 | (B, 64, 7, 7) | stride 2 |
| Code | (B, code_dim) | Linear |
| Output | (B, 1, 28, 28) | ConvTranspose ×2 |

Wrong `output_padding` yields $27\times 27$ or $29\times 29$ - assert `x_hat.shape == x.shape` after every architecture change.

---

## Training Diagnostics

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| Gray average output | Collapsed code / LR too high | Lower LR, reduce λ or β |
| Perfect train, bad val | Overfit | Dropout, denoising, early stop |
| Checkerboard artifacts | ConvTranspose overlap | Upsample + Conv instead |
| NaN loss | LR too high, bad init | Gradient clip, lower LR |

Visualize each epoch: grid of $(x, \hat{x})$ and histogram of code norms. For anomaly detection, plot score distribution on train vs test anomalies.

---

## Hyperparameter Checklist

| Hyperparameter | Typical start | Notes |
|----------------|---------------|-------|
| Code dim $d$ | 16-128 for MNIST | Scale with task complexity |
| Learning rate | 1e-3 Adam | Reduce if loss spikes |
| Batch size | 64-256 | Larger stabilizes sparse ρ̂ |
| Denoise noise σ | 0.2-0.4 on [0,1] | Scale with input range |
| KL / sparsity β | 1e-3 - 1 | Increase until codes used |

Use validation reconstruction for model selection; keep test set for final anomaly detection metrics only.

---

## Connection to Course 4

Implementation patterns here map directly to Course 4 generative stacks:

- **VAE** - swap bottleneck for `VAEHead`, add `kl_gaussian` ([Chapter 03](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md))
- **GAN encoder** - reuse `encode()` in BiGAN/ALI setups ([Chapter 04](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-04-generative-adversarial-networks/README.md))
- **Diffusion** - replace single-step decode with noise prediction U-Net ([Chapter 08](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-08-diffusion-models/README.md))

Convolutional encoder backbones often match classification CNNs minus the final FC layer - enabling **transfer** from ImageNet weights ([Chapter 15, Section 5](../chapter-15-representation-learning/section-05-transfer-learning.md)).

---

## Common Pitfalls

1. **Flatten without remembering spatial dims** - decoder Unflatten size mismatch.
2. **Sigmoid + MSE on pixels** - use BCE for bounded outputs.
3. **No normalization** - MNIST to [0,1] vs [-1,1] must match final activation.
4. **Single loss curve** - log recon vs regularizer separately.
5. **Skipping `model.eval()` at inference** - dropout corrupts anomaly scores.

---

## Key Takeaways

1. MLP autoencoders suit vector data; ConvAEs preserve image spatial structure.
2. Encoder/decoder symmetry (mirrored dims or channels) simplifies tuning.
3. Regularizers plug into the training step as modular loss terms.
4. Visual and statistical diagnostics catch collapse and overfitting early.
5. Same PyTorch skeleton extends to VAEs and Course 4 generative models.

---

## Reflection Questions

1. Why use ConvTranspose vs upsample + Conv for the decoder?
2. How would you log separate reconstruction and KL terms in training?
3. What shape tensor exits the encoder for 28×28 MNIST with two stride-2 convs?
4. How do you freeze the encoder for downstream classification?
5. Which Lab 14 extensions would you add for contractive AE?

---

## References

- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Chapter 14. [https://www.deeplearningbook.org/](https://www.deeplearningbook.org/)
- PyTorch documentation - ConvTranspose2d, autograd.
- Course 4 - [Variational Autoencoders](https://github.com/Collaborative-ai/ai-academy-generative-deep-learning-systems/blob/main/chapters/chapter-03-variational-autoencoders/README.md)
- Lab - [Lab 14: Denoising Convolutional Autoencoder](./section-lab-14-autoencoders.md)

---

**Previous:** [Section 14.7 - From Autoencoders to VAEs](./section-07-from-autoencoders-to-vaes.md)  
**Next:** [Chapter 15 - Representation Learning](../chapter-15-representation-learning/README.md) · [Section 15.1](../chapter-15-representation-learning/section-01-what-makes-a-good-representation.md)
