# ResNet50-VAE Algorithm for GPR Target Extraction

**Purpose:** Extract target B-scan from cluttered GPR (ground-penetrating radar) data using a ResNet50 encoder, a variational autoencoder (VAE) bottleneck, and a UNet-style decoder.

---

## 1. High-Level Pipeline

The model takes a single-channel B-scan image (raw GPR trace), encodes it with ResNet50, compresses to a latent distribution (VAE), then decodes with skip connections to produce a target mask in [0, 1].

| Stage        | Module / Code location                    | Input → Output (conceptually) |
|-------------|--------------------------------------------|--------------------------------|
| Encode      | `model.py`: `ResNet50Encoder`, `GPRResNetVAE` | (B, 1, H, W) → bottleneck + 4 skip maps |
| Bottleneck  | `model.py`: `VAEBottleneck`                | (B, 2048, h, w) → z, μ, log σ² |
| Decode      | `model.py`: `UNetDecoder`, `GPRResNetVAE`  | z + skips → (B, 1, H, W)       |
| Loss        | `loss.py`: `GPRVAELoss`, `soft_dice_loss`, `kld_loss` | pred, target, μ, log_var → total, dice, kld |

---

## 2. ResNet50 Encoder (model.py)

### 2.1 First convolution for 1-channel input

**Function:** `_replace_first_conv_1channel` (model.py, lines 13–23)

- **What it does:** ResNet50 was trained on 3-channel RGB images. The first layer is replaced so the network accepts **1-channel** GPR B-scans.
- **Code:** Replaces `module.conv1` with a new `nn.Conv2d(in_channels=1, out_channels=old.out_channels, kernel_size=7, stride=2, padding=3)` so only the number of input channels changes; spatial and channel dimensions after this layer stay the same as in the original ResNet.

### 2.2 ResNet50Encoder class (model.py, lines 26–55)

- **What it does:** Uses ResNet50 (optionally ImageNet-pretrained) **without** the final fully connected classification head. It returns the deepest feature map plus four intermediate “skip” feature maps for the decoder.

**Initialization (lines 32–44):**

- Loads `resnet50` from torchvision (with optional `ResNet50_Weights.IMAGENET1K_V2`).
- Replaces the first conv for 1-channel input (line 36).
- Keeps: `conv1`, `bn1`, `relu`, `maxpool`, then ResNet blocks `layer1`–`layer4`. No `fc` layer.

**Forward (lines 46–55):**

- **conv1 → bn1 → relu → maxpool:** First conv (7×7, stride 2) + BN + ReLU + maxpool reduce spatial size to **1/4** of input (e.g. 256→64).
- **layer1 (s1):** Output **1/4** resolution, **256** channels — first skip.
- **layer2 (s2):** **1/8**, **512** channels — second skip.
- **layer3 (s3):** **1/16**, **1024** channels — third skip.
- **layer4 (s4):** **1/32**, **2048** channels — **bottleneck** feature map returned to VAE; also used as skip4 in the decoder.

So the “ResNet50 algorithm” here is: **standard ResNet50 blocks (Bottleneck units with 1×1, 3×3, 1×1 convs and skip connections)** used as a feature extractor that outputs one low-resolution high-channel map plus four multi-scale skip maps.

---

## 3. VAE Bottleneck (model.py)

### 3.1 VAEBottleneck class (model.py, lines 58–84)

- **What it does:** Treats the encoder’s bottleneck feature map as a flat vector, projects it to **mean (μ)** and **log-variance (log σ²)**, then samples a latent vector **z** via the reparameterization trick so that backpropagation works through sampling.

**Initialization (lines 61–66):**

- `fc_mu`: linear layer from flattened encoder output size to `latent_dim` (e.g. 512).
- `fc_logvar`: same input size → `latent_dim`, outputs log-variance for each latent dimension.

**Forward (lines 68–77):**

- Flatten encoder output: `(B, C, h, w) → (B, C*h*w)` (line 71).
- `mu = fc_mu(x)`, `log_var = fc_logvar(x)` (lines 72–73).
- **Clamp** `log_var` to [-20, 20] (line 75) to avoid overflow in `exp(log_var)` and NaNs in KLD and sampling.
- **Reparameterize:** `z = mu + sigma * epsilon`, with `sigma = exp(0.5*log_var)` and `epsilon ~ N(0,1)` (lines 79–84). This makes z stochastic while keeping gradients flowing through μ and σ.

So the “algorithm” in this block is: **VAE reparameterization**: encode to (μ, log σ²), sample z = μ + σ·ε, and pass z to the decoder; training will use μ and log_var in the KLD term in `loss.py`.

---

## 4. UNet-Style Decoder (model.py)

### 4.1 UNetDecoder class (model.py, lines 86–162)

- **What it does:** Maps the latent vector **z** back to a 2D image of the same size as the encoder input (e.g. 256×256), using **transposed convolutions** and **skip connections** from the encoder (UNet-style) to recover spatial detail.

**Initialization (lines 93–134):**

- **fc_decode (line 104):** One linear layer: `latent_dim → 2048 * base_size * base_size`. For 256×256 input, base_size = 8, so this gives (B, 2048, 8, 8) after reshape.
- **Up path (up1–up5):** Each block is **ConvTranspose2d** (kernel 4, stride 2, padding 1) to double spatial size, then BatchNorm and ReLU. Channel counts are chosen so that after concatenating with the corresponding skip from the encoder, the next layer has the right number of input channels:
  - up1: 2048×2 (decoder + skip4) → 1024 ch, 8→16.
  - up2: 1024×2 + skip3 → 512 ch, 16→32.
  - up3: 512×2 + skip2 → 256 ch, 32→64.
  - up4: 256×2 + skip1 → 128 ch, 64→128.
  - up5: 128 → 64 ch, 128→256.
- **final (line 134):** 1×1 Conv2d: 64 → `out_channels` (1). No activation here; sigmoid is applied in the full model.

**Forward (lines 136–162):**

- Reshape z to (B, 2048, 8, 8) (lines 145–146).
- **Concatenate** decoder feature with **skip4**, then up1 → 16×16 (lines 149–150).
- Concatenate with **skip3**, up2 → 32×32 (152–153).
- Concatenate with **skip2**, up3 → 64×64 (154–155).
- Concatenate with **skip1**, up4 → 128×128 (156–157).
- up5 → 256×256 (158).
- final 1×1 conv (159). If spatial size still does not match `out_size`, bilinear interpolation is applied (160–161).

So the “algorithm” here is: **deterministic decoding** from z with **skip connections** so that high-resolution encoder features (edges, structure) are reused when reconstructing the target mask.

---

## 5. Full Model: GPRResNetVAE (model.py)

### 5.1 GPRResNetVAE class (model.py, lines 164–202)

- **What it does:** Wires encoder → VAE bottleneck → decoder and applies sigmoid on the decoder output so the result is in [0, 1] for mask prediction.

**Initialization (lines 171–193):**

- Builds `ResNet50Encoder` (1 channel, optional pretrained).
- Computes bottleneck spatial size: `h, w = image_size // 32` (e.g. 8×8 for 256×256).
- `bottleneck_dim = 2048 * h * w` — flattened size of layer4 output.
- Builds `VAEBottleneck(bottleneck_dim, latent_dim)` and `UNetDecoder` with matching `base_size=h`, `out_size=image_size`.

**Forward (lines 195–199):**

- `s4, s1, s2, s3 = self.encoder(x)` — get bottleneck and four skip maps.
- `z, mu, log_var = self.bottleneck(s4)` — encode to latent and get (μ, log_var) for loss.
- `out = self.decoder(z, s1, s2, s3, s4)` — decode with skips.
- Return `(torch.sigmoid(out), mu, log_var)` so the training loss can use **sigmoid(pred)** vs target, and **mu, log_var** for KLD.

**decode_only (lines 201–202):** For inference when you already have z and skip maps (no sampling); applies the same decoder + sigmoid.

---

## 6. Loss Functions (loss.py)

### 6.1 soft_dice_loss (loss.py, lines 12–29)

- **What it does:** Computes a **soft Dice loss** (1 − Dice) between predicted and target B-scans, both in [0, 1]. Used for **structural overlap** (contours, shapes) rather than pixel-wise L2.

- **Formula (conceptually):** For each sample, flatten pred and target; Dice = (2·(pred·target).sum() + ε) / (pred.sum() + target.sum() + ε); loss = 1 − Dice, then mean over batch.

- **Code:** Flatten pred/target (lines 21–22), intersection and union (23–24), dice and loss (25–26), optional mean (27–29).

### 6.2 kld_loss (loss.py, lines 32–38)

- **What it does:** KL divergence from the encoder’s posterior **N(μ, σ²)** to the standard normal **N(0, 1)**. Encourages the latent space to be well-behaved and regularizes the VAE.

- **Formula:** KLD = -0.5 * sum(1 + log_var - μ² - exp(log_var)). log_var is clamped (e.g. -20..20) for numerical stability (line 34).

### 6.3 GPRVAELoss (loss.py, lines 41–63)

- **What it does:** Combines **Dice** (reconstruction/structure) and **KLD** (regularization): `total = dice_loss + beta * kld_loss`. `beta` (default 0.001) controls how strong the VAE regularizer is.

- **Forward (52–62):** Computes `soft_dice_loss(pred, target)`, `kld_loss(mu, log_var)`, and `total = dice + self.beta * kld`, and returns `(total, dice, kld)` so training can log or weight them separately.

---

## 7. Training Usage (train.py)

- **Forward pass:** In the training loop, `pred, mu, log_var = model(raw)` (train.py, model forward call). So the “ResNet50 algorithm” is used inside this full forward: encoder (ResNet50) → VAE bottleneck → decoder → sigmoid.
- **Loss:** `criterion(pred, label, mu, log_var)` returns total loss (Dice + β·KLD), which is backpropagated; optimizer updates encoder, bottleneck, and decoder parameters.

---

## 8. Summary Table (Code References)

| Component            | File:Function / lines      | Role |
|----------------------|----------------------------|------|
| 1ch conv             | model.py:`_replace_first_conv_1channel` (13–23) | Adapt ResNet50 to 1-channel B-scan input. |
| Encoder              | model.py:`ResNet50Encoder` (26–55)       | ResNet50 backbone; outputs s4 + skips s1–s4. |
| VAE bottleneck       | model.py:`VAEBottleneck` (58–84)        | Flatten s4 → μ, log_var; sample z = μ + σ·ε. |
| Decoder              | model.py:`UNetDecoder` (86–162)         | z + skips → transposed convs → mask. |
| Full model           | model.py:`GPRResNetVAE` (164–202)       | encoder → bottleneck → decoder → sigmoid. |
| Dice loss            | loss.py:`soft_dice_loss` (12–29)       | 1 − soft Dice(pred, target). |
| KLD loss             | loss.py:`kld_loss` (32–38)              | KL(N(μ,σ²) ‖ N(0,1)). |
| Combined loss        | loss.py:`GPRVAELoss` (41–63)            | total = dice + beta * kld. |

This document and the referenced code together describe the **ResNet50 algorithm** as used in this project: ResNet50 encoder + VAE latent space + UNet-style decoder for GPR target extraction.
