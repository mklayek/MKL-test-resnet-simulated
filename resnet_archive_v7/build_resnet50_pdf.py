#!/usr/bin/env python3
"""
Build RESNET50_ALGORITHM.pdf from the algorithm description.
Requires: pip install fpdf2
"""
import os
import re

try:
    from fpdf import FPDF
except ImportError:
    raise SystemExit("Install fpdf2: pip install fpdf2")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PDF = os.path.join(SCRIPT_DIR, "RESNET50_ALGORITHM.pdf")


def ascii_text(s: str) -> str:
    """Replace Unicode dashes etc. for fpdf2 latin-1 output."""
    return s.replace("\u2014", "-").replace("\u2013", "-").replace("\u2019", "'")


class PDF(FPDF):
    def __init__(self):
        super().__init__()
        self.set_auto_page_break(auto=True, margin=15)

    def header(self):
        self.set_font("Helvetica", "", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 6, ascii_text("ResNet50-VAE GPR Target Extraction - Algorithm & Code Reference"), align="C")
        self.ln(8)

    def section_title(self, title: str):
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(0, 0, 0)
        self.multi_cell(170, 8, ascii_text(title))
        self.ln(2)

    def subsection(self, title: str):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(0, 0, 0)
        self.multi_cell(170, 6, ascii_text(title))
        self.ln(1)

    def body(self, text: str):
        self.set_font("Helvetica", "", 9)
        self.set_text_color(0, 0, 0)
        text = ascii_text(text)
        text = re.sub(r"[ \t]+", " ", text).strip()
        for block in text.split("\n\n"):
            block = block.strip()
            if not block:
                continue
            self.multi_cell(170, 5, ascii_text(block))
            self.ln(2)
        self.ln(1)

    def code_ref(self, line: str):
        self.set_font("Courier", "", 8)
        self.set_text_color(60, 60, 100)
        self.multi_cell(170, 5, ascii_text(line))
        self.set_font("Helvetica", "", 9)
        self.set_text_color(0, 0, 0)
        self.ln(2)


def main():
    pdf = PDF()
    pdf.set_margins(20, 15, 20)
    pdf.add_page()
    w = 170  # content width
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(w, 10, ascii_text("ResNet50-VAE Algorithm for GPR Target Extraction"))
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(
        w, 6,
        ascii_text(
            "Extract target B-scan from cluttered GPR data using a ResNet50 encoder, "
            "VAE bottleneck, and UNet-style decoder. Code refs: model.py, loss.py, train.py."
        )
    )
    pdf.ln(8)

    # 1. High-Level Pipeline
    pdf.section_title("1. High-Level Pipeline")
    pdf.body(
        "The model takes a single-channel B-scan (raw GPR trace), encodes with ResNet50, "
        "compresses to a latent distribution (VAE), then decodes with skip connections to produce a target mask in [0, 1]."
    )
    pdf.subsection("Stages and code locations")
    pdf.body(
        "Encode: model.py — ResNet50Encoder, GPRResNetVAE. Input (B,1,H,W) -> bottleneck + 4 skip maps.\n"
        "Bottleneck: model.py — VAEBottleneck. (B,2048,h,w) -> z, mu, log_var.\n"
        "Decode: model.py — UNetDecoder, GPRResNetVAE. z + skips -> (B,1,H,W).\n"
        "Loss: loss.py — GPRVAELoss, soft_dice_loss, kld_loss. pred, target, mu, log_var -> total, dice, kld."
    )
    pdf.ln(4)

    # 2. ResNet50 Encoder
    pdf.section_title("2. ResNet50 Encoder (model.py)")
    pdf.subsection("2.1 First conv for 1-channel: _replace_first_conv_1channel (model.py, lines 13–23)")
    pdf.body(
        "ResNet50 was trained on 3-channel RGB. This function replaces the first Conv2d so the network "
        "accepts 1-channel GPR B-scans. New layer: nn.Conv2d(in_channels=1, same out_channels, kernel 7, stride 2, padding 3)."
    )
    pdf.subsection("2.2 ResNet50Encoder class (model.py, lines 26–55)")
    pdf.body(
        "Uses ResNet50 (optionally ImageNet-pretrained) without the final fc head. Returns deepest feature map plus four skip maps."
    )
    pdf.body(
        "Init (32–44): Load resnet50, replace first conv for 1ch, keep conv1, bn1, relu, maxpool, layer1–layer4. No fc.\n"
        "Forward (46–55): conv1->bn1->relu->maxpool (1/4 resolution); layer1->s1 (1/4, 256ch); layer2->s2 (1/8, 512ch); "
        "layer3->s3 (1/16, 1024ch); layer4->s4 (1/32, 2048ch). s4 is bottleneck; s1–s4 are skips for the decoder."
    )
    pdf.body(
        "ResNet50 here = standard Bottleneck blocks (1x1, 3x3, 1x1 convs + skip) as feature extractor."
    )
    pdf.ln(4)

    # 3. VAE Bottleneck
    pdf.section_title("3. VAE Bottleneck (model.py)")
    pdf.subsection("VAEBottleneck (model.py, lines 58–84)")
    pdf.body(
        "Flattens encoder bottleneck (B,C,h,w)->(B,C*h*w), projects to mean (mu) and log-variance (log_var), "
        "samples z = mu + sigma*epsilon (reparameterization trick) so gradients flow through sampling."
    )
    pdf.body(
        "Init (61–66): fc_mu and fc_logvar linear layers from flattened size to latent_dim (e.g. 512).\n"
        "Forward (68–77): flatten; mu=fc_mu(x), log_var=fc_logvar(x); clamp log_var to [-20,20]; z = mu + exp(0.5*log_var)*randn (79–84)."
    )
    pdf.ln(4)

    # 4. UNet Decoder
    pdf.section_title("4. UNet-Style Decoder (model.py)")
    pdf.subsection("UNetDecoder (model.py, lines 86–162)")
    pdf.body(
        "Maps latent z back to 2D image (e.g. 256x256) via transposed convolutions and skip connections from the encoder."
    )
    pdf.body(
        "Init: fc_decode (104) linear latent_dim -> 2048*8*8; up1–up5 are ConvTranspose2d (kernel 4, stride 2) + BN + ReLU; "
        "channel counts account for concat with skips. up1: 2048*2->1024 (8->16); up2: 1024*2->512 (16->32); up3: 512*2->256 (32->64); "
        "up4: 256*2->128 (64->128); up5: 128->64 (128->256). final: 1x1 conv 64->1 (134)."
    )
    pdf.body(
        "Forward (136–162): reshape z to (B,2048,8,8); concat with skip4, up1; concat skip3, up2; skip2, up3; skip1, up4; up5; final; "
        "optional bilinear resize to out_size."
    )
    pdf.ln(4)

    # 5. Full Model
    pdf.section_title("5. Full Model: GPRResNetVAE (model.py, lines 164–202)")
    pdf.body(
        "Wires encoder -> VAE bottleneck -> decoder; applies sigmoid so output in [0,1].\n"
        "Init (171–193): ResNet50Encoder(1ch), bottleneck_dim=2048*h*w, VAEBottleneck, UNetDecoder with base_size=h, out_size=image_size.\n"
        "Forward (195–199): s4,s1,s2,s3 = encoder(x); z, mu, log_var = bottleneck(s4); out = decoder(z,s1,s2,s3,s4); return sigmoid(out), mu, log_var.\n"
        "decode_only (201–202): same decoder+sigmoid for inference with given z and skips."
    )
    pdf.ln(4)

    # 6. Loss
    pdf.section_title("6. Loss Functions (loss.py)")
    pdf.subsection("soft_dice_loss (loss.py, lines 12–29)")
    pdf.body(
        "Soft Dice loss (1 - Dice) for pred vs target in [0,1]. Dice = (2*intersection + eps)/(pred.sum + target.sum + eps); loss = 1 - Dice, mean over batch."
    )
    pdf.subsection("kld_loss (loss.py, lines 32–38)")
    pdf.body(
        "KL(N(mu, sigma^2) || N(0,1)). Formula: -0.5*sum(1 + log_var - mu^2 - exp(log_var)). log_var clamped for stability."
    )
    pdf.subsection("GPRVAELoss (loss.py, lines 41–63)")
    pdf.body(
        "total = dice_loss + beta * kld_loss (beta default 0.001). Forward returns (total, dice, kld)."
    )
    pdf.ln(4)

    # 7. Training
    pdf.section_title("7. Training (train.py)")
    pdf.body(
        "Forward: pred, mu, log_var = model(raw). Loss: criterion(pred, label, mu, log_var) -> total (Dice + beta*KLD); backprop; optimizer step."
    )
    pdf.ln(4)

    # 8. Summary table
    pdf.section_title("8. Summary — Code References (file : function, lines)")
    pdf.code_ref("model.py : _replace_first_conv_1channel (13–23) — 1-channel input adapter")
    pdf.code_ref("model.py : ResNet50Encoder (26–55) — backbone, s4 + skips s1–s4")
    pdf.code_ref("model.py : VAEBottleneck (58–84) — mu, log_var, z = mu + sigma*eps")
    pdf.code_ref("model.py : UNetDecoder (86–162) — z + skips -> mask")
    pdf.code_ref("model.py : GPRResNetVAE (164–202) — full pipeline, sigmoid output")
    pdf.code_ref("loss.py : soft_dice_loss (12–29) — 1 - Dice(pred, target)")
    pdf.code_ref("loss.py : kld_loss (32–38) — KL to N(0,1)")
    pdf.code_ref("loss.py : GPRVAELoss (41–63) — total = dice + beta*kld")

    pdf.output(OUTPUT_PDF)
    print("Wrote", OUTPUT_PDF)


if __name__ == "__main__":
    main()
