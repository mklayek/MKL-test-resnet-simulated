"""
ResNet50-VAE encoder + UNet-style decoder for GPR B-scan target extraction.
Encoder: pretrained ResNet50 (first conv 1 channel), no classification head.
Bottleneck: VAE with mean and log_var, reparameterization trick.
Decoder: transposed convolutions with skip connections; final sigmoid.
"""

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


def _replace_first_conv_1channel(module: nn.Module, in_channels: int = 1) -> None:
    """Replace first Conv2d in ResNet to accept in_channels (e.g. 1)."""
    old = module.conv1
    module.conv1 = nn.Conv2d(
        in_channels,
        old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        bias=old.bias is not None,
    )


class ResNet50Encoder(nn.Module):
    """
    ResNet50 backbone without fc; returns final feature map and skip connections.
    Input: (B, 1, H, W). Output: (bottleneck, skip1, skip2, skip3, skip4).
    For 256x256: skip1 64x64/256ch, skip2 32x32/512ch, skip3 16x16/1024ch, skip4 8x8/2048ch.
    """

    def __init__(self, in_channels: int = 1, pretrained: bool = True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        resnet = resnet50(weights=weights)
        _replace_first_conv_1channel(resnet, in_channels)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1  # 256 ch, 1/4
        self.layer2 = resnet.layer2   # 512 ch, 1/8
        self.layer3 = resnet.layer3   # 1024 ch, 1/16
        self.layer4 = resnet.layer4   # 2048 ch, 1/32

    def forward(self, x: torch.Tensor):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)   # 1/4
        s1 = self.layer1(x)   # 1/4, 256ch
        s2 = self.layer2(s1)  # 1/8, 512ch
        s3 = self.layer3(s2)  # 1/16, 1024ch
        s4 = self.layer4(s3)  # 1/32, 2048ch
        return s4, s1, s2, s3


class VAEBottleneck(nn.Module):
    """Flatten spatial, project to latent mean and log_var; reparameterize."""

    def __init__(self, in_channels: int, latent_dim: int):
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.fc_mu = nn.Linear(in_channels, latent_dim)
        self.fc_logvar = nn.Linear(in_channels, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, C, h, w)
        b, c, h, w = x.shape
        x = x.view(b, -1)
        mu = self.fc_mu(x)
        log_var = self.fc_logvar(x)
        # Clamp to avoid exp(log_var) overflow and NaN in KLD / reparameterization
        log_var = torch.clamp(log_var, -20.0, 20.0)
        z = self.reparameterize(mu, log_var)
        return z, mu, log_var

    @staticmethod
    def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std, device=mu.device)
        return mu + eps * std


class UNetDecoder(nn.Module):
    """
    Decoder: from latent vector reshape and upsample with skip connections.
    Target output size is encoder input size (e.g. 256x256).
    """

    def __init__(
        self,
        latent_dim: int,
        encoder_channels: tuple[int, ...] = (2048, 1024, 512, 256),
        base_size: int = 8,
        out_size: tuple[int, int] = (256, 256),
        out_channels: int = 1,
    ):
        super().__init__()
        self.base_size = base_size
        self.out_size = out_size
        # Project latent back to spatial (B, latent_dim) -> (B, 2048, 8, 8)
        self.fc_decode = nn.Linear(latent_dim, encoder_channels[0] * base_size * base_size)
        self.ch0 = encoder_channels[0]

        # Up path: 8->16->32->64->128->256
        # skip4 2048 @ 8x8, skip3 1024 @ 16x16, skip2 512 @ 32x32, skip1 256 @ 64x64
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(encoder_channels[0] * 2, 1024, 4, stride=2, padding=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(1024 * 2, 512, 4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(512 * 2, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(256 * 2, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.up5 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.final = nn.Conv2d(64, out_channels, 1)

    def forward(
        self,
        z: torch.Tensor,
        skip1: torch.Tensor,
        skip2: torch.Tensor,
        skip3: torch.Tensor,
        skip4: torch.Tensor,
    ) -> torch.Tensor:
        b = z.size(0)
        x = self.fc_decode(z)
        x = x.view(b, self.ch0, self.base_size, self.base_size)

        x = torch.cat([x, skip4], dim=1)
        x = self.up1(x)   # 16
        x = torch.cat([x, skip3], dim=1)
        x = self.up2(x)   # 32
        x = torch.cat([x, skip2], dim=1)
        x = self.up3(x)   # 64
        x = torch.cat([x, skip1], dim=1)
        x = self.up4(x)   # 128
        x = self.up5(x)   # 256
        x = self.final(x)
        if x.shape[2:] != self.out_size:
            x = nn.functional.interpolate(x, size=self.out_size, mode="bilinear", align_corners=False)
        return x


class GPRResNetVAE(nn.Module):
    """
    Full model: ResNet50 encoder -> VAE bottleneck -> UNet decoder -> sigmoid.
    Input: (B, 1, H, W). Output: (B, 1, H, W) in [0, 1].
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        latent_dim: int = 512,
        encoder_pretrained: bool = True,
        image_size: tuple[int, int] = (256, 256),
    ):
        super().__init__()
        self.encoder = ResNet50Encoder(in_channels=in_channels, pretrained=encoder_pretrained)
        # ResNet50 layer4 output: 2048 ch, spatial 1/32 of input
        h, w = image_size[0] // 32, image_size[1] // 32
        bottleneck_dim = 2048 * h * w
        self.bottleneck = VAEBottleneck(bottleneck_dim, latent_dim)
        self.decoder = UNetDecoder(
            latent_dim=latent_dim,
            encoder_channels=(2048, 1024, 512, 256),
            base_size=h,
            out_size=image_size,
            out_channels=out_channels,
        )
        self.image_size = image_size

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s4, s1, s2, s3 = self.encoder(x)
        z, mu, log_var = self.bottleneck(s4)
        out = self.decoder(z, s1, s2, s3, s4)
        return torch.sigmoid(out), mu, log_var

    def decode_only(self, z: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor, s4: torch.Tensor) -> torch.Tensor:
        """For inference when latent is given (no sampling)."""
        return torch.sigmoid(self.decoder(z, s1, s2, s3, s4))


class GPRResNetSplit(nn.Module):
    """
    Split deep learning: one encoder, two branches.
    - Target branch: VAE bottleneck + UNet decoder -> target map (sigmoid), compared to labels.
    - Background branch: deterministic bottleneck + UNet decoder -> background/residual map (sigmoid).
    Forward returns (target_out, background_out, mu, log_var) for loss and logging.
    """

    def __init__(
        self,
        in_channels: int = 1,
        latent_dim: int = 512,
        encoder_pretrained: bool = True,
        image_size: tuple[int, int] = (256, 256),
    ):
        super().__init__()
        self.encoder = ResNet50Encoder(in_channels=in_channels, pretrained=encoder_pretrained)
        h, w = image_size[0] // 32, image_size[1] // 32
        bottleneck_dim = 2048 * h * w

        # Target branch: VAE + decoder
        self.target_bottleneck = VAEBottleneck(bottleneck_dim, latent_dim)
        self.target_decoder = UNetDecoder(
            latent_dim=latent_dim,
            encoder_channels=(2048, 1024, 512, 256),
            base_size=h,
            out_size=image_size,
            out_channels=1,
        )

        # Background branch: deterministic projection (no VAE) + decoder
        self.bg_fc = nn.Linear(bottleneck_dim, latent_dim)
        self.bg_decoder = UNetDecoder(
            latent_dim=latent_dim,
            encoder_channels=(2048, 1024, 512, 256),
            base_size=h,
            out_size=image_size,
            out_channels=1,
        )

        self.image_size = image_size

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s4, s1, s2, s3 = self.encoder(x)
        # Target branch
        z_t, mu, log_var = self.target_bottleneck(s4)
        target_out = torch.sigmoid(self.target_decoder(z_t, s1, s2, s3, s4))
        # Background branch (deterministic)
        b, c, h, w = s4.shape
        z_bg = self.bg_fc(s4.view(b, -1))
        background_out = torch.sigmoid(self.bg_decoder(z_bg, s1, s2, s3, s4))
        return target_out, background_out, mu, log_var
