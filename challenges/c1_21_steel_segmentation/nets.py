import torch, torch.nn as nn
import segmentation_models_pytorch as smp


class Block(nn.Sequential):
    def __init__(self, a, b):
        layers = []
        for i in (a, b):
            layers += [nn.Conv2d(i, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
        super().__init__(*layers)


class PlainUNet(nn.Module):
    """The classical U-Net: 5 levels, 32 to 512 channels, random start."""
    def __init__(self, w=32, depth=5):
        super().__init__()
        c = [w * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList(Block(a, b) for a, b in zip([1] + c[:-1], c))
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, 2) for a, b in zip(c[:-1], c[1:]))
        self.dec = nn.ModuleList(Block(2 * a, a) for a in c[:-1])
        self.head = nn.Conv2d(w, 2, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else nn.functional.max_pool2d(x, 2))
            skips.append(x)
        for i in reversed(range(len(self.up))):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.head(x)


def build(cfg):
    if cfg["model"] == "plain":
        return PlainUNet()
    weights = cfg["weights"]
    net = getattr(smp, cfg["model"])(cfg["encoder"], encoder_weights=None, in_channels=3, classes=2)
    if weights == "imagenet":
        net.encoder.load_state_dict(getattr(smp, cfg["model"])(cfg["encoder"], encoder_weights="imagenet", in_channels=3, classes=2).encoder.state_dict())
    elif weights == "micronet":  # ImageNet, then MicroNet (Stuckner et al. 2022)
        file = f"{cfg['encoder']}_imagenet-micronet_weights.pth"
        url = f"https://huggingface.co/jstuckner/microscopy-{cfg['encoder'].replace('_', '-')}-imagenet-micronet/resolve/main/{file}"
        net.encoder.load_state_dict(torch.hub.load_state_dict_from_url(url, map_location="cpu", file_name=file, weights_only=True))
    return ThreeChannels(net)


class ThreeChannels(nn.Module):
    """Grey image to the three input channels that the pretrained encoders expect."""
    def __init__(self, net):
        super().__init__()
        self.encoder, self.decoder, self.segmentation_head = net.encoder, net.decoder, net.segmentation_head

    def forward(self, x):
        f = self.encoder(x.expand(-1, 3, -1, -1))
        return self.segmentation_head(self.decoder(f))
