"""PLAID: Patch Gaussian Latent Discriminant modeling.

For one identity, PLAID fits a Gaussian to the genuine and to the forgery
patch embeddings at every spatial position, derives a regularized LDA
hyperplane per position, and scores a query image by averaging the
per-patch forgery probabilities.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from .backbones import build_backbone


def embedding_concat(x, y):
    """Concatenate a coarse map ``y`` onto a finer map ``x`` (as in PaDiM)."""
    b, c1, h1, w1 = x.shape
    _, c2, h2, w2 = y.shape
    s = h1 // h2
    x = F.unfold(x, kernel_size=s, stride=s).view(b, c1, -1, h2, w2)
    z = torch.cat([x, y.unsqueeze(2).expand(-1, -1, x.size(2), -1, -1)], dim=1)
    z = z.view(b, -1, h2 * w2)
    return F.fold(z, kernel_size=s, output_size=(h1, w1), stride=s)


def to_gray(images):
    """RGB -> 3-channel grayscale (ITU-R 601 weights)."""
    r, g, b = images[:, 0:1], images[:, 1:2], images[:, 2:3]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return gray.repeat(1, 3, 1, 1)


class PLAID:
    def __init__(self, backbone="resnet18", device=None, cov_eps=0.01, lda_lambda=1e-5,
                 smooth_sigma=4.0, batch_size=32, block_size=None, pretrained=True):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.backbone_name = backbone
        self.backbone = build_backbone(backbone, pretrained).to(self.device)
        self.stride = self.backbone.channel_stride
        self.cov_eps = cov_eps
        self.lda_lambda = lda_lambda
        self.smooth_sigma = smooth_sigma
        self.batch_size = batch_size
        self.block_size = block_size
        self.w = None  # [N, C] one hyperplane per patch position
        self.b = None  # [N]
        self.hw = None

    # ------------------------------------------------------------------ features
    @torch.no_grad()
    def embed(self, images):
        """Images [B, 3, H, W] in [0, 1] -> patch embeddings [B, C, h, w]."""
        out = []
        for i in range(0, len(images), self.batch_size):
            feats = self.backbone(images[i:i + self.batch_size].to(self.device))
            feats = [f[:, ::self.stride] for f in feats]
            emb = feats[0]
            for f in feats[1:]:
                emb = embedding_concat(emb, f)
            out.append(emb)
        return torch.cat(out)

    def _support_embeddings(self, images):
        # each support image is used together with its grayscale copy
        images = torch.cat([images, to_gray(images)])
        emb = self.embed(images)
        b, c, h, w = emb.shape
        return emb.view(b, c, h * w).permute(2, 0, 1), (h, w)  # [N, B, C]

    # ------------------------------------------------------------------ modeling
    @torch.no_grad()
    def fit(self, genuine, forgery):
        """Fit the per-patch hyperplanes from genuine and forgery support images."""
        xg, hw = self._support_embeddings(genuine)
        xf, _ = self._support_embeddings(forgery)
        n, _, c = xg.shape
        eye = torch.eye(c, device=self.device)
        # patches processed per block; keeps a [P, C, C] block around 0.8 GB
        block = self.block_size or max(1, int(2e8 // (c * c)))
        w_all, b_all = [], []
        for s in range(0, n, block):
            g, f = xg[s:s + block], xf[s:s + block]
            mu_g, mu_f = g.mean(1), f.mean(1)                      # [P, C]
            cov_g = self._cov(g, mu_g) + self.cov_eps * eye        # [P, C, C]
            cov_f = self._cov(f, mu_f) + self.cov_eps * eye
            s_w = (cov_g + cov_f) / 2                              # within-class scatter
            s_w = (1 - self.lda_lambda) * s_w + self.lda_lambda * eye
            s_inv = torch.linalg.inv(s_w)
            w = torch.einsum("pcd,pd->pc", s_inv, mu_g - mu_f)
            b = -0.5 * torch.einsum("pc,pc->p", mu_g, torch.einsum("pcd,pd->pc", s_inv, mu_g)) \
                + 0.5 * torch.einsum("pc,pc->p", mu_f, torch.einsum("pcd,pd->pc", s_inv, mu_f))
            w_all.append(w)
            b_all.append(b)
        self.w, self.b, self.hw = torch.cat(w_all), torch.cat(b_all), hw
        return self

    @staticmethod
    def _cov(x, mu):
        xc = x - mu.unsqueeze(1)                                   # [P, B, C]
        return torch.einsum("pbc,pbd->pcd", xc, xc) / (x.shape[1] - 1)

    # ------------------------------------------------------------------ scoring
    @torch.no_grad()
    def score_maps(self, images):
        """Per-pixel forgery probability maps [B, H, W] (numpy)."""
        emb = self.embed(images)
        b, c, h, w = emb.shape
        x = emb.view(b, c, h * w).permute(0, 2, 1)                 # [B, N, C]
        g = torch.einsum("bnc,nc->bn", x, self.w) + self.b
        prob = 1 - torch.sigmoid(g)                                # forgery probability
        maps = F.interpolate(prob.view(b, 1, h, w), size=images.shape[-2:],
                             mode="bilinear", align_corners=False)
        maps = maps[:, 0].cpu().numpy()
        if self.smooth_sigma > 0:
            maps = np.stack([gaussian_filter(m, sigma=self.smooth_sigma) for m in maps])
        return maps

    # ------------------------------------------------------------------ io
    def state_dict(self):
        return {"backbone": self.backbone_name, "w": self.w.cpu(), "b": self.b.cpu(), "hw": self.hw}

    def load_state_dict(self, state):
        assert state["backbone"] == self.backbone_name, "backbone mismatch"
        self.w, self.b, self.hw = state["w"].to(self.device), state["b"].to(self.device), state["hw"]
        return self


def aggregate(maps, strategy="mean"):
    """Image-level scores from score maps of one identity's test images.

    Maps are min-max normalised jointly over all test images first.
    """
    maps = (maps - maps.min()) / (maps.max() - maps.min())
    flat = maps.reshape(len(maps), -1)
    if strategy == "mean":
        return flat.mean(1)
    if strategy == "max":
        return flat.max(1)
    if strategy == "topk":
        return np.sort(flat, axis=1)[:, -5:].mean(1)
    if strategy == "voting":
        return (flat > 0.5).mean(1)
    raise ValueError(strategy)
