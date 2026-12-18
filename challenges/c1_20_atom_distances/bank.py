"""New images from multislice cells, made with the recipe written in the organisers' files: rotation, 2 % scale and shear, blur 0.2-0.6 A, line jitter up to
half a pixel, dose 1e4-1e5 electrons per square Angstrom, read noise and line offsets as a share of the mean, every tenth image free of noise."""
import numpy as np, torch
PXA = .099172


class Bank:
    """cells: list of dicts with a (thickness, x, y), cell (Lx, Ly), p (columns, 2) in Angstrom, site, layer."""
    def __init__(self, cells, D, seed=0, gmax=2.05):
        self.D, self.g = D, torch.Generator(D).manual_seed(seed); F, G, P, K, Y = [], [], [], [], []
        for c in cells:
            T, nx, ny = c["a"].shape; Lx, Ly = c["cell"][:2]; f = np.fft.fft2(c["a"]) / nx / ny; H, V = np.meshgrid(np.fft.fftfreq(nx, 1 / nx), np.fft.fftfreq(ny, 1 / ny), indexing="ij"); g = np.stack([H / Lx, V / Ly], -1); o = (g ** 2).sum(-1) < gmax ** 2; F.append(f[:, o]); G.append(g[o])
            q = [c["p"] + [i * Lx, j * Ly] for i in range(-2, 4) for j in range(-2, 3)]; P.append(np.concatenate(q)); K.append(np.tile(c["site"], len(q))); Y.append(np.tile(c["layer"], len(q)))
        n, m = max(len(g) for g in G), max(len(p) for p in P); self.len, self.T = len(cells), F[0].shape[0]; t = lambda v, d: torch.tensor(np.stack(v), dtype=d, device=D)
        self.F = t([np.pad(f, ((0, 0), (0, n - f.shape[1]))) for f in F], torch.complex64); self.G = t([np.pad(g, ((0, n - len(g)), (0, 0))) for g in G], torch.float32); self.P = t([np.pad(p, ((0, m - len(p)), (0, 0)), constant_values=1e4) for p in P], torch.float32)
        self.K = t([np.pad(k, (0, m - len(k))) for k in K], torch.long); self.Y = t([np.pad(k, (0, m - len(k))) for k in Y], torch.long); self.L = t([np.array(c["cell"][:2]) for c in cells], torch.float32)

    @torch.no_grad()
    def __call__(self, b, n=256, idx=None):
        """Normalised-free image (b,1,n,n), columns in pixels (b,m,2), site, inside, record of what was drawn."""
        D = self.D; R = lambda *s: torch.rand(*s, device=D, generator=self.g); N = lambda *s: torch.randn(*s, device=D, generator=self.g); j = torch.randint(self.len, (b,), device=D, generator=self.g) if idx is None else idx; z = torch.randint(self.T, (b,), device=D, generator=self.g)
        th = (R(b) - .5) * np.pi; c, s = th.cos(), th.sin(); e = (R(b) - .5) * .04; sh = (R(b) - .5) * .04; o = torch.ones_like(e); S = torch.stack([torch.stack([1 + e / 2, sh], 1), torch.stack([0 * o, 1 - e / 2], 1)], 1); f = torch.where(R(b) < .5, -1., 1.)
        M = torch.stack([torch.stack([c, -s], 1), torch.stack([s, c], 1)], 1) @ S @ torch.diag_embed(torch.stack([f, o], 1)) / PXA; x0 = R(b, 2) * self.L[j] + self.L[j] * .0                                  # M: Angstrom -> pixels; x0: crystal point in the middle of the image
        p = torch.einsum("bij,bmj->bmi", M, self.P[j] - x0[:, None]) + (n - 1) / 2; real = self.P[j][..., 0] < 9e3; G = self.G[j]; q = torch.einsum("bgi,bij->bgj", G, torch.linalg.inv(M)); sig = .2 + .4 * R(b)
        w = self.F[j, z] * torch.exp(-2 * np.pi ** 2 * sig[:, None] ** 2 * (G ** 2).sum(-1)) * torch.exp(2j * np.pi * ((G * x0[:, None]).sum(-1) - q.sum(-1) * (n - 1) / 2)); a = torch.arange(n, device=D); jit = R(b) * .5; dx = N(b, n) * jit[:, None]
        U = torch.exp(2j * np.pi * q[..., 0, None] * a); V = torch.exp(2j * np.pi * (q[..., 1, None] * a - q[..., 0, None] * dx[:, None])); I = torch.einsum("bgy,bgx->byx", w[..., None] * V, U).real
        clean = R(b) < .1; Ne = 10 ** (4 + R(b)) * PXA ** 2; mean = I.mean((1, 2), keepdim=True); I2 = torch.poisson((I.clamp(min=0) * Ne[:, None, None]), generator=self.g) / Ne[:, None, None] + mean * (.05 * R(b, 1, 1) * N(b, n, n) + .03 * R(b, 1, 1) * N(b, n, 1)); I = torch.where(clean[:, None, None], I, I2)
        inside = real & (p > -.5).all(2) & (p < n - .5).all(2); return I[:, None], p, self.K[j], inside, dict(cell=j, thick=z, blur=sig, jitter=jit, dose=Ne, clean=clean, layer=self.Y[j])


def norm(I): return (I - I.mean((2, 3), keepdim=True)) / I.std((2, 3), keepdim=True)


def percent(I):
    """The organisers' scale: 1st percentile to 0, 99th to 1."""
    b = len(I); q = torch.quantile(I.reshape(b, -1), torch.tensor([.01, .99], device=I.device), dim=1); return (I - q[0].view(b, 1, 1, 1)) / (q[1] - q[0]).view(b, 1, 1, 1)
