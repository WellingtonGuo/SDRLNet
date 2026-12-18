import torch
import torch.nn.functional as F


def metrics(sr, gt):
    """Full-image PSNR, band-averaged SSIM and valid-pixel SAM in degrees."""
    psnr = -10 * F.mse_loss(sr, gt).log10()
    coords = torch.arange(-5, 6, device=sr.device, dtype=sr.dtype)
    g = torch.softmax(-coords.square() / (2 * 1.5**2), 0)
    kernel = torch.outer(g, g).expand(sr.shape[0], 1, 11, 11)

    def smooth(x):
        return F.conv2d(F.pad(x[None], (5,) * 4, mode="replicate"), kernel, groups=x.size(0))[0]

    a, b = smooth(sr), smooth(gt)
    cov = smooth(sr * gt) - a * b
    variance = smooth(sr.square() + gt.square()) - a.square() - b.square()
    ssim = (
        (2 * a * b + 0.01**2)
        * (2 * cov + 0.03**2)
        / ((a.square() + b.square() + 0.01**2) * (variance + 0.03**2))
    )
    norms = sr.norm(dim=0) * gt.norm(dim=0)
    valid = norms > 1e-10
    cos = (sr * gt).sum(0)[valid] / norms[valid]
    sam = cos.clamp(-1, 1).acos().rad2deg().mean()
    return torch.stack((psnr, ssim.mean(), sam))
