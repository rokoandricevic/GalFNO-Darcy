"""Fourier and wavelet layers from Hrvoje Gotovac's fine-kernel trainer.

The Fourier and db4 kernels use the original x,y layout inside each block.
"""
import numpy as np
import torch
import torch.nn as nn
import pywt

MODES_X, MODES_Y = 16, 8
COARSE = (16, 8)


class Spectral(nn.Module):
    def __init__(self, width, mx, my):
        super().__init__()
        scale = 1.0 / (width * width)
        self.w1 = nn.Parameter(scale * torch.randn(width, width, mx, my, 2))
        self.w2 = nn.Parameter(scale * torch.randn(width, width, mx, my, 2))
        eye = torch.eye(width)
        self.skip = nn.Parameter(0.5 * eye + 0.02 * torch.randn(width, width))

    def forward(self, v):
        b, c, x, y = v.shape
        spec = torch.fft.rfft2(v, dim=(-2, -1))
        out = torch.zeros(b, self.w1.shape[0], x, y // 2 + 1, dtype=torch.cfloat, device=v.device)
        mx, my = self.w1.shape[2], self.w1.shape[3]
        c1 = torch.view_as_complex(self.w1)
        c2 = torch.view_as_complex(self.w2)
        out[:, :, :mx, :my] = torch.einsum("bixy,oixy->boxy", spec[:, :, :mx, :my], c1)
        out[:, :, -mx:, :my] = torch.einsum("bixy,oixy->boxy", spec[:, :, -mx:, :my], c2)
        back = torch.fft.irfft2(out, s=(x, y), dim=(-2, -1))
        return back + torch.einsum("bixy,oi->boxy", v, self.skip)



@torch.inference_mode(False)
def _wavelet_bank(sizes=(16, 32, 64, 128)):
    wavelet = pywt.Wavelet("db4")
    bank = {}
    for n in sizes:
        lo = np.zeros((n // 2, n))
        hi = np.zeros((n // 2, n))
        sa = np.zeros((n, n // 2))
        sd = np.zeros((n, n // 2))
        for i in range(n):
            impulse = np.zeros(n)
            impulse[i] = 1.0
            approx, detail = pywt.dwt(impulse, wavelet, mode="periodization")
            lo[:, i] = approx
            hi[:, i] = detail
        zeros = np.zeros(n // 2)
        for i in range(n // 2):
            approx = np.zeros(n // 2)
            approx[i] = 1.0
            sa[:, i] = pywt.idwt(approx, zeros, wavelet, mode="periodization")
            detail = np.zeros(n // 2)
            detail[i] = 1.0
            sd[:, i] = pywt.idwt(zeros, detail, wavelet, mode="periodization")
        bank[n] = tuple(torch.tensor(m, dtype=torch.float32, device="cpu") for m in (lo, hi, sa, sd))
    return bank


BANK = _wavelet_bank()
_DEVICE_BANK = {}


def _mats(n, device):
    key = (n, device)
    mats = _DEVICE_BANK.get(key)
    if mats is None:
        # The trainer may run an inference pass before the first backward
        # pass. Cache ordinary tensors so autograd can save them later.
        with torch.inference_mode(False), torch.no_grad():
            mats = tuple(m.to(device=device, copy=True) for m in BANK[n])
        _DEVICE_BANK[key] = mats
    return mats


def _along_w(v, mat):
    return torch.einsum("ow,bchw->bcho", mat, v)


def _along_h(v, mat):
    return torch.einsum("oh,bchw->bcow", mat, v)


def dwt2(x):
    h, w = x.shape[-2], x.shape[-1]
    lo_h, hi_h, _, _ = _mats(h, x.device)
    lo_w, hi_w, _, _ = _mats(w, x.device)
    xl = _along_w(x, lo_w)
    xh = _along_w(x, hi_w)
    return (
        _along_h(xl, lo_h),
        _along_h(xl, hi_h),
        _along_h(xh, lo_h),
        _along_h(xh, hi_h),
    )


def idwt2(ll, lh, hl, hh):
    h = ll.shape[-2] * 2
    w = ll.shape[-1] * 2
    _, _, sa_h, sd_h = _mats(h, ll.device)
    _, _, sa_w, sd_w = _mats(w, ll.device)
    xl = _along_h(ll, sa_h) + _along_h(lh, sd_h)
    xh = _along_h(hl, sa_h) + _along_h(hh, sd_h)
    return _along_w(xl, sa_w) + _along_w(xh, sd_w)


def wavedec_to(x):
    details = []
    cur = x
    while cur.shape[-2:] != COARSE:
        ll, lh, hl, hh = dwt2(cur)
        details.append((lh, hl, hh))
        cur = ll
        if len(details) > 4:
            raise RuntimeError(f"wavelet depth exceeded for {tuple(x.shape[-2:])}")
    return cur, details


def waverec(ll, details):
    cur = ll
    for lh, hl, hh in reversed(details):
        cur = idwt2(cur, lh, hl, hh)
    return cur


class FineSpectral(torch.nn.Module):
    """Fourier 16x8 path plus a 3x3 kernel on every db4 detail band."""

    def __init__(self, width):
        super().__init__()
        self.spectral = Spectral(width, MODES_X, MODES_Y)
        self.fine = torch.nn.ModuleList(
            torch.nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False)
            for _ in range(9)
        )
        for conv in self.fine:
            torch.nn.init.zeros_(conv.weight)

    def forward(self, v):
        coarse = self.spectral(v)
        ll, details = wavedec_to(v)
        mixed = []
        slot = 0
        for lh, hl, hh in details:
            mixed.append((self.fine[slot](lh), self.fine[slot + 1](hl), self.fine[slot + 2](hh)))
            slot += 3
        return coarse + waverec(torch.zeros_like(ll), mixed)


