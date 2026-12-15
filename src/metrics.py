"""Test-time quality metrics (moved verbatim from test.py)."""
from typing import Any, Dict

import numpy as np
import torch
from torch import nn
from pytorch_msssim import ms_ssim


def psnr(a, b):
    mse_loss = nn.MSELoss()
    mse = mse_loss(a, b).item()
    # psnr = 10 * torch.log10(1 / mse)
    psnr = 10*np.log10(1/mse)

    return mse, psnr

def sqnr(target, pred, neighborhood_size=5):
    device = torch.device("cpu")
    target = target.to(device)
    pred = pred.to(device)
    signal_power = torch.nn.functional.conv2d((target**2), 
                                              torch.ones(1, 1, neighborhood_size, neighborhood_size))
    noise = target - pred
    noise_power = torch.nn.functional.conv2d((noise**2), 
                                             torch.ones(1, 1, neighborhood_size, neighborhood_size))
    sqnr = torch.mean(10*torch.log10((signal_power+1e-10)/(noise_power+1e-10)))
    
    return sqnr

def phase_error(phase1, phase2):
    return torch.mean(torch.abs(phase1 - phase2))

def compute_metrics(
        x: torch.Tensor,
        x_hat: torch.Tensor,
        min_val: float,
        max_val: float,
        arch: str,
    ) -> Dict[str, Any]:

    metrics: Dict[str, Any] = {}

    if arch == "AHT":
        x = x[:, :2, :, :]
        x_hat = x_hat[:, :2, :, :]

    ### I/Q Error
    # (0, 1)
    orig_iq = x
    rec_iq = torch.clamp(x_hat, 0, 1)
    _, metrics["psnr_iq"] = psnr(orig_iq, rec_iq)
    metrics["msssim_iq"] = ms_ssim(rec_iq, orig_iq, data_range=1.0).item()

    ### Amp Error
    # (0, 1) -> (-5000, 5000)
    orig_denorm = (x * (max_val - min_val)) + min_val
    rec_denorm = (x_hat * (max_val - min_val)) + min_val
    amp_max_val = torch.sqrt(torch.tensor(max_val ** 2 + min_val ** 2))

    # I/Q -> Amplitude: (0, 1)
    orig_amp = torch.sqrt(torch.sum(orig_denorm ** 2, dim=1, keepdim=True))/amp_max_val
    rec_amp = torch.sqrt(torch.sum(rec_denorm ** 2, dim=1, keepdim=True))/amp_max_val
    rec_amp = torch.clamp(rec_amp, 0, 1)

    _, metrics["psnr_amp"] = psnr(orig_amp, rec_amp)
    metrics["sqnr_amp"] = sqnr(orig_amp, rec_amp).item()
    metrics["msssim_amp"] = ms_ssim(rec_amp, orig_amp, data_range=1.0).item()

    ### Phase Error
    # I/Q -> Phase: (-pi, pi)
    orig_phase = torch.atan2(orig_denorm[0, 1, :, :], orig_denorm[0, 0, :, :])
    rec_phase = torch.atan2(rec_denorm[0, 1, :, :], rec_denorm[0, 0, :, :])
    metrics["mae_phase"] = phase_error(orig_phase, rec_phase).item()

    ### NRCS Error
    metrics["mse_nrcs"], _ = psnr(orig_amp**2, rec_amp**2)

    return metrics
