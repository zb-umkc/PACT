"""Rate-distortion training loss (moved verbatim from train.py)."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim


class LocalLogMSELoss(nn.Module):
    def __init__(self, kernel_size=5, eps=1e-8):
        super().__init__()
        self.kernel_size = kernel_size
        self.eps = eps

    def forward(self, pred, target):
        sq_error = (target - pred) ** 2

        local_mse = F.avg_pool2d(
            sq_error,
            kernel_size=self.kernel_size,
            stride=1,
            padding=0   # <-- no padding
        )

        return torch.log(local_mse + self.eps).mean()
    

class RateDistortionLoss(nn.Module):
    """Custom rate distortion loss with a Lagrangian parameter."""

    def __init__(self, lmbda=1e-2, iq_loss="mse", alpha=1.0, gamma=1.0, kernel_size=5, eps=1e-8, min_val=-5000.0, max_val=5000.0):
        super().__init__()
        self.iq_loss = iq_loss
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.lmbda = lmbda
        self.ea_weights = torch.tensor([0.0, 0.1, 0.3, 0.5])
        self.gamma = gamma   # EA strength factor (paper uses gamma≈1)
        self.alpha = alpha
        self.kernel_size = kernel_size
        self.eps = eps
        self.min_val = min_val
        self.max_val = max_val

        print(f"Loss Min/Max: {self.min_val}/{self.max_val}")

    def convert_to_amp(self, output_iq, target_iq, min_val, max_val):
        output_iq = torch.clamp(output_iq, 0, 1)

        # (0, 1) -> (min_val, max_val)
        target_denorm = (target_iq * (max_val - min_val)) + min_val
        output_denorm = (output_iq * (max_val - min_val)) + min_val
        amp_max_val = torch.sqrt(torch.tensor(max_val ** 2 + (min_val) ** 2))

        # I/Q -> Amplitude: (0, 1)
        target_amp = torch.sqrt(torch.sum(target_denorm ** 2, dim=1, keepdim=True))/amp_max_val
        output_amp = torch.sqrt(torch.sum(output_denorm ** 2, dim=1, keepdim=True))/amp_max_val
        output_amp = torch.clamp(output_amp, 0, 1)

        return output_amp, target_amp

    def forward(self, output, target):

        N, C, H, W = target.size()
        out = {}
        num_pixels = N * H * W

        if C > 2:
            target = target[:, :2, :, :]
            output["x_hat"] = output["x_hat"][:, :2, :, :]

        out["bpp_loss"] = sum(
            (torch.log(likelihoods).sum() / (-math.log(2) * num_pixels))
            for likelihoods in output["likelihoods"].values()
        )
        out['y_bpp'] = torch.log(output['likelihoods']['y']).sum() / (-math.log(2) * num_pixels)
        out['z_bpp'] = torch.log(output['likelihoods']['z']).sum() / (-math.log(2) * num_pixels)

        # Calculate the EA Loss
        ea_loss = 0.0
        for w, ea in zip(self.ea_weights.to(target.device), output["ea_groups"]):
            ea_loss += w * ea
            
        out["ea_loss"] = ea_loss
        out["mse_loss"] = self.mse(output["x_hat"], target)
        out["psnr"] = 10 * (torch.log(1 * 1 / out["mse_loss"]) / np.log(10))
        out["l1_loss"] = self.l1(output["x_hat"], target)
        # _msssim = ms_ssim(output["x_hat"], target, data_range=1.0).item()
        # out["msssim_loss"] = 1 - _msssim
        _ssim = ssim(output["x_hat"], target, data_range=1.0, nonnegative_ssim=True).item()
        out["ssim_loss"] = 1 - _ssim

        # Calculate the Amp Loss (based on SQNR)
        output_amp, target_amp = self.convert_to_amp(output["x_hat"], target, self.min_val, self.max_val)
        sq_error = (target_amp - output_amp) ** 2
        local_mse = F.avg_pool2d(
            sq_error,
            kernel_size=self.kernel_size,
            stride=1
        )
        out["amp_loss"] = torch.log(local_mse + self.eps).mean()

        if self.iq_loss == "mse":
            out["iq_loss"] = out["mse_loss"]

        elif self.iq_loss == "l1_ssim":
            out["iq_loss"] = (out["l1_loss"] + out["ssim_loss"]) / 2
            
        out["distortion_loss"] = (self.alpha * 255**2 * out["iq_loss"]) + ((1 - self.alpha) * out["amp_loss"])
        out["loss"] = self.lmbda * out["distortion_loss"] + out["bpp_loss"] + self.gamma * ea_loss

        return out
