import os
import sys
import math
import glob
import time
import torch
import argparse
import csv
import numpy as np
from tqdm import tqdm
from PIL import Image
from typing import Dict, Any
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.transforms import ToTensor
from pytorch_msssim import ms_ssim
import matplotlib.pyplot as plt
from datetime import date
from deepspeed.profiling.flops_profiler import get_model_profile
from deepspeed.accelerator import get_accelerator
from thop import profile
from ptflops import get_model_complexity_info
from skimage.exposure import match_histograms, adjust_gamma

from src import paths
from src.data import crop, dataset_range, load_image, load_image_nitf, pad
from src.metrics import compute_metrics, phase_error, psnr, sqnr
from src.models import factory
from src.models.factory import ARCHITECTURES, get_model_class, get_model_module
from src.utils.meters import AverageMeter

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def sandia2nga_transform(I, Q, nga_reference, use_gamma=False, plot_hist=False):
    """Forward transform: Sandia I/Q -> NGA-domain I/Q"""
    # orig_amp = np.sqrt(I**2 + Q**2).numpy()

    if use_gamma:
        # adjust_gamma expects [0, 1] input
        amp_norm = orig_amp / (orig_amp.max() + 1e-8)
        matched_amp_norm = adjust_gamma(amp_norm, gamma=0.5)  # tune this
        matched_amp = matched_amp_norm * nga_reference.max()
    else:
        # matched_flat = match_histograms(orig_amp.flatten(), nga_reference)
        # matched_amp = matched_flat.reshape(orig_amp.shape)
        I_matched_flat = match_histograms(I.flatten(), nga_reference[0])
        matched_I = I_matched_flat.reshape(I.shape)
        Q_matched_flat = match_histograms(Q.flatten(), nga_reference[1])
        matched_Q = Q_matched_flat.reshape(Q.shape)

    if plot_hist:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].hist(orig_amp.flatten(), bins=100, alpha=0.5)
        axes[0].set_title("Original Amplitude")
        axes[1].hist(nga_reference.flatten(), bins=100, alpha=0.5)
        axes[1].set_title("NGA Reference Amplitude")
        axes[2].hist(matched_amp.flatten(), bins=100, alpha=0.5)
        axes[2].set_title("Matched Amplitude")
        plt.tight_layout()
        plt.savefig(paths.PLOTS_DIR / "amp_hist_matching.png")

    # Preserve phase, apply new amplitude
    # safe_amp = np.where(orig_amp > 1e-8, orig_amp, 1.0)
    # scale = np.where(orig_amp > 1e-8, matched_amp / safe_amp, 0.0)
    safe_I = np.where(I > 1e-8, I, 1.0)
    scale_I = np.where(I > 1e-8, matched_I / safe_I, 0.0)
    safe_Q = np.where(Q > 1e-8, Q, 1.0)
    scale_Q = np.where(Q > 1e-8, matched_Q / safe_Q, 0.0)

    return I * scale_I, Q * scale_Q, I, Q, matched_I, matched_Q


def sandia2nga_inverse(recon_I, recon_Q, orig_amp):
    """Inverse transform: NGA-domain reconstruction -> Sandia domain"""
    recon_amp = np.sqrt(recon_I**2 + recon_Q**2)

    # Invert the amplitude mapping using original and matched as reference
    inverted_amp = match_histograms(recon_amp, orig_amp)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].hist(recon_amp.flatten(), bins=100, alpha=0.5)
    axes[0].set_title("Reconstructed Amplitude")
    axes[1].hist(orig_amp.flatten(), bins=100, alpha=0.5)
    axes[1].set_title("Original Amplitude (Ref)")
    axes[2].hist(inverted_amp.flatten(), bins=100, alpha=0.5)
    axes[2].set_title("Inverted Amplitude (Final)")
    plt.tight_layout()
    plt.savefig(paths.PLOTS_DIR / "amp_hist_matching_inv.png")

    safe_amp = np.where(recon_amp > 1e-8, recon_amp, 1.0)
    scale = np.where(recon_amp > 1e-8, inverted_amp / safe_amp, 0.0)
    
    return recon_I * scale, recon_Q * scale


def get_scale_table(min, max, levels):
    """Returns table of logarithmically scales."""
    return torch.exp(torch.linspace(math.log(min), math.log(max), levels))


def load_checkpoint_compatible(model, checkpoint_path, device):
    """Load checkpoint, handling DDP prefix mismatch."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract the model state dict
    state_dict = checkpoint if isinstance(checkpoint, dict) and "model" not in checkpoint else checkpoint.get("model", checkpoint)
    
    # Remove 'module.' prefix if present (DDP wrapping)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v  # strip 'module.'
        else:
            new_state_dict[k] = v
    
    model.load_state_dict(new_state_dict)
    return model


def run_timing_inference(args, model, images_list, device):
    if args.adapt:
        raise ValueError("Timing-only mode does not support --adapt")
    if args.timing_repeats < 1 or args.timing_warmup < 0:
        raise ValueError("Timing repeats must be positive and warm-up count non-negative")

    timing_rows = []
    encoding_samples = []
    decoding_samples = []

    for img_path in tqdm(sorted(images_list), desc="Timing inference"):
        if not img_path.endswith(".npy"):
            raise ValueError(f"Timing-only mode expects .npy inputs: {img_path}")
        x = load_image(
            img_path,
            min_val=args.min_val,
            max_val=args.max_val,
            arch=args.architecture,
        ).to(device)

        with torch.no_grad():
            for _ in range(args.timing_warmup):
                warmup = model.compress(x)
                model.decompress(warmup["strings"], warmup["shape"])
            torch.cuda.synchronize(device)

            for repetition in range(1, args.timing_repeats + 1):
                torch.cuda.synchronize(device)
                encode_start = time.perf_counter()
                encoded = model.compress(x)
                torch.cuda.synchronize(device)
                encode_seconds = time.perf_counter() - encode_start

                decode_start = time.perf_counter()
                model.decompress(encoded["strings"], encoded["shape"])
                torch.cuda.synchronize(device)
                decode_seconds = time.perf_counter() - decode_start

                encoding_samples.append(encode_seconds)
                decoding_samples.append(decode_seconds)
                timing_rows.append({
                    "row_type": "sample",
                    "image": os.path.basename(img_path),
                    "repetition": repetition,
                    "height": x.shape[2],
                    "width": x.shape[3],
                    "encoding_s": encode_seconds,
                    "decoding_s": decode_seconds,
                })

    output_path = args.timing_output
    run_id = time.strftime("%Y%m%dT%H%M%S")
    fieldnames = [
        "run_id", "architecture", "run_name", "dataset", "split", "row_type",
        "image", "repetition", "image_count", "repeats", "warmup",
        "height", "width", "encoding_s", "decoding_s",
        "encoding_std_s", "decoding_std_s",
    ]
    with open(output_path, "a", newline="") as timing_file:
        writer = csv.DictWriter(timing_file, fieldnames=fieldnames)
        if timing_file.tell() == 0:
            writer.writeheader()
        for row in timing_rows:
            writer.writerow({
                "run_id": run_id,
                "architecture": args.architecture,
                "run_name": args.run_name,
                "dataset": args.dataset,
                "split": args.split,
                "repeats": args.timing_repeats,
                "warmup": args.timing_warmup,
                **row,
            })
        writer.writerow({
            "run_id": run_id,
            "architecture": args.architecture,
            "run_name": args.run_name,
            "dataset": args.dataset,
            "split": args.split,
            "row_type": "average",
            "image_count": len(images_list),
            "repeats": args.timing_repeats,
            "warmup": args.timing_warmup,
            "encoding_s": float(np.mean(encoding_samples)),
            "decoding_s": float(np.mean(decoding_samples)),
            "encoding_std_s": float(np.std(encoding_samples)),
            "decoding_std_s": float(np.std(decoding_samples)),
        })

    print(f"Timing samples saved to {output_path}")
    print(f"Images: {len(images_list)} | Repeats/image: {args.timing_repeats} | Warm-ups/image: {args.timing_warmup}")
    print(f"Average encoding time: {np.mean(encoding_samples):.6f} s/image")
    print(f"Average decoding time: {np.mean(decoding_samples):.6f} s/image")
    print(f"Encoding standard deviation: {np.std(encoding_samples):.6f} s")
    print(f"Decoding standard deviation: {np.std(decoding_samples):.6f} s")


def build_model(args, M=None, N=None, dataset=None):
    return factory.build_model(
        args.architecture,
        dataset=dataset or args.dataset,
        groups=args.groups,
        latent_dct=args.latent_dct,
        latent_dct_grps=args.latent_dct_grps,
        M=M,
        N=N,
    )


# -------------------------------------------------------------
#  CALCULATING kMACs
# -------------------------------------------------------------
def report_component_profiles(args=None, show_layers=False):
    M,N = 320,192
    H,W = 256,256
    denom = H*W*1000.0

    if args.architecture in ("PACT", "PACT_EGH"):
        input_ch = 2
    else:
        input_ch = 3

    model = build_model(args, M=M, N=N).eval()

    x = torch.randn(1, input_ch, H, W)
    y = torch.randn(1, M, H//16, W//16)
    z = torch.randn(1, N, H//64, W//64)

    macs_ga, params_ga = profile(model.g_a, inputs=(x,), verbose=False)
    macs_gs, params_gs = profile(model.g_s, inputs=(y,), verbose=False)
    macs_ha, params_ha = profile(model.h_a, inputs=(y,), verbose=False)
    macs_hs, params_hs = profile(model.h_s, inputs=(z,), verbose=False)

    profiles = {
        "g_a": {
            "macs": macs_ga,
            "params": int(params_ga),
        },
        "g_s": {
            "macs": macs_gs,
            "params": int(params_gs),
        },
        "h_a": {
            "macs": macs_ha,
            "params": int(params_ha),
        },
        "h_s": {
            "macs": macs_hs,
            "params": int(params_hs),
        },
        "enc": {
            "macs": macs_ga + macs_ha,
            "params": int(params_ga + params_ha),
        },
        "dec": {
            "macs": macs_gs + macs_hs,
            "params": int(params_gs + params_hs),
        },
        "total": {
            "macs": macs_ga + macs_ha + macs_gs + macs_hs,
            "params": int(params_ga + params_ha + params_gs + params_hs),
        },
        "denom": denom,
    }

    if show_layers:
        _, _ = get_model_complexity_info(
            model, 
            (input_ch, H, W), 
            as_strings=True, 
            print_per_layer_stat=True,
        )
    
    print(
        f"\n--Total Params | kMAC/px: {profiles['total']['params']} | {profiles['total']['macs']/denom}"
        f"\n----Encoder: {profiles['enc']['params']} | {profiles['enc']['macs']/denom}"
        f"\n------g_a: {profiles['g_a']['params']} | {profiles['g_a']['macs']/denom}"
        f"\n------h_a: {profiles['h_a']['params']} | {profiles['h_a']['macs']/denom}"
        f"\n----Decoder: {profiles['dec']['params']} | {profiles['dec']['macs']/denom}"
        f"\n------g_s: {profiles['g_s']['params']} | {profiles['g_s']['macs']/denom}"
        f"\n------h_s: {profiles['h_s']['params']} | {profiles['h_s']['macs']/denom}"
    )

    return profiles


def report_deepspeed_profile(args=None, show_layers=False):
    M,N = 320,192
    H,W = 256,256
    denom = H*W*1000.0

    if args.architecture in ("PACT", "PACT_EGH"):
        model = build_model(args, M=M, N=N).eval()
        input_ch = 2
    else:
        model = build_model(args, M=M, N=N).eval()
        input_ch = 3

    x_shape = (1, input_ch, H, W)
    y_shape = (1, M, H//16, W//16)
    z_shape = (1, N, H//64, W//64)

    with get_accelerator().device(0):       
        _, macs_ga, params_ga = get_model_profile(model=model.g_a,
                                            input_shape=x_shape,
                                            print_profile=False,
                                            detailed=False,
                                            warm_up=10,
                                            as_string=False)
        
        _, macs_gs, params_gs = get_model_profile(model=model.g_s,
                                            input_shape=y_shape,
                                            print_profile=False,
                                            detailed=False,
                                            warm_up=10,
                                            as_string=False)
        
        _, macs_ha, params_ha = get_model_profile(model=model.h_a,
                                            input_shape=y_shape,
                                            print_profile=False,
                                            detailed=False,
                                            warm_up=10,
                                            as_string=False)
        
        _, macs_hs, params_hs = get_model_profile(model=model.h_s,
                                            input_shape=z_shape,
                                            print_profile=False,
                                            detailed=False,
                                            warm_up=10,
                                            as_string=False)

    profiles = {
        "g_a": {
            "macs": macs_ga,
            "params": int(params_ga),
        },
        "g_s": {
            "macs": macs_gs,
            "params": int(params_gs),
        },
        "h_a": {
            "macs": macs_ha,
            "params": int(params_ha),
        },
        "h_s": {
            "macs": macs_hs,
            "params": int(params_hs),
        },
        "enc": {
            "macs": macs_ga + macs_ha,
            "params": int(params_ga + params_ha),
        },
        "dec": {
            "macs": macs_gs + macs_hs,
            "params": int(params_gs + params_hs),
        },
        "total": {
            "macs": macs_ga + macs_ha + macs_gs + macs_hs,
            "params": int(params_ga + params_ha + params_gs + params_hs),
        },
        "denom": denom,
    }

    if show_layers:
        _, _, _ = get_model_profile(
            model=model,
            input_shape=x_shape,
            print_profile=True,
            detailed=True,
            warm_up=10,
            as_string=False
        )

    print(
        f"\n--Total Params: {profiles['total']['params']} | kMAC/px: {profiles['total']['macs']/denom}"
        f"\n----Encoder: {profiles['enc']['params']} | {profiles['enc']['macs']/denom}"
        f"\n------g_a: {profiles['g_a']['params']} | {profiles['g_a']['macs']/denom}"
        f"\n------h_a: {profiles['h_a']['params']} | {profiles['h_a']['macs']/denom}"
        f"\n----Decoder: {profiles['dec']['params']} | {profiles['dec']['macs']/denom}"
        f"\n------g_s: {profiles['g_s']['params']} | {profiles['g_s']['macs']/denom}"
        f"\n------h_s: {profiles['h_s']['params']} | {profiles['h_s']['macs']/denom}"
    )

    return profiles


# -------------------------------------------------------------
# TEST starts here
# -------------------------------------------------------------
def test(args, profiles):
    device = torch.device("cuda")
    
    images_list = [
        os.path.join(args.data_dir, filename)
        for filename in os.listdir(args.data_dir)
        if filename.endswith(".npy")
    ]
    assert images_list, f"No .npy files found in {args.dataset}/{args.split}"

    model_dataset = "nga" if args.adapt else args.dataset
    if args.adapt:
        nga_reference = np.load(os.path.join(paths.DATA_ROOT, "nga", "nga_reference.npy"))
        model = build_model(args, dataset=model_dataset)
        ckpt_path = paths.checkpoint_path(args.run_name, "nga", args.lmbda)

    else:
        model = build_model(args, dataset=model_dataset)
        ckpt_path = paths.checkpoint_path(args.run_name, args.dataset, args.lmbda)
    
    print(f"Instantiated model for dataset {args.dataset}")
    print(f"Loading checkpoint from {ckpt_path}")
    model.eval()
    model = load_checkpoint_compatible(model, ckpt_path, device)
    model.update(get_scale_table(0.12, 64, args.num))
    model = model.to(device)
    if args.timing_only:
        run_timing_inference(args, model, images_list, device)
        return

    log_dir = paths.log_dir(args.run_name, args.dataset, args.lmbda)

    bpp_loss = AverageMeter()
    psnr_iq = AverageMeter()
    msssim_iq = AverageMeter()
    psnr_amp = AverageMeter()
    sqnr_amp = AverageMeter()
    msssim_amp = AverageMeter()
    mae_phase = AverageMeter()
    mse_nrcs = AverageMeter()
    y_bpp = AverageMeter()
    z_bpp = AverageMeter()
    enc_time = AverageMeter()
    dec_time = AverageMeter()

    energy_1 = AverageMeter()
    energy_2 = AverageMeter()
    energy_3 = AverageMeter()
    energy_4 = AverageMeter()
    model_module = get_model_module(args.architecture)

    for image_index, img_path in enumerate(tqdm(sorted(images_list))):
        if img_path.endswith("nitf"):
            x = load_image_nitf(img_path, min_val=args.min_val, max_val=args.max_val)
        else:
            x = load_image(img_path, min_val=args.min_val, max_val=args.max_val, arch=args.architecture)

        if args.adapt:
            I, Q = x[:, 0, :, :].squeeze(), x[:, 1, :, :].squeeze()
            I_t, Q_t, orig_amp, matched_amp = sandia2nga_transform(I, Q, nga_reference)
            x = torch.tensor(np.stack([I_t, Q_t]), dtype=torch.float32).unsqueeze(0)

        c, h, w = x.shape[1], x.shape[2], x.shape[3]
        x = x.to(device)
        # p = 256
        # x_pad = pad(x, p)
        img_name = img_path.split('/')[-1]
        # print(img_name)
        with torch.no_grad():
            if image_index == 0 and args.architecture == "PACT_EGH":
                channel_variances = model_module.compute_ga_channel_variances(model, x)
                os.makedirs(log_dir, exist_ok=True)
                energy_csv_path = os.path.join(log_dir, "ga_channel_energies.csv")
                with open(energy_csv_path, "w", newline="") as csv_file:
                    writer = csv.writer(csv_file)
                    writer.writerow(["image", "layer", "channel", "energy"])
                    writer.writerows(
                        (img_name, layer, channel, variance)
                        for layer, channel, variance in channel_variances
                    )

            energies = model_module.compute_group_energy(model, x) # REMOVED PAD
            # print("---- Group Energy:", energies)
            torch.cuda.synchronize()
            enc_start = time.perf_counter()
            out_enc = model.compress(x) # REMOVED PAD
            torch.cuda.synchronize()
            enc_t = time.perf_counter() - enc_start
        
        with torch.no_grad():
            torch.cuda.synchronize()
            dec_start = time.perf_counter()
            out_dec = model.decompress(out_enc["strings"], out_enc["shape"])
            torch.cuda.synchronize()
            dec_t = time.perf_counter() - dec_start
        # x_hat = crop(out_dec["x_hat"], (h,w))
        x_hat = out_dec["x_hat"]  # REMOVED CROP

        if args.adapt:
            x_hat = x_hat.cpu().numpy()
            I_hat, Q_hat = sandia2nga_inverse(
                x_hat[:, 0, :, :].squeeze(), x_hat[:, 1, :, :].squeeze(), orig_amp
            )
            x_hat = torch.tensor(np.stack([I_hat, Q_hat]), dtype=torch.float32).unsqueeze(0)
            x_hat = x_hat.to(device)

        # # Save reconstructed I/Q for visualization
        # save_rec = x_hat.clamp(0,1).float().cpu().squeeze(0).permute(1,2,0).numpy()
        # np.save(paths.RECON_DIR / img_name, save_rec)

        metrics = compute_metrics(x, x_hat, args.min_val, args.max_val, arch=args.architecture)

        # msssim = ms_ssim(x_hat, x, data_range=1.0)
        # msssim_db = 10 * (torch.log(1 * 1 / (1 - msssim)) / np.log(10)).item()

        # Calculate Bits per Pixel per Band
        #TODO: Hard-coding 2 bands for now (SAR I/Q)
        num_pixels = 2*h*w
        bpp_img = sum(len(s) for s in out_enc["strings"]) * 8.0 / num_pixels
        ybpp_img = len(out_enc["strings"][0]) * 8.0 / num_pixels
        zbpp_img = len(out_enc["strings"][1]) * 8.0 / num_pixels

        bpp_loss.update(bpp_img)
        psnr_iq.update(metrics["psnr_iq"])
        msssim_iq.update(metrics["msssim_iq"])
        psnr_amp.update(metrics["psnr_amp"])
        sqnr_amp.update(metrics["sqnr_amp"])
        msssim_amp.update(metrics["msssim_amp"])
        mae_phase.update(metrics["mae_phase"])
        mse_nrcs.update(metrics["mse_nrcs"])
        y_bpp.update(ybpp_img)
        z_bpp.update(zbpp_img)
        enc_time.update(enc_t)
        dec_time.update(dec_t)
        energy_1.update(energies[0])
        energy_2.update(energies[1])
        energy_3.update(energies[2])
        energy_4.update(energies[3])

    arch = args.run_name.split("/")[0]
    model = args.run_name.split("/")[1]
    test_date = date.today().strftime("%Y%m%d")

    if "test_1024" in args.split:
        results_filename = "results_1024.csv"
    elif "test_256" in args.split:
        results_filename = "results_256.csv"
    elif "full" in args.split:
        results_filename = "results_full.csv"
    else:
        results_filename = "results.csv"
    os.makedirs(paths.METRICS_DIR, exist_ok=True)
    results_filename = paths.METRICS_DIR / results_filename

    fieldnames = ["arch", "model", "dataset", "test_date", "lmbda", "bpp", "psnr_iq", "msssim_iq", "psnr_amp", "sqnr_amp", 
                  "msssim_amp", "mae_phase", "mse_nrcs", "enc_time", "dec_time", 
                  "total_kmac_per_px", "enc_kmac_per_px", "dec_kmac_per_px", "ga_kmac_per_px", "ha_kmac_per_px", 
                  "gs_kmac_per_px", "hs_kmac_per_px", "total_params", "energy_1", "energy_2", "energy_3", "energy_4"]
    
    write_data = {"arch": arch, "model": model, "dataset": args.dataset, "test_date": test_date, "lmbda": args.lmbda, 
                  "bpp": bpp_loss.avg, "psnr_iq": psnr_iq.avg, "msssim_iq": msssim_iq.avg, "psnr_amp": psnr_amp.avg, 
                  "sqnr_amp": sqnr_amp.avg, "msssim_amp": msssim_amp.avg, "mae_phase": mae_phase.avg, "mse_nrcs": mse_nrcs.avg,
                  "enc_time": enc_time.avg, "dec_time": dec_time.avg,
                  "total_kmac_per_px": profiles['total']['macs']/profiles["denom"], "enc_kmac_per_px": profiles['enc']['macs']/profiles["denom"], 
                  "dec_kmac_per_px": profiles['dec']['macs']/profiles["denom"], "ga_kmac_per_px": profiles['g_a']['macs']/profiles["denom"], 
                  "ha_kmac_per_px": profiles['h_a']['macs']/profiles["denom"], "gs_kmac_per_px": profiles['g_s']['macs']/profiles["denom"],
                  "hs_kmac_per_px": profiles['h_s']['macs']/profiles["denom"], "total_params": profiles['total']['params'],
                  "energy_1": energy_1.avg, "energy_2": energy_2.avg, "energy_3": energy_3.avg, "energy_4": energy_4.avg}
    
    with open(results_filename, "a") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(write_data)

    print(
        f"Test:"
        f"\n--BPP: {bpp_loss.avg}"
        f"\n--PSNR (I/Q): {psnr_iq.avg}"
        f"\n--MS-SSIM (I/Q): {msssim_iq.avg}"
        f"\n--PSNR (Amp): {psnr_amp.avg}"
        f"\n--SQNR (Amp): {sqnr_amp.avg}"
        f"\n--MS-SSIM (Amp): {msssim_amp.avg}"
        f"\n--MAE (Phase): {mae_phase.avg}"
        f"\n--MSE (NRCS): {mse_nrcs.avg}"
        f"\n--y bpp: {y_bpp.avg}"
        f"\n--z bpp: {z_bpp.avg}"
        f"\n--enc time: {enc_time.avg}"
        f"\n--dec time: {dec_time.avg}"
        f"\n--Energy (Grp 1): {energy_1.avg}"
        f"\n--Energy (Grp 2): {energy_2.avg}"
        f"\n--Energy (Grp 3): {energy_3.avg}"
        f"\n--Energy (Grp 4): {energy_4.avg}"
    )


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Example training script.")
    parser.add_argument("--lambda", dest="lmbda", type=float, help="Bit-rate distortion parameter (default: %(default)s)")
    parser.add_argument("-d", "--dataset", type=str, default="nga", choices=("nga", "sandia"), help="Dataset")
    parser.add_argument("--pol", type=str, default="HH", help="Polarization (NGA only; default: %(default)s)")
    parser.add_argument("--split", type=str, default="validation", help="Data split for inference")
    parser.add_argument("--run-name", type=str, help="Experiment name in format [arch]/[config]")
    parser.add_argument("-num", "--num", type=int, default=60)
    parser.add_argument("-a", "--architecture", type=str, default="PACT", choices=ARCHITECTURES, help="Model architecture")
    parser.add_argument("-g", "--groups", type=int, default=8, help="Number of groups for GConv in g_a (default: %(default)s)")
    parser.add_argument("--adapt", action="store_true", help="Adapt the model to the input data")
    parser.add_argument("--latent-dct", action="store_true", help="Apply DCT across latent channels")
    parser.add_argument("--latent-dct-grps", type=int, default=1, help="Number of channel groups for the latent DCT")
    parser.add_argument("--timing-only", action="store_true", help="Time only image compression and decompression")
    parser.add_argument("--timing-repeats", type=int, default=10, help="Measured encode/decode repetitions per image")
    parser.add_argument("--timing-warmup", type=int, default=1, help="Unmeasured encode/decode warm-ups per image")
    parser.add_argument("--timing-output", type=str, default=str(paths.METRICS_DIR / "timing_inference.csv"), help="CSV path for timing samples and averages (default: %(default)s)")
    args = parser.parse_args(argv)
    return args


def main(argv):
    args = parse_args(argv)
    print(args)

    args.data_dir = paths.data_dir(args.dataset, args.split, args.pol)
    args.min_val, args.max_val = dataset_range(args.dataset)
    print(f"Min Val: {args.min_val}, Max Val: {args.max_val}")

    # profiles = report_component_profiles(args=args, show_layers=False)
    profiles = None if args.timing_only else report_deepspeed_profile(args=args, show_layers=False)

    test(args, profiles)


if __name__ == '__main__':
    main(sys.argv[1:])
