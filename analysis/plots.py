"""RD-curve figure styling shared by the analysis notebooks."""
import matplotlib.pyplot as plt
import numpy as np

from src.paths import PLOTS_DIR


def apply_rc_style():
    """Global font sizes used for every paper figure."""
    plt.rcParams['xtick.labelsize'] = 14
    plt.rcParams['ytick.labelsize'] = 14
    plt.rcParams['legend.fontsize'] = 14
    plt.rcParams['axes.titlesize'] = 24
    plt.rcParams['axes.labelsize'] = 22


def plot_rd_curves(rd_data, dataset, split):
    if dataset == "nga":
        if split == "full":
            title_amp = "NGA Amplitude, Full"
            title_phase = "NGA Phase, Full"
            rd_filename = "rd_nga_full.png"
        elif split == "test_1024":
            title_amp = "NGA Amplitude, 1024x1024"
            title_phase = "NGA Phase, 1024x1024"
            rd_filename = "rd_nga_test1024.png"
        elif split == "test_256":
            title_amp = "NGA Amplitude, 256x256"
            title_phase = "NGA Phase, 256x256"
            rd_filename = "rd_nga_test256.png"
    elif dataset == "sandia":
        if split == "full":
            title_amp = "Sandia Amplitude, Full"
            title_phase = "Sandia Phase, Full"
            rd_filename = "rd_sandia_full.png"
        elif split == "test_1024":
            title_amp = "Sandia Amplitude, 1024x1024"
            title_phase = "Sandia Phase, 1024x1024"
            rd_filename = "rd_sandia_test1024.png"
        elif split == "test_256":
            title_amp = "Sandia Amplitude, 256x256"
            title_phase = "Sandia Phase, 256x256"
            rd_filename = "rd_sandia_test256.png"

    plot_rd_grid(rd_data, title_amp, title_phase, rd_filename)


def plot_rd_grid(rd_data, title_amp, title_phase, rd_filename=None):
    """1x3 PSNR / SQNR / MAPE panel. Saves to results/plots/<rd_filename> when given."""
    fig, ax = plt.subplots(1, 3, figsize=(32, 10))
    # bg_color = "#edf1fa"

    ax[0].set_title(title_amp, fontsize=24)
    ax[1].set_title(title_amp, fontsize=24)
    ax[2].set_title(title_phase, fontsize=24)

    for i, model in enumerate(rd_data.keys()):
        bpp = rd_data[model]["bpp"]
        psnr = rd_data[model]["psnr"]
        sqnr = rd_data[model]["sqnr"]
        mape = rd_data[model]["mape"]

        ax[0].plot(bpp, psnr, label=model, marker=rd_data[model]["marker"], linestyle=rd_data[model]["linestyle"], color=rd_data[model]["color"], linewidth=rd_data[model]["linewidth"])
        ax[1].plot(bpp, sqnr, label=model, marker=rd_data[model]["marker"], linestyle=rd_data[model]["linestyle"], color=rd_data[model]["color"], linewidth=rd_data[model]["linewidth"])
        ax[2].plot(bpp, mape, label=model, marker=rd_data[model]["marker"], linestyle=rd_data[model]["linestyle"], color=rd_data[model]["color"], linewidth=rd_data[model]["linewidth"])

    ax[0].set_xlabel("BPP per channel", fontsize=22)
    ax[0].set_ylabel("PSNR (dB)", fontsize=22)
    ax[0].text(0.5, -0.15, "[a]", transform=ax[0].transAxes, 
            ha='center', va='top', fontsize=32)
    ax[0].legend([rd_data[key]["legend"] for key in rd_data.keys()])
    ax[0].grid()

    ax[1].set_xlabel("BPP per channel", fontsize=22)
    ax[1].set_ylabel("SQNR (dB)", fontsize=22)
    ax[1].text(0.5, -0.15, "[b]", transform=ax[1].transAxes, 
            ha='center', va='top', fontsize=32)
    ax[1].legend([rd_data[key]["legend"] for key in rd_data.keys()])
    ax[1].grid()

    ax[2].set_xlabel("BPP per channel", fontsize=22)
    ax[2].set_ylabel("MAPE (rad)", fontsize=22)

    # Set y-axis ticks in terms of pi fractions
    pi_ticks = [0, np.pi/12, np.pi/6, np.pi/4, np.pi/3, np.pi/2]
    pi_labels = ['0', r'$\pi/12$', r'$\pi/6$', r'$\pi/4$', r'$\pi/3$', r'$\pi/2$']
    ax[2].set_yticks(pi_ticks)
    ax[2].set_yticklabels(pi_labels)

    ax[2].text(0.5, -0.15, "[c]", transform=ax[2].transAxes, 
            ha='center', va='top', fontsize=32)
    ax[2].legend([rd_data[key]["legend"] for key in rd_data.keys()])
    ax[2].grid()

    if rd_filename is not None:
        plt.tight_layout(pad=3.0)
        plt.savefig(PLOTS_DIR / rd_filename, bbox_inches='tight', pad_inches=0, dpi=300)
    plt.show()
