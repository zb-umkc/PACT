"""Rate-distortion data and BD-rate helpers for the analysis notebooks."""
import bjontegaard as bd
import pandas as pd
from IPython.display import display

# ELIC-DCT (Maharjan 2024) operating points, from that paper / its authors' runs
ELICDCT_DATA = {
    "nga": {
        "full": {
            "bpp":  [0.338722, 0.604952, 0.819929, 1.072402, 1.630636, 2.046336],
            "psnr": [19.174274, 22.808327, 25.611875, 28.384334, 33.847530, 37.204196],
            "sqnr": [5.883288, 9.248714, 11.986151, 14.727465, 20.331322, 23.925858],
            "mape": [1.351427, 1.002036, 0.755300, 0.563985, 0.304107, 0.203369],
        },
        "test_1024": {
            "bpp":  [2.9640 , 2.7782 , 2.5324 , 2.3432 , 1.9434 , 1.3604 , 1.0817 , 0.8479 , 0.5069][3:],
            "psnr": [39.0820, 38.6299, 37.3533, 36.2189, 33.2039, 27.8906, 25.2319, 22.4584, 18.6599][3:],
            "sqnr": [30.6782, 29.6883, 27.9480, 26.5056, 23.0530, 17.5115, 14.7887, 12.0348, 8.2879][3:],
            "mape": [0.0833 , 0.0936 , 0.1150 , 0.1364 , 0.2037 , 0.3796 , 0.5186 , 0.7072 , 1.0487][3:],
        },
        "test_256": {
            "bpp":  [0.381772, 0.666746, 0.890905, 1.151270, 1.715433, 2.133557],
            "psnr": [18.988330, 22.650704, 25.444881, 28.219662, 33.674237, 37.057551],
            "sqnr": [6.275662, 9.784876, 12.543077, 15.296145, 20.885183, 24.465121],
            "mape": [1.306853, 0.946543, 0.704783, 0.523638, 0.281331, 0.188121],
        },
    },
    "sandia": {
        "full": {
            "bpp":  [0.093552, 0.244947, 0.403136, 0.648191, 1.323028, 1.756320],
            "psnr": [19.165356, 22.229292, 24.292574, 26.919528, 30.515379, 32.128755],
            "sqnr": [2.198045, 4.314845, 6.197999, 8.530625, 12.893374, 15.069085],
            "mape": [1.759618, 1.497935, 1.284382, 1.032458, 0.635700, 0.493989],
        },
        "test_1024": {
            "bpp":  [0.148872, 0.381138, 0.587120, 0.902370, 1.533371, 1.965836],
            "psnr": [17.966334, 21.307198, 23.323465, 25.981437, 29.012674, 30.400050],
            "sqnr": [3.620439, 6.237362, 8.234230, 10.685135, 14.346017, 16.112789],
            "mape": [1.600842, 1.265479, 1.041573, 0.819443, 0.537497, 0.441937],
        },
        "test_256": {
            "bpp":  [0.102835, 0.253453, 0.408944, 0.650511, 1.321367, 1.751878],
            "psnr": [20.425107, 22.933583, 24.857310, 27.346057, 31.369994, 33.375633],
            "sqnr": [2.250240, 4.273165, 6.051864, 8.373542, 12.612780, 14.814717],
            "mape": [1.714259, 1.491822, 1.319806, 1.087590, 0.709786, 0.566336],
        },
    }
}


def get_rd_data(dataset, split, models, results):
    """Paper RD series for one dataset/split. `results` is analysis.io.load_all_results()."""
    results_full_df = results["full"]
    results_test1024_df = results["test_1024"]
    results_test256_df = results["test_256"]
    results_bench_df = results["bench"]
    elicdct_data = ELICDCT_DATA

    if split == "full":
        df = results_full_df[results_full_df["dataset"] == dataset].copy()
        aht_df = df[(df["arch"] == "aht") & (df["model"] == "benchmarking")]
        pact_df = df[(df["arch"] == "sar-pact") & (df["model"] == "g8_alpha0.01")]
        pactegh_df = df[(df["arch"] == "sar-pact") & (df["model"] == "g8_egh_alpha0.01_bs16")]
    elif split == "test_1024":
        df = results_test1024_df[results_test1024_df["dataset"] == dataset].copy()
        aht_df = df[(df["arch"] == "aht")]
        pact_df = df[(df["arch"] == "sar-pact") & (df["model"] == "g8_alpha0.01")]
        pactegh_df = df[(df["arch"] == "sar-pact") & (df["model"] == "g8_egh_alpha0.01_bs16")]
    elif split == "test_256":
        df = results_test256_df[results_test256_df["dataset"] == dataset].copy()
        aht_df = df[(df["arch"] == "aht")]
        pact_df = df[(df["arch"] == "sar-pact") & (df["model"] == "g8_alpha0.01")]
        pactegh_df = df[(df["arch"] == "sar-pact") & (df["model"] == "g8_egh_alpha0.01_bs16")]

    if dataset == "nga":
        pact_df = pact_df[pact_df["lmbda"] != 0.6225]
        pactegh_df = pactegh_df[pactegh_df["lmbda"] != 0.6225]
    elif dataset == "sandia":
        pact_df = pact_df[pact_df["lmbda"] != 2.25]
        pactegh_df = pactegh_df[pactegh_df["lmbda"] != 2.25]
    
    bench_df = results_bench_df[(results_bench_df["dataset"] == dataset) & (results_bench_df["split"] == split)]
    jpeg2000_df = bench_df[(bench_df["codec"] == "JPEG2000")]
    hevc_df = bench_df[(bench_df["codec"] == "HM")]
    vvc_df = bench_df[(bench_df["codec"] == "VTM")]

    rd_data = {
        "jpeg2000": {
            "bpp": jpeg2000_df["bpp"].round(4).tolist(),
            "psnr": jpeg2000_df["psnr_amp"].round(4).tolist(),
            "sqnr": jpeg2000_df["sqnr_amp"].round(4).tolist(),
            "mape": jpeg2000_df["mae_phase"].round(4).tolist(),
            "color": "#4D4A4A",
            "marker": "*",
            "linestyle": "dashed",
            "linewidth": 1.5,
            "legend": "JPEG2000",
        },
        "hevc": {
            "bpp": hevc_df["bpp"].round(4).tolist(),
            "psnr": hevc_df["psnr_amp"].round(4).tolist(),
            "sqnr": hevc_df["sqnr_amp"].round(4).tolist(),
            "mape": hevc_df["mae_phase"].round(4).tolist(),
            "color": "#CEC10E",
            "marker": "*",
            "linestyle": "dashed",
            "linewidth": 1.5,
            "legend": "HEVC",
        },
        "vvc": {
            "bpp": vvc_df["bpp"].round(4).tolist(),
            "psnr": vvc_df["psnr_amp"].round(4).tolist(),
            "sqnr": vvc_df["sqnr_amp"].round(4).tolist(),
            "mape": vvc_df["mae_phase"].round(4).tolist(),
            "color": "#0B267E",
            "marker": "*",
            "linestyle": "solid",
            "linewidth": 1.5,
            "legend": "VVC",
        },
        "elicdct": {
            "bpp":  elicdct_data[dataset][split]["bpp"],
            "psnr": elicdct_data[dataset][split]["psnr"],
            "sqnr": elicdct_data[dataset][split]["sqnr"],
            "mape": elicdct_data[dataset][split]["mape"],
            "color":"#FC8333",
            "marker": "*",
            "linestyle": "solid",
            "linewidth": 1.5,
            "legend": "ELIC-DCT",
        },
        "aht": {
            "bpp": aht_df["bpp"].round(4).tolist(),
            "psnr": aht_df["psnr_amp"].round(4).tolist(),
            "sqnr": aht_df["sqnr_amp"].round(4).tolist(),
            "mape": aht_df["mae_phase"].round(4).tolist(),
            "color": "#0b8301",
            "marker": "*",
            "linestyle": "solid",
            "linewidth": 1.5,
            "legend": "AHT",
        },
        "pact": {
            "bpp": pact_df["bpp"].round(4).tolist(),
            "psnr": pact_df["psnr_amp"].round(4).tolist(),
            "sqnr": pact_df["sqnr_amp"].round(4).tolist(),
            "mape": pact_df["mae_phase"].round(4).tolist(),
            "color": "#01b8aa",
            "marker": "o",
            "linestyle": "solid",
            "linewidth": 2.5,
            "legend": "SAR-PACT",
        },
        "pact_egh": {
            "bpp": pactegh_df["bpp"].round(4).tolist(),
            "psnr": pactegh_df["psnr_amp"].round(4).tolist(),
            "sqnr": pactegh_df["sqnr_amp"].round(4).tolist(),
            "mape": pactegh_df["mae_phase"].round(4).tolist(),
            "color": "#e71515",
            "marker": "o",
            "linestyle": "solid",
            "linewidth": 2.5,
            "legend": "SAR-PACT+ (Ours)",
        },
    }

    rd_data = {model: rd_data[model] for model in models}

    return rd_data


def calculate_bd_rates(rd_data, anchor="vvc"):
    """BD-rate (%) of every series vs. the anchor for PSNR, SQNR, and MAPE; displays and returns a table."""
    bd_rate_metrics = {
        "PSNR": ("psnr", False),
        "SQNR": ("sqnr", False),
        "MAPE": ("mape", True),
    }

    anchor_rate = rd_data[anchor]["bpp"]
    bd_rates = {}

    for model, model_data in rd_data.items():
        bd_rates[model] = {}

        for metric, (quality_key, negate_quality) in bd_rate_metrics.items():
            anchor_quality = rd_data[anchor][quality_key]
            test_quality = model_data[quality_key]

            # Negate MAPE so that higher values represent better quality.
            if negate_quality:
                anchor_quality = [-value for value in anchor_quality]
                test_quality = [-value for value in test_quality]

            bd_rates[model][metric] = bd.bd_rate(
                anchor_rate,
                anchor_quality,
                model_data["bpp"],
                test_quality,
                method="akima",
                require_matching_points=False,
            )

    bd_rate_df = pd.DataFrame.from_dict(bd_rates, orient="index").reset_index()
    bd_rate_df.rename(columns={"index": "model"}, inplace=True)
    bd_rate_df = bd_rate_df.round(2)

    display(bd_rate_df)
    return bd_rate_df


def print_bd_rates(rd_data, anchor):
    """Print BD-rate vs. `anchor` for PSNR, SQNR, MAPE (MAPE negated so higher is better).

    Same computation as the per-metric loops in the ablation cells. Like those
    loops, it leaves the last metric's value in rd_data[model]["bd_rate"].
    """
    for title, key, negate in (("PSNR", "psnr", False), ("SQNR", "sqnr", False), ("MAPE", "mape", True)):
        print(("" if title == "PSNR" else "\n") + f"{title} BD-RATE")
        for model in rd_data.keys():
            rate_test = rd_data[model]["bpp"]
            quality_test = rd_data[model][key]
            rate_anchor = rd_data[anchor]["bpp"]
            quality_anchor = rd_data[anchor][key]
            if negate:
                quality_test = [-x for x in quality_test]
                quality_anchor = [-x for x in quality_anchor]
            rd_data[model]["bd_rate"] = bd.bd_rate(
                rate_anchor,
                quality_anchor,
                rate_test,
                quality_test,
                method='akima',
                require_matching_points=False,
            )
            print(f"Model: {model} | BD-Rate: {rd_data[model]['bd_rate']:.2f}%")
