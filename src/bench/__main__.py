# Copyright (c) 2021-2025, InterDigital Communications, Inc
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted (subject to the limitations in the disclaimer
# below) provided that the following conditions are met:

# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the name of InterDigital Communications, Inc nor the names of its
#   contributors may be used to endorse or promote products derived from this
#   software without specific prior written permission.

# NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
# THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
# CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT
# NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
# OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
# OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
# ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
Collect performance metrics of published traditional or end-to-end image
codecs.
"""

import argparse
import csv
import json
import multiprocessing as mp
import sys

from collections import defaultdict
from datetime import datetime
from itertools import starmap
from pathlib import Path
from typing import List

from .codecs_sar import SARJPEG2000, SARVTM, SARHM, SARAV1, Codec

# from torchvision.datasets.folder
IMG_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".ppm",
    ".bmp",
    ".pgm",
    ".tif",
    ".tiff",
    ".webp",
    ".npy",
)

codecs = [SARJPEG2000, SARVTM, SARHM, SARAV1]


# we need the quality index (not value) to compute the stats later
def func(codec, i, *args):
    rv = codec.run(*args)
    return i, rv


def collect(
    codec: Codec,
    dataset: str,
    qps: List[int],
    metrics: List[str],
    num_jobs: int = 1,
):
    if not Path(dataset).is_dir():
        raise OSError(f"No such directory: {dataset}")

    filepaths = []
    for ext in IMG_EXTENSIONS:
        filepaths.extend(Path(dataset).rglob(f"*{ext}"))

    pool = mp.Pool(num_jobs) if num_jobs > 1 else None

    if len(filepaths) == 0:
        print("No images found in the dataset directory")
        sys.exit(1)

    if "nga" in dataset:
        print("NGA Dataset Detected")
        min_val = -5000.0
        max_val = 5000.0
        print(f"Min Val: {min_val}, Max Val: {max_val}")
    elif "sandia" in dataset:
        print("Sandia Dataset Detected")
        min_val = -500.0
        max_val = 500.0
        print(f"Min Val: {min_val}, Max Val: {max_val}")
    else:
        raise ValueError("Unknown dataset structure. Please check the data_path.")

    args = [
        (codec, i, f, q, metrics, min_val, max_val) for i, q in enumerate(qps) for f in sorted(filepaths)
    ]

    if pool:
        rv = pool.starmap(func, args)
    else:
        rv = list(starmap(func, args))

    results = [defaultdict(float) for _ in range(len(qps))]

    for i, metrics in rv:
        for k, v in metrics.items():
            results[i][k] += v

    # aggregate results for all images
    for i, _ in enumerate(results):
        for k, v in results[i].items():
            results[i][k] = v / len(filepaths)

    # list of dict -> dict of list
    out = defaultdict(list)
    for r in results:
        for k, v in r.items():
            out[k].append(v)
    
    # Return per-QP rows with QP information
    rows = []
    for qp_idx, qp in enumerate(qps):
        row = {'qp': qp}
        for k, v_list in out.items():
            row[k] = v_list[qp_idx] if qp_idx < len(v_list) else 0
        rows.append(row)
    
    return rows


def setup_args():
    description = "Collect codec metrics."
    parser = argparse.ArgumentParser(description=description)
    subparsers = parser.add_subparsers(dest="codec", help="Select codec")
    subparsers.required = True
    return parser, subparsers


def setup_common_args(parser):
    parser.add_argument("dataset", type=str)
    parser.add_argument(
        "-j",
        "--num-jobs",
        type=int,
        metavar="N",
        default=1,
        help="number of parallel jobs (default: %(default)s)",
    )
    parser.add_argument(
        "-q",
        "--qps",
        dest="qps",
        type=str,
        default="75",
        help="list of quality/quantization parameter (default: %(default)s)",
    )
    parser.add_argument(
        "--metrics",
        dest="metrics",
        default=["psnr_amp", "sqnr_amp", "mae_phase"],
        nargs="+",
        help="do not return PSNR and MS-SSIM metrics (use for very small images)",
    )


def main(argv):
    parser, subparsers = setup_args()
    for c in codecs:
        cparser = subparsers.add_parser(c.__name__.lower(), help=f"{c.__name__}")
        setup_common_args(cparser)
        c.setup_args(cparser)
    args = parser.parse_args(argv)

    codec_cls = next(c for c in codecs if c.__name__.lower() == args.codec)
    codec = codec_cls(args)
    qps = [int(q) for q in args.qps.split(",") if q]
    results = collect(
        codec,
        args.dataset,
        sorted(qps),
        args.metrics,
        args.num_jobs,
    )

    # Write results to CSV
    csv_filename = Path(__file__).parent.parent.parent / "results" / "metrics" / "results_bench.csv"
    date = datetime.now().strftime("%Y-%m-%d")
    dataset_path = args.dataset.lower()
    dataset = "sandia" if "sandia" in dataset_path else "nga"
    if "test_1024" in dataset_path:
            split = "test_1024"
    elif "test_256" in dataset_path:
            split = "test_256"
    elif "test" in dataset_path:
        split = "test"
    elif "validation" in dataset_path or "val" in dataset_path:
        split = "val"
    elif "full" in dataset_path:
        split = "full"
    else:
        raise ValueError(f"Could not determine dataset split from path: {args.dataset}")
    
    fieldnames = [
        "codec",
        "dataset",
        "split",
        "date",
        "qp",
        "bpp",
        "mse_iq",
        "psnr_iq",
        "mse_amp",
        "psnr_amp",
        "sqnr_amp",
        "mae_phase",
        "mse_nrcs",
        "encoding_time",
        "decoding_time",
    ]
    
    # Add all other metrics from results
    all_metrics = set()
    if results:
        all_metrics = set(results[0].keys()) - {"qp"}
        for metric in sorted(all_metrics):
            if metric not in [
                "bpp",
                "mse_iq",
                "psnr_iq",
                "mse_amp",
                "psnr_amp",
                "sqnr_amp",
                "mae_phase",
                "mse_nrcs",
                "encoding_time",
                "decoding_time",
            ]:
                fieldnames.append(metric)
    
    # Write to CSV
    with open(csv_filename, "a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        # Write header only if file is empty
        if csvfile.tell() == 0:
            writer.writeheader()
        
        for result_row in results:
            row = {
                "codec": codec.name,
                "dataset": dataset,
                "split": split,
                "date": date,
                "qp": result_row.get("qp", ""),
                "bpp": result_row.get("bpp", -1),
                "mse_iq": result_row.get("mse_iq", -1),
                "psnr_iq": result_row.get("psnr_iq", -1),
                "mse_amp": result_row.get("mse_amp", -1),
                "psnr_amp": result_row.get("psnr_amp", -1),
                "sqnr_amp": result_row.get("sqnr_amp", -1),
                "mae_phase": result_row.get("mae_phase", -1),
                "mse_nrcs": result_row.get("mse_nrcs", -1),
                "encoding_time": result_row.get("encoding_time", -1),
                "decoding_time": result_row.get("decoding_time", -1),
            }
            # Add any other metrics
            for metric in all_metrics - set(row.keys()):
                row[metric] = result_row.get(metric, -1)
            writer.writerow(row)
    
    print(f"Results written to {csv_filename}")

    # Also output JSON for compatibility
    # output = {
    #     "name": codec.name,
    #     "description": codec.description,
    #     "results": {r["qp"]: {k: v for k, v in r.items() if k != "qp"} for r in results},
    # }

    # print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
