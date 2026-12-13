import re

import numpy as np
import pandas as pd

BASE = [
    "brand", "cpu_raw", "ram_gb", "ram_type", "storage_gb", "is_ssd",
    "is_hdd", "is_emmc", "is_nvme", "screen_inch", "resolution_raw",
    "refresh_hz", "condition", "is_touchscreen", "gpu", "gpu_vram_gb",
]
CATEGORICAL = [
    "brand", "cpu_raw", "ram_type", "resolution_raw", "condition", "gpu",
    "cpu_family", "cpu_generation", "storage_type", "gpu_family",
]


def encode_specs(frame):
    specs = frame.reindex(columns=BASE).copy()
    for column in BASE:
        if column in CATEGORICAL:
            specs[column] = (
                specs[column].astype("string").str.strip().str.casefold()
                .replace("", pd.NA).fillna("unknown").astype(str)
            )
        else:
            specs[column] = pd.to_numeric(specs[column], errors="coerce").astype(float)
    return specs


def engineer(frame):
    specs = encode_specs(frame)
    cpu = specs["cpu_raw"]
    specs["cpu_family"] = cpu.str.extract(
        r"(core ultra\s*[579]|(?:core\s*)?i[3579]|ryzen\s*[3579]|"
        r"celeron|pentium|xeon|athlon|snapdragon|\bm[1-5]\b)", expand=False
    ).str.replace(r"\s+", "", regex=True).str.replace("corei", "i").fillna("unknown")
    intel_sku = cpu.str.extract(r"\bi[3579]\s*[-–]\s*(\d{4,5})", expand=False)
    generation = np.where(intel_sku.str.len().eq(5), intel_sku.str[:2], intel_sku.str[:1])
    specs["cpu_generation"] = pd.Series(generation, index=specs.index).fillna("unknown")
    specs["gpu_family"] = specs["gpu"].str.extract(
        r"(rtx\s*\d|gtx\s*\d|radeon\s*rx|radeon|iris|uhd|geforce|quadro|arc|integrated)",
        expand=False,
    ).str.replace(r"\s+", "", regex=True).fillna("unknown")
    specs["storage_type"] = np.select(
        [specs["is_ssd"].eq(1) & specs["is_hdd"].eq(1), specs["is_nvme"].eq(1),
         specs["is_ssd"].eq(1), specs["is_hdd"].eq(1), specs["is_emmc"].eq(1)],
        ["ssd+hdd", "nvme", "ssd", "hdd", "emmc"], default="unknown",
    )
    dims = specs["resolution_raw"].str.extract(r"(\d{3,4})\s*[x×]\s*(\d{3,4})")
    width, height = (pd.to_numeric(dims[i], errors="coerce") for i in (0, 1))
    labels = {"hd": (1366, 768), "fhd": (1920, 1080), "full hd": (1920, 1080),
              "qhd": (2560, 1440), "4k": (3840, 2160), "uhd": (3840, 2160)}
    width = width.fillna(specs["resolution_raw"].map({k: v[0] for k, v in labels.items()}))
    height = height.fillna(specs["resolution_raw"].map({k: v[1] for k, v in labels.items()}))
    specs["megapixels"] = width * height / 1e6
    specs["pixel_density"] = np.hypot(width, height) / specs["screen_inch"].where(
        specs["screen_inch"].gt(0)
    )
    specs["storage_per_ram"] = specs["storage_gb"] / specs["ram_gb"].where(specs["ram_gb"].gt(0))
    return specs
