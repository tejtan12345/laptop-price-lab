import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import BASE, engineer

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def model():
    return joblib.load(ROOT / "data" / "model.joblib")


@st.cache_data
def table(name):
    return pd.read_csv(ROOT / "powerbi" / f"{name}.csv", keep_default_na=False, na_values=[""])


def money(value):
    return f"{value:,.0f} DZD"


def display_listings(frame):
    st.dataframe(frame.rename(columns={
        "title": "Listing", "actual_price": "Listed price (DZD)", "ram_gb": "RAM (GB)",
        "storage_gb": "Storage (GB)",
    }), hide_index=True)


st.set_page_config(page_title="Laptop Price Lab", page_icon="💻", layout="wide")
metrics = json.loads((ROOT / "data" / "metrics.json").read_text(encoding="utf-8"))
listings = table("listings")
predictions = table("test_predictions")
st.title("Laptop Price Lab")
st.caption("Algerian laptop listings · prices in DZD")
estimate, market, performance = st.tabs(["Price estimator", "Market explorer", "Model performance"])

with estimate:
    st.subheader("Estimate a configuration")
    st.write("Start with an observed laptop and adjust its specs.")
    brand = st.selectbox("Brand", listings["brand"].value_counts().index.to_list())
    options = listings.loc[listings["brand"].eq(brand)]
    reference = st.selectbox("Reference listing", options.index,
                             format_func=lambda i: str(options.loc[i, "title"]))
    specs = listings.loc[reference, BASE].copy()
    with st.form(f"configuration-{reference}"):
        first, second, third = st.columns(3)
        with first:
            specs["cpu_raw"] = st.text_input("Processor", str(specs["cpu_raw"]))
            specs["gpu"] = st.text_input("Graphics", str(specs["gpu"]))
            condition = ["unknown", "neuf", "occasion"]
            starting_condition = specs["condition"] if specs["condition"] in condition else "unknown"
            specs["condition"] = st.selectbox("Condition", condition, condition.index(starting_condition),
                                              format_func={"unknown": "Unknown", "neuf": "New",
                                                           "occasion": "Used"}.get)
        with second:
            specs["ram_gb"] = st.number_input("RAM (GB)", min_value=1.0,
                                              value=float(specs["ram_gb"]) if pd.notna(specs["ram_gb"]) else 8.0)
            specs["storage_gb"] = st.number_input("Total storage (GB)", min_value=1.0,
                                                  value=float(specs["storage_gb"]) if pd.notna(specs["storage_gb"]) else 256.0)
            storage = ["unknown", "ssd", "hdd", "ssd+hdd", "nvme", "emmc"]
            kind = listings.loc[reference, "storage_type"]
            kind = st.selectbox("Storage type", storage, storage.index(kind))
            specs["is_ssd"] = int(kind in {"ssd", "ssd+hdd", "nvme"})
            specs["is_hdd"] = int(kind in {"hdd", "ssd+hdd"})
            specs["is_nvme"] = int(kind == "nvme")
            specs["is_emmc"] = int(kind == "emmc")
        with third:
            starting_size = specs["screen_inch"]
            specs["screen_inch"] = st.number_input("Display (inches)", min_value=1.0,
                                                   value=float(starting_size) if pd.notna(starting_size) else 15.6)
            specs["resolution_raw"] = st.text_input("Resolution", str(specs["resolution_raw"]))
            specs["is_touchscreen"] = int(st.checkbox("Touchscreen", bool(specs["is_touchscreen"] == 1)))
        submitted = st.form_submit_button("Estimate price", type="primary")
    if submitted:
        original_gpu = listings.loc[reference, "gpu"]
        if specs["gpu"] != original_gpu:
            specs["gpu_vram_gb"] = np.nan
        features = engineer(specs.to_frame().T)
        prediction = max(0, float(model().predict(features)[0]))
        radius = metrics["interval_radius"]
        estimate_col, interval_col, error_col = st.columns(3)
        estimate_col.metric("Estimated listing price", money(prediction))
        interval_col.metric("90% target range", f"{max(0, prediction-radius):,.0f}–{prediction+radius:,.0f} DZD")
        error_col.metric("Held-out MAE", money(metrics["holdout_mae"]))
        st.caption(f"Historical listings. The range covered {metrics['interval_coverage']:.0%} of held-out prices.")
        with st.expander("Engineered features for this configuration"):
            st.dataframe(features.iloc[:, len(BASE):], hide_index=True)
        distance = (
            np.abs(np.log2(options["ram_gb"].clip(lower=1) / specs["ram_gb"])).fillna(2)
            + 0.7 * np.abs(np.log2(options["storage_gb"].clip(lower=1) / specs["storage_gb"])).fillna(2)
            + options["cpu_family"].ne(features.iloc[0]["cpu_family"]).astype(float)
            + options["gpu_family"].ne(features.iloc[0]["gpu_family"]).astype(float)
        )
        st.subheader("Three comparable listings")
        closest = distance.drop(index=reference).nsmallest(3).index
        if len(closest):
            display_listings(listings.loc[closest, ["title", "ram_gb", "storage_gb", "actual_price"]])
        else:
            st.info("This brand has no other listings in the dataset.")

with market:
    st.subheader("Explore listing prices")
    brands = st.multiselect("Filter brands", listings["brand"].value_counts().index)
    low, high = st.slider("Listed price (DZD)", int(listings["actual_price"].min()),
                          int(listings["actual_price"].max()),
                          (int(listings["actual_price"].min()), int(listings["actual_price"].max())))
    market_data = listings[listings["actual_price"].between(low, high)]
    if brands:
        market_data = market_data[market_data["brand"].isin(brands)]
    if market_data.empty:
        st.info("No listings match these filters.")
    else:
        a, b = st.columns(2)
        a.metric("Listings", f"{len(market_data):,}")
        b.metric("Median listed price", money(market_data["actual_price"].median()))
        brand_summary = market_data.groupby("brand")["actual_price"].agg(["size", "median"])
        st.bar_chart(brand_summary.nlargest(12, "size")["median"], y_label="Median price (DZD)",
                     x_label="Brand")
        by_ram = market_data.groupby("ram_gb")["actual_price"].agg(["size", "median"])
        st.bar_chart(by_ram.loc[by_ram["size"].ge(10), "median"], y_label="Median price (DZD)",
                     x_label="RAM (GB, at least 10 listings)")

with performance:
    st.subheader(metrics["model"])
    a, b, c = st.columns(3)
    a.metric("Held-out MAE", money(metrics["holdout_mae"]))
    b.metric("Median baseline MAE", money(metrics["baseline_mae"]))
    c.metric("Held-out R²", f"{metrics['holdout_r2']:.3f}")
    st.subheader("Actual vs. predicted prices")
    st.scatter_chart(predictions, x="actual_price", y="predicted_price", color="price_band",
                     x_label="Actual price (DZD)", y_label="Predicted price (DZD)")
    st.subheader("Cross-validation leaderboard")
    st.dataframe(table("model_comparison"), hide_index=True)
    st.subheader("Feature engineering comparison")
    st.dataframe(table("feature_ablation"), hide_index=True)
    st.subheader("Errors by price band")
    st.dataframe(table("price_segment_errors"), hide_index=True)
    st.subheader("Largest held-out misses")
    st.dataframe(table("largest_misses")[["title", "actual_price", "predicted_price", "absolute_error"]],
                 hide_index=True)
