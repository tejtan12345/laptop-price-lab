# Laptop Price Lab

An internship portfolio project that estimates the listed price of a laptop in Algeria from its hardware and condition. It includes a reproducible ML benchmark, an executed analysis notebook, a Streamlit estimator, and a two-page Power BI report kit.

**Histogram Gradient Boosting won the comparison.** On 1,639 held-out listings, its mean absolute error was **19,900 DZD**, down **62.7%** from the median-price baseline. Test RMSE was 34,761 DZD and R² was 0.784. [Run metrics](data/metrics.json)

## Run it

Open a terminal in this folder. The model and report exports are included, so the estimator can start without training.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Open [analysis.ipynb](analysis.ipynb) for the charts, worked feature-engineering examples, leaderboard, and error analysis. Follow the [Power BI guide](powerbi/README.md) to import the prepared tables and build the two report pages in Desktop.

To reproduce the run, execute `.venv\Scripts\python.exe train.py`. The trainer downloads the pinned source revision on its first run. An existing copy can be passed with `--source path/to/laptops_specs.parquet`.

## Data and experiment

The public bitsnaps laptop dataset contains **8,835** historical records from Algerian public sources. The cleaning step retained **8,141** listings across 7,845 normalized titles. It excluded 510 records with missing titles or reported prices outside 5,000–2,000,000 DZD and removed 184 duplicate title, price, and spec combinations. The price floor addresses placeholder prices such as 1 DZD. Many retained listings have unknown condition. The app supports new, used, and unknown condition. Source dataset license is Apache 2.0. [Dataset and source attribution](https://huggingface.co/datasets/bitsnaps/laptops_specs)

The split keeps equivalent normalized titles together. The fit set has 5,198 rows, the calibration set 1,304, and the test set 1,639. Candidates were tuned on four grouped folds within the fit set, with preprocessing inside each fold. Average validation MAE determined the winner before test evaluation. The titles are used for grouping, display, and duplicate checks. The model inputs are the specs and reported condition.

| Candidate | Grouped CV MAE |
| --- | ---: |
| **Histogram Gradient Boosting** | **19,605 DZD** |
| Random Forest | 21,055 DZD |
| Ridge | 21,175 DZD |
| Extra Trees | 21,512 DZD |
| K-nearest neighbors | 25,448 DZD |
| Median baseline | 54,815 DZD |

## Feature engineering

| Input | Derived fields |
| --- | --- |
| `Intel Core i5-12450H` | CPU family `i5` and generation `12` |
| `NVIDIA RTX 3050` | GPU family `rtx3` |
| NVMe flag and SSD/HDD flags | Storage type such as `nvme` or `ssd+hdd` |
| `1920 × 1080`, 15.6-inch display | 2.07 megapixels and about 141 pixels per inch |
| 512 GB storage, 16 GB RAM | Storage-to-RAM ratio of 32 |

Tuning the winning model family with normalized raw specs alone produced **21,616 DZD** CV MAE. Adding engineered features lowered it to **19,605 DZD**, a **9.3%** improvement on the same folds. Storage capacity, CPU family, and GPU memory led the held-out permutation importance ranking. Correlated features can share or substitute for predictive signal. [Feature ablation](powerbi/feature_ablation.csv)

## Where it struggles

Premium listings above 150,000 DZD had **38,286 DZD** MAE and were underestimated by **21,566 DZD** on average. Budget listings had **10,750 DZD** MAE. The 90% target price range covered **90.4%** overall and **71.3%** in the premium segment.

Two large misses were an HP EliteBook 840 G3 listed at 450,000 DZD and an MSI Stealth 18 AI Studio listed at 50,000 DZD. Those prices are unusual within the dataset, and their listings lack recognized GPU details. The published errors retain both entries. Different titles may still describe the same laptop, and the source lacks a time field for a forward-looking evaluation. The estimates reflect this historical market sample. [Largest misses](powerbi/largest_misses.csv)

## Project files

- `train.py` prepares the data, compares models, calibrates the range, and writes the report exports.
- `features.py` contains the shared training and inference transformations.
- `analysis.ipynb` presents the data, experiment, and results.
- `app.py` provides the estimator, three same-brand comparable listings, the market explorer, and model performance views.
- `data/` contains the trained model and run metadata.
- `powerbi/` contains the processed listings, test predictions, comparison tables, DAX measures, report theme, and page setup.
