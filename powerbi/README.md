# Power BI report kit

The two main tables are `listings.csv` for market exploration and `test_predictions.csv` for held-out performance. Each table has one row per retained listing. Keep the tables independent and use each page's own fields for slicers. All monetary values use Algerian dinars (DZD).

## Import and validate

1. In Power BI Desktop, use **Get data → Text/CSV** to import `listings.csv`, `test_predictions.csv`, `model_comparison.csv`, and `feature_ablation.csv`. Use those exact table names.
2. In Power Query, set `listing_id` to Whole Number and `interval_covered` to True/False. Set prices, errors, and CV metrics to Decimal Number. Select English (United States) as the conversion locale if Desktop expects a decimal comma.
3. Open DAX Query View, paste `measures.dax`, and run the query. Check the rows and KPI values against `../data/metrics.json`. Use **Update model with changes** or add the measures individually through **New measure**. Format both improvement and coverage as percentages.
4. Import `Laptop Price Lab.json` through **View → Themes → Browse for themes**.

## Page 1 · Market explorer

| Visual | Fields |
| --- | --- |
| Cards | Listing Count, Median Listing Price |
| Slicers | brand, condition, actual_price (Between) |
| Horizontal bar | brand and Median Listing Price |
| Column charts | ram_gb and cpu_family, each by Median Listing Price |
| Detail table | title, ram_gb, storage_gb, gpu_family, actual_price |

## Page 2 · Model performance

| Visual | Fields |
| --- | --- |
| Cards | Test Listings, MAE, Baseline MAE, MAE Improvement, Interval Coverage |
| Scatter | actual_price on X, predicted_price on Y, listing_id in Values, price_band in Legend |
| Matrix | price_band as rows with Test Listings, MAE, Mean Signed Error and Interval Coverage |
| Horizontal bar | model and cv_mae from model_comparison, sorted by CV MAE ascending |
| Table | title, actual_price, predicted_price, signed_error and absolute_error, sorted by absolute_error descending |
| Slicers | brand and price_band from test_predictions |

The model and feature comparison tables describe training-time cross-validation. They remain independent of the holdout slicers. The held-out scatter needs a unique listing ID in Values so Power BI draws individual listings.

Supporting exports include `feature_importance.csv`, `price_segment_errors.csv`, and `largest_misses.csv`.

[Microsoft Text/CSV connector](https://learn.microsoft.com/en-us/power-query/connectors/text-csv) · [DAX Query View](https://learn.microsoft.com/en-us/power-bi/transform-model/dax-query-view) · [Scatter charts](https://learn.microsoft.com/en-us/power-bi/visuals/power-bi-visualization-scatter)
