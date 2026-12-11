# House Price Analysis and Prediction

A Python workflow that cleans a housing listings table, explores how price relates to area, rooms and amenities, and trains a 100-tree Random Forest to predict price. I built it in September 2025. Reviewing it in 2026, I found that its evaluation lets the test rows shape the preprocessing, so this README documents both what the workflow does and why its scores should be read with care.

![Actual against predicted price for the test rows of the archived run, with the equality line dashed; points spread out above about 4 × 10^9](docs/images/archived-actual-vs-predicted.png)

*Actual against predicted prices from the archived run in the notebook. Both axes are in the dataset's own price units (×10¹⁰). The dashed line marks a perfect prediction.*

## What it does

```mermaid
flowchart LR
    A[housePrice.csv] --> B[Clean: PascalCase names,<br/>numeric coercion,<br/>median and mode imputation]
    B --> C[Features: amenity Score,<br/>PricePerArea]
    C --> D[1.5 × IQR filter,<br/>column by column]
    D --> E[Summaries and plots]
    D --> F[One-hot Address,<br/>80/20 split, seed 42]
    F --> G[Random Forest,<br/>100 trees]
    G --> H[MAE, R², actual vs predicted plot]
```

`main.py` runs the whole chain in one go:

1. **Load and clean.** It reads `housePrice.csv`, converts the column names to PascalCase, turns `Area`, `Price`, `Price(USD)`, `Room`, `Parking`, `Warehouse` and `Elevator` into numbers (unreadable values become missing), and fills missing numbers with the column median and a missing `Address` with the most frequent address.
2. **Engineer features.** `Score` is the sum of `Parking`, `Warehouse` and `Elevator`, and `PricePerArea` is `Price / Area`.
3. **Filter outliers.** For each numeric column in turn, it keeps the rows within 1.5 interquartile ranges of the quartiles, $Q_1 - 1.5\ \mathrm{IQR} \le x \le Q_3 + 1.5\ \mathrm{IQR}$.
4. **Explore.** It prints summary statistics, the five addresses with the largest mean area, the mean price by room count and a room-by-parking table, and draws an area-price scatter, a score-price scatter, a price histogram and a pair plot.
5. **Model.** It one-hot encodes `Address`, uses `Area`, `Room`, `Score` and the address columns to predict `Price`, splits the rows 80/20 at random (seed 42), fits a `RandomForestRegressor` with 100 trees (seed 42) and reports the mean absolute error and $R^2$ on the test rows.

The notebook runs the same steps with one difference in the model: it also passes the three amenity flags as separate inputs.

| Item | `main.py` | Notebook |
|---|---|---|
| Inputs shared by both | area, room count, amenity score, one-hot address | area, room count, amenity score, one-hot address |
| Separate amenity flags | not used | parking, warehouse, elevator |
| Target | `Price` | `Price` |
| Forest and split | 100 trees, random 80/20 split | 100 trees, random 80/20 split |
| Seed | 42 for the split and the forest | 42 for the split and the forest |
| Scores | MAE and $R^2$ | MAE and $R^2$ |

The two scores are

$$\mathrm{MAE} = \frac{1}{n}\sum_{i=1}^{n}\left|y_i - \hat{y}_i\right|, \qquad R^2 = 1 - \frac{\sum_i \left(y_i - \hat{y}_i\right)^2}{\sum_i \left(y_i - \bar{y}\right)^2},$$

where $\bar{y}$ is the mean price of the test rows.

## Archived results

The notebook keeps five charts from my September 2025 run. The input CSV and the printed scores were not kept, so I cannot recompute the MAE or $R^2$ of that run, and I do not quote any.

<img src="docs/images/archived-area-vs-price.png" alt="Scatter of price against area: price tends to rise with area between about 40 and 180 area units, with wide spread" width="49%"> <img src="docs/images/archived-price-distribution.png" alt="Histogram of price with a smoothed density: most prices fall below 4 × 10^9 and the distribution has a long right tail" width="49%">

*Left: price against area after filtering. Right: distribution of price, which is skewed to the right.*

- **Area and price.** Larger properties generally cost more, but at a given area the price varies by more than a factor of ten, so area alone explains only part of it.
- **Errors grow with price.** In the actual-against-predicted chart at the top, cheap properties sit close to the dashed line, while above about 4 × 10⁹ the predictions scatter widely and mostly fall below it: the model underprices the most expensive properties.
- **The filter removed every room count but two.** In the pair plot, `Room` takes only the value 2. When both quartiles of a column are equal, the interquartile range is zero and the filter keeps only that one value, so the model never saw a property with another room count.

<img src="docs/images/archived-pair-plot.png" alt="Pair plot of Area, Room, Price and Score; the Room column contains only the value 2 and Score is mostly 1" width="70%">

*Pair plot of the filtered table. Room count is 2 for every remaining row.*

## Evaluation audit

Two choices in the code let information from the test rows into the model before it is scored:

- **Preprocessing before the split.** The medians, the most frequent address and the one-hot address columns are computed on the full table, test rows included. Scikit-learn's guidance is to split first and fit every preprocessing step on the training rows only.
- **Filtering on the target.** The interquartile filter runs on `Price` and `Price(USD)` before the split, so which properties can be tested depends on their observed prices. Any score therefore describes a cohort selected partly by its prices, not new listings.

For a sound evaluation I would split first, learn imputation, encoding and any outlier bounds from the training rows, keep the target out of row selection, and report MAE and $R^2$ together with the number of rows kept, a simple baseline such as the median price, and the error by price range.

## Running it

```bash
python -m pip install -r requirements.txt
python main.py
```

Put a `housePrice.csv` next to `main.py`. It needs the columns `Area`, `Room`, `Price`, `Address` and, where available, `Parking`, `Warehouse`, `Elevator` and `Price(USD)`. Encode the amenity flags as 0 and 1 to get a count in `Score`: with `True`/`False` values, pandas adds them as Booleans and the score saturates at 1, which matches the archived score-price chart, where `Score` takes only the values 0 and 1. The script prints its summaries and opens each chart in turn. On 11 December 2026 I checked that it still runs from start to finish with the current versions of these libraries (Python 3.11, pandas, scikit-learn 1.x), using a made-up table of the same shape; those numbers mean nothing and are not reported here.

[The notebook](House_Price_Analysis_%26_Prediction_A_Data_Science_Project_Reza_Barzegar.ipynb) explains each step and holds the archived charts.

## Project layout

```
main.py                     the complete workflow
House_Price_Analysis_&_Prediction_A_Data_Science_Project_Reza_Barzegar.ipynb   notebook with explanations and the archived charts
requirements.txt            Python dependencies
docs/                       project report (PDF and Word) and README images
LICENSE                     MIT license
```

## Limitations

- The original CSV and the printed scores are not in the repository, so the archived run cannot be reproduced or scored.
- The evaluation has the two leaks described above, and the room filter leaves a single room count.
- The currency and area units of the dataset are not recorded. The script prints the MAE with a dollar sign, but `Price` is in the dataset's own currency, not dollars.
- `PricePerArea` and `Price(USD)` are computed or filtered but never used as model inputs.

## Report

[Project report (PDF)](docs/House%20Price%20Analysis%20-%20Project%20Report.pdf) · [Word version](docs/House%20Price%20Analysis%20-%20Project%20Report.docx)

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

---

Reza Barzegar, B.Sc. student in Mechanical Engineering, Sharif University of Technology
