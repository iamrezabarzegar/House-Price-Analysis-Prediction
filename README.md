# House Price Analysis and Prediction

A September 2025 personal project that explores housing prices and evaluates a Random Forest regression on a filtered dataset.

## Workflow

The Python script loads `housePrice.csv`, normalizes column names, coerces numeric fields, and fills missing values with medians or the most frequent address. It combines parking, warehouse, and elevator into an amenity score. It then applies sequential 1.5×IQR filtering and plots price distributions and relationships with property features.

The standalone model uses area, room count, the amenity score, and one-hot address fields. The [notebook](House_Price_Analysis_%26_Prediction_A_Data_Science_Project_Reza_Barzegar.ipynb) also includes the three individual amenities. Both models predict `Price` using 100 trees and compute MAE and R² on a random 20% split with seed 42. The archived charts show wider error dispersion among more expensive properties. The archived numeric scores and original input CSV are unavailable.

Imputation and address encoding use the full table before splitting, and observed price helps select the retained rows. The evaluation describes the filtered cohort under that preprocessing setup.

## Run

Install the dependencies, place your compatible `housePrice.csv` in the working directory, and run the script.

```sh
python -m pip install pandas numpy matplotlib seaborn scikit-learn
python main.py
```

Include the `Area`, `Price`, `Room`, and `Address` columns and provide the amenity fields `Parking`, `Warehouse`, and `Elevator` where available. To obtain an arithmetic amenity count, encode the flags as numeric 0/1 values.

## Report

[Project report (PDF)](docs/House%20Price%20Analysis%20-%20Project%20Report.pdf) · [Word version](docs/House%20Price%20Analysis%20-%20Project%20Report.docx)

## License

This project is licensed under the MIT License.
