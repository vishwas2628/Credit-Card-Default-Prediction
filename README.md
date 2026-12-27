# Credit card payment default prediction

This project asks: **using a client's credit and repayment history through September 2005, which clients are most likely to default on their next payment?** It is a supervised binary classification exercise on 30,000 historical clients, not a production lending system.

## Data

`acme_bank_data_v2.csv` contains a local version of the [UCI Default of Credit Card Clients dataset](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients) by I-Cheng Yeh. The target is `default payment next month` (`1` = default, `0` = no default). The accompanying `acme_bank_data_dictionnary.csv` describes the columns. Some input values are missing in the local CSV; the target is complete.

## Run

From this repository's root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name credit-default --display-name "Credit Default"
jupyter lab
```

Open `Credit_card_default_prediction.ipynb`, choose the `Credit Default` kernel, and run all cells from the top. The notebook expects `acme_bank_data_v2.csv` in the current working directory.

## Method and result

The notebook excludes the client ID and demographic columns from its model inputs. It uses a stratified 60% training, 20% validation, and 20% test split. Pipelines learn missing-value medians from training data only. It compares a no-skill baseline, logistic regression, and a random forest, then selects a candidate by validation average precision before evaluating it once on the held-out test set.

In a clean run with the included CSV, validation selected the random forest. Test average precision was **0.543** versus a no-skill reference of about **0.221**. If a hypothetical reviewer examines the highest-risk 10% of the 6,000 test clients, the model flags 600: **410** actually defaulted and **190** did not. It misses **917** of the **1,327** actual defaults. The 10% capacity is illustrative, and these historical scores do not establish future performance, fair treatment, or suitability for real credit decisions.

