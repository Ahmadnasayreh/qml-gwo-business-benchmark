# Datasets

The four datasets are publicly available and are not redistributed in this repository. Download
them from their original providers and place them as follows (original file names, one folder per
dataset):

| Dataset | Source | Path | Target (positive class) |
|---|---|---|---|
| Bank Customer Churn | Kaggle, *Bank Customer Churn Prediction* | `data/Bank Customer Churn Prediction/Bank Customer Churn Prediction.csv` | `churn` (1) |
| Bank Marketing | UCI Machine Learning Repository, *Bank Marketing* (Moro, Rita & Cortez), https://doi.org/10.24432/C5K306 | `data/bank-marketing-uci/bank.csv` | `y` ("yes") |
| HR Promotion | Kaggle / Analytics Vidhya, *HR Analytics: Employee Promotion* | `data/HR Analytics Employee Promotion Data/train.csv` | `is_promoted` (1) |
| Loan Approval | Analytics Vidhya, *Loan Prediction Problem* | `data/Loan Prediction Problem Dataset/train_u6lujuX_CVtuZ9i.csv` | `Loan_Status` ("Y") |

* Bank Marketing is the semicolon-separated `bank.csv` (4,521 records, 10% sample of the
  collection), not `bank-full.csv` or `bank-additional-full.csv`. The `duration` attribute is
  removed because it is known only after the call ends.
* Identifier columns (`customer_id`, `employee_id`, `Loan_ID`) are removed.
* Only the labelled training files are used. The competition test files of HR Promotion and Loan
  Approval have no target column; all evaluation is nested cross-validation.
* To keep the data elsewhere, set `data_root` in `configs/full.yaml` (command line) or `DATA_ROOT`
  in the settings cell of Notebooks A and B.
