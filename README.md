# GlucoLens

## Quick start

Unzip the project and open **GlucoLens.html** in Chrome, Edge or Firefox. It includes the trained model, four-feature data and charts. No server, account or internet connection is needed for the offline dashboard. Inputs stay in browser memory. Use fictional examples only.

1. Select **Load example** and switch between examples 1 and 3. The model score changes from 3.7% to 87.6%. Try moving just the glucose slider.
2. Open **Dataset**. Select Diabetes and Test set. Choose **Try record** for record 7. The model missed a positive case. Editing any input removes the comparison with that original label.
3. Open **Model performance**. The model classified 109 of 154 held-out rows correctly, compared with 100 if it always predicted negative. It detected 28 of 54 positives and missed 26. It incorrectly flagged 19 of 100 negative records.

## Rerun training

In [Google Colab](https://colab.research.google.com/), use File → Upload notebook and select **GlucoLens.ipynb**, then choose Runtime → Run all. The data are embedded. In section 5, change the example values to explore another case. The last section exports a JSON model.

To train locally with Python 3.11 or newer, open a terminal in this folder and run the following commands.

```sh
python -m pip install -r requirements.txt
python train.py
```

The script reads diabetes.csv, prints the evaluation and overwrites glucolens_model.json in the current folder. The dashboard contains its own snapshot of the model. Training a changed model does not automatically update the HTML.

## Data and method

The [NIDDK Pima Indians Diabetes Database](https://higgi13425.github.io/medicaldata/reference/diabetes.html) includes women of Pima heritage aged 21 and older. The [source copy](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv) contains nine columns. This project retains five.

| CSV field | Meaning |
|---|---|
| Glucose | Two-hour plasma glucose from an oral glucose tolerance test (mg/dL) |
| BMI | Body mass index (kg/m²) |
| Age | Age in completed years |
| BloodPressure | Diastolic blood pressure (mmHg) |
| Outcome | Recorded diabetes label, 1 for yes and 0 for no |

The first four fields are inputs. Outcome is used only as the training and evaluation label. Measurement zeros are missing values. Of 768 records, 44 have at least one missing input. The split keeps 614 records for training and 154 for testing, stratified by outcome with seed 42. Median imputation and standardization are fitted inside each training fold. The model is a regularized logistic regression with a 0.50 decision threshold. The dashboard shows smoothed group distributions using available nonzero observations from the full dataset. Input limits are the study's nonzero ranges.

**Educational use only.** This model has limited recall and has not been clinically validated. It cannot diagnose or exclude diabetes. Its score does not establish a person's risk of future disease. Clinical diagnosis requires appropriate [medical testing](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis).

The HTML includes the Inter typeface and its SIL Open Font License.
