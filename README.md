# Banana Quality Classifier

[![CI](https://github.com/adrianasofiaespinoza/banana-quality-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/adrianasofiaespinoza/banana-quality-classifier/actions/workflows/ci.yml)

Predicts the commercial quality class (1 = extra, 4 = reject) of a banana tier from its color and
size, with k-Nearest Neighbors and Random Forest, and lets you try the model in a Streamlit app.

**Live demo:** https://banana-quality-classifier.streamlit.app/

<p>
  <img src="docs/predict.png" alt="The app predicting the quality class of a new banana tier" width="49%">
  <img src="docs/data.png" alt="Charts of the number of tiers per class and finger length by class" width="49%">
</p>

## The problem

Banana tiers (small bunches) are graded by hand into four quality classes. The question is
whether a model can do the same job from a few simple measurements: the average **R**, **G** and
**B** color of photos of the tier and the length of its top middle finger.

## Results

Test set of 39 tiers (20% of the data, stratified):

| Model | Test accuracy |
|---|---|
| k-NN, k = 5 | 74.4% |
| k-NN, k = 3 (chosen with repeated cross-validation, used in the app) | 76.9% |
| Random Forest | 87.2% |

- Finger length is by far the most important variable (about 65% of the Random Forest importance);
  R, G and B add about 11–12% each.
- With 39 test tiers, one tier changes the accuracy by about 2.6 points, so the gap between the
  two k-NN models is not meaningful.

## How it works

1. **One row per tier.** The 1,164 rows are 194 tiers photographed from 6 sides. The color is
   averaged over the 6 views, so photos of the same tier never end up in both the training and
   the test set (no data leakage).
2. **Scaling.** k-NN uses distances, so the features are standardized; otherwise `size` (in mm)
   would dominate the color values.
3. **Choosing k.** Repeated stratified cross-validation on the training set only.
4. **Comparison** with a Random Forest and its feature importances.

The whole analysis, with charts and explanations, is in
[`Banana_Quality_Classification_kNN.ipynb`](Banana_Quality_Classification_kNN.ipynb). The trained
scaler and k-NN model are saved in `knn_banana_model.pkl` and loaded by the app.

## The app

`app.py` is a Streamlit app with two tabs: the data (classes, measurements and charts) and a form
to enter the measurements of a new tier. It shows the predicted class and how many of the 3
nearest tiers in the training data belong to each class.

## Run it locally

Requirements: Python 3.12.

```bash
git clone https://github.com/adrianasofiaespinoza/banana-quality-classifier.git
cd banana-quality-classifier
pip install -r requirements.txt
streamlit run app.py
```

Tests and lint:

```bash
pip install pytest ruff
pytest -q        # dataset checks, the saved model's test accuracy and an app test
ruff check .
```

## Project structure

```
app.py                                    Streamlit app
Banana_Quality_Classification_kNN.ipynb   analysis and model training
banana_features.csv                       dataset (color and size features)
knn_banana_model.pkl                      trained scaler + k-NN model
tests/                                    pytest tests
docs/                                     screenshots
.streamlit/config.toml                    app theme
```

## Tech stack

Python, pandas, scikit-learn, matplotlib, seaborn, Streamlit, pytest, Ruff, GitHub Actions.

## Data

*Tier-based Dataset: Musa-Acuminata Banana Fruit Species*, Piedad, E. Jr. et al., Mendeley Data,
V2 (2018), [doi:10.17632/zk3tkxndjw.2](https://doi.org/10.17632/zk3tkxndjw.2), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The tiers come from a plantation in
the Philippines and were graded by an expert of the Department of Agriculture.

## My role

Individual class project: data preparation, analysis, model training and evaluation, and the
Streamlit app.
