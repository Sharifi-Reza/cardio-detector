# Cardiovascular Disease Detection with Machine Learning

A notebook that compares regression and classification models on health records of 1,945 patients. It predicts three things: systolic blood pressure, whether a patient has cardiovascular disease, and the patient's blood pressure category.

The data was cleaned and explored in the first part of the project, [cardio-visualization](https://github.com/Sharifi-Reza/cardio-visualization).

## Results

All scores are on a held-out test set of 389 patients (20%).

### Detecting cardiovascular disease

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | **0.751** | 0.774 | 0.688 | 0.728 | **0.819** |
| Linear SVM | **0.751** | 0.771 | 0.693 | 0.730 | 0.818 |
| Decision tree (depth 4) | 0.740 | 0.737 | **0.725** | **0.731** | 0.803 |
| Random forest | 0.738 | **0.777** | 0.646 | 0.705 | 0.815 |
| Naive Bayes | 0.728 | 0.768 | 0.630 | 0.692 | 0.800 |
| Kernel SVM (RBF) | 0.725 | 0.733 | 0.683 | 0.707 | 0.805 |
| KNN (K = 15) | 0.717 | 0.716 | 0.693 | 0.704 | 0.792 |

The simple linear models do as well as the more complex ones. The decision tree finds the most patients with the disease, but it still misses 52 of 189.

### Predicting systolic blood pressure

| Model | Test R² | Cross-validated R² |
| --- | ---: | ---: |
| Decision tree (depth 5) | **0.741** | **0.783** |
| Kernel ridge (RBF) | 0.735 | 0.774 |
| Kernel SVR (RBF) | 0.728 | 0.774 |
| Linear regression | 0.725 | 0.764 |
| Ridge | 0.725 | 0.764 |
| Elastic net | 0.725 | 0.766 |
| LASSO | 0.723 | 0.766 |

The notebook picks kernel ridge as the final model, because its predictions change smoothly instead of in steps. It predicts too low for patients with very high blood pressure.

### Predicting the blood pressure category

Four categories: normal, elevated, hypertension stage 1 and hypertension stage 2.

| Model | Accuracy | Macro F1 | Log loss |
| --- | ---: | ---: | ---: |
| Logistic regression (multinomial) | **0.758** | **0.579** | **0.630** |
| CatBoost | **0.758** | 0.575 | 0.682 |
| LightGBM | 0.738 | 0.560 | 0.796 |
| Decision tree (depth 5) | 0.735 | 0.565 | 0.871 |
| SVM (RBF) | 0.735 | 0.555 | 0.655 |
| Logistic regression (one-vs-rest) | 0.725 | 0.531 | 0.653 |
| XGBoost | 0.717 | 0.545 | 0.817 |
| KNN (K = 7) | 0.689 | 0.506 | 2.385 |
| AdaBoost | 0.686 | 0.405 | 1.345 |

No model recognizes the "elevated" category. It has only 73 patients, 15 of them in the test set, which is why macro F1 is much lower than accuracy.

## Limitations

- **Blood pressure category as an input.** The column `bp` is itself a coarse blood pressure category, and it stays in the inputs when the notebook predicts systolic pressure and the four categories. Those two results are therefore higher than they would be from the other health data alone.
- **Tree depth.** The depth of the disease-detection tree was chosen on the test set, so its scores are slightly optimistic.
- **Preparation before the split.** Missing values were filled in on the whole dataset before splitting it, and so was the scaling for the first two tasks.
- **Scope.** This is a course project on one small dataset, not a diagnostic tool.

## Run it

```bash
pip install notebook pandas numpy matplotlib seaborn "scikit-learn<1.8" xgboost lightgbm catboost
jupyter notebook assignment2.ipynb
```

The notebook uses a logistic regression option that scikit-learn removed in version 1.8, so it needs an older version.

## Files

| File | Contents |
| --- | --- |
| `assignment2.ipynb` | All models, charts and discussion |
| `cardio_cleaned_hw1.csv` | Cleaned data with the continuous columns standardized |
| `cardio_imputed_unscaled_hw2.csv` | The same data in original units, used for the blood pressure categories |

## Context

Course project for Applied Data Science (2026) at Sharif University of Technology.

**Author:** Mohammadreza Sharifi · [github.com/Sharifi-Reza](https://github.com/Sharifi-Reza)
