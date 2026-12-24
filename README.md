# Iris Flower Prediction with a Random Forest

A small Streamlit app that predicts the species of an Iris flower from four measurements, using a scikit-learn random forest. It is a beginner exercise in training a model, saving it and serving it behind a simple web page.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train_model.py            # trains, prints accuracy, saves iris_model.pkl
streamlit run app.py
```

## What it does

| File | Purpose |
|---|---|
| `train_model.py` | Splits Iris 80/20 with stratification, reports 5-fold cross-validation accuracy on the training split and accuracy on the held-out split, then saves the model |
| `app.py` | Loads the saved model and predicts the species from the four inputs |

The dataset is the classic Iris dataset (150 flowers, 3 species) that ships with scikit-learn. The training script prints the accuracy when you run it; no figure is quoted here because it depends on your scikit-learn version.

## Changes from the first version

- The model used to be trained on all 150 flowers with no held-out data, so its accuracy was never measured. The script now keeps a test split and reports cross-validation and test accuracy.
- The saved model file is no longer committed; `train_model.py` creates it.
- An unrelated Streamlit "hello world" page was removed, and the prediction page is now `app.py`.

The earlier files are preserved on the `original-backup` branch.

## Limitations

Iris is a tiny, clean teaching dataset, so this project shows the workflow, not modelling skill.

## Licence

Released under the [MIT License](LICENSE).
