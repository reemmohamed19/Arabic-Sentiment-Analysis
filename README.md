# Arabic-Sentiment-Analysis

Arabic sentiment classification using deep learning and BERT fine-tuning.

Re-implementation of *"How to Fine-Tune BERT for Text Classification?"* (Sun et al., 2019) on the **HARD** Arabic hotel-reviews dataset,
using **AraBERT v0.2**. Deep Learning course project, Faculty of Computers & Artificial Intelligence, Capital University.

## Data
| What | Link |
|---|---|
| Dataset folder (team) | https://drive.google.com/drive/folders/1S4-EUeDA26ow5i83dhkSaWvvtu0EtG0z?usp=sharing |
| **Cleaned, de-duplicated and split data used for the experiments** (`train.csv`, `val.csv`, `test.csv`, 103,722 reviews, 70/15/15) | https://drive.google.com/drive/folders/1ggDoLT53VerBveegELVP7OgKWuKg444E |
| Original source: HARD, `balanced-reviews.txt` (Elnagar et al., 2018) | https://github.com/elnagara/HARD-Arabic-Dataset |

The experiments use the **cleaned split**, not the raw file: notebook `01_preprocessing_eda.ipynb` removes empty reviews, texts with conflicting labels
and duplicates (on normalized text), then makes a stratified 70/15/15 split with leakage checks. Running notebook 01 re-creates exactly the same files.

## Results (test set, 15,559 reviews)
| Model | Test error rate (%) | Accuracy (%) | Macro-F1 |
|---|---|---|---|
| Paper: BERT-FiT, IMDb (English) | 5.40 | 94.60 | - |
| Paper: BERT-FiT, Yelp P. (English) | 2.28 | 97.72 | - |
| BiLSTM baseline (HARD) | 5.80 | 94.20 | 0.9420 |
| **AraBERT, BERT-FiT (HARD)** | **3.80** | **96.20** | **0.9620** |

## Bonus: improving the model
We continued pre-training AraBERT on the training reviews (masked language model) before fine-tuning (**BERT-ITPT-FiT**),
and compared it with our original model (**BERT-FiT**) on the same split, with 3 seeds each (42, 43, 44). The decision was made on the validation set.

| Model | Mean val error % | Test error % (mean ± std) | Accuracy % | Macro-F1 |
|---|---|---|---|---|
| BERT-FiT (original) | 3.62 | 3.78 ± 0.04 | 96.22 | 0.9622 |
| **BERT-ITPT-FiT (modified)** | **3.48** | **3.71 ± 0.04** | **96.29** | **0.9629** |

Details: [docs/bonus_itpt.md](docs/bonus_itpt.md).

## Project parts
| Part | Notebook | Details |
|---|---|---|
| Preprocessing & EDA | `notebooks/01_preprocessing_eda.ipynb` | [docs/preprocessing_eda_arabert.md](docs/preprocessing_eda_arabert.md) |
| Bonus: further pre-training (ITPT) | `notebooks/04_bonus_itpt.ipynb` | [docs/bonus_itpt.md](docs/bonus_itpt.md) |
| BiLSTM baseline & experiments | `notebooks/02_bilstm_baseline.ipynb` | BiLSTM baseline and controlled hyperparameter experiments (`results/baseline/`, `results/experiments/`) |
| AraBERT fine-tuning | `notebooks/03_arabert_finetune.ipynb` | [docs/preprocessing_eda_arabert.md](docs/preprocessing_eda_arabert.md) |

The trained AraBERT model (~540 MB) is on Google Drive: [results/arabert/model](https://drive.google.com/drive/folders/15Vdhaegg1c8cbog5tRKXgF74e1J2DNQP).

## Repository layout
```
notebooks/        Jupyter notebooks (run on Google Colab / locally)
src/finetune.py   shared training code used by notebooks 03 and 04
src/baseline.py   BiLSTM model and prediction helpers (used by app.py)
src/evaluation.py evaluates both models on the same test set
app.py            Streamlit demo
tests/            quick sanity tests: python -m pytest tests -q
data/processed/   small summary tables (the big split files are on Drive)
results/          figures, metrics, training curves, confusion matrix, predictions
docs/             detailed write-up of each part
```

## How to run
1. Copy the repository to `MyDrive/projectall` on Google Drive (the `src/` folder must be there).
2. Run `01_preprocessing_eda.ipynb` (CPU): downloads HARD and writes `data/processed/{train,val,test}.csv`.
3. Run `02_bilstm_baseline.ipynb` (CPU or GPU): trains the BiLSTM baseline and controlled experiments, and writes `results/baseline/baseline_metrics.json`.
4. Run `03_arabert_finetune.ipynb` on a **T4 GPU** (about 40 minutes).
5. Bonus: run `04_bonus_itpt.ipynb` on a **T4 GPU** (about 30 minutes of further pre-training + 6 runs of about 40 minutes; finished runs are skipped).
6. Evaluation (CPU, a few seconds): from the repository root run `python src/evaluation.py`, then `notebooks/05_evaluation.ipynb`. Results go to `results/evaluation/`.

### Demo app (bonus)
1. `pip install -r requirements.txt`
2. Download the trained AraBERT folder from [Google Drive](https://drive.google.com/drive/folders/15Vdhaegg1c8cbog5tRKXgF74e1J2DNQP) into `results/arabert/model/`
   (it must contain `classifier_state.pt`, `meta.json` and the tokenizer files). The BiLSTM model is already in `results/baseline/`.
3. From the repository root: `streamlit run app.py`

### Tests
`python -m pytest tests -q` (no GPU or internet needed).

## Team contributions
| Member | Contribution |
|---|---|
| **Reem Mohamed** | Repository setup, dataset choice and link, EDA and preprocessing (notebook 01) |
| **Basant Mohamed** | AraBERT fine-tuning and test evaluation (notebook 03, `src/finetune.py`), docs |
| **Tasneem Khaled** | AraBERT fine-tuning (notebook 03); bonus: further pre-training with 3 seeds (notebook 04, `docs/bonus_itpt.md`) |
| **Syada Nabil** | BiLSTM baseline, controlled hyperparameter experiments (notebook 02, `src/baseline.py`) |
| **Radwa Elmaghawry** | Evaluation and error analysis of both models (`src/evaluation.py`, notebook 05); Streamlit demo (`app.py`) |
| **Sondos khaled** | Report&presentation |_

## References
* Sun, C., Qiu, X., Xu, Y., Huang, X. (2019). How to Fine-Tune BERT for Text Classification? arXiv:1905.05583.
* Elnagar, A., Khalifa, Y.S., Einea, A. (2018). Hotel Arabic-Reviews Dataset Construction for Sentiment Analysis Applications. Springer.
* Antoun, W., Baly, F., Hajj, H. (2020). AraBERT: Transformer-based Model for Arabic Language Understanding.
