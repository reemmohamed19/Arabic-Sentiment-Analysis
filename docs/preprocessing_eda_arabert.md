# Arabic Hotel-Review Sentiment Analysis: Preprocessing, EDA and AraBERT Fine-Tuning

Re-implementation of the **BERT-FiT** setting of *"How to Fine-Tune BERT for Text Classification?"* (Sun et al., 2019)
with **AraBERT v0.2** on the **HARD** Arabic hotel-reviews dataset.

Deep Learning course project, Faculty of Computers & Artificial Intelligence, Capital University.
This page documents **my part** of the team project: data preprocessing and EDA, and the AraBERT fine-tuning.

> **Author:** Basant Mohmed
> **Full project on Google Drive** (all notebooks, data, figures, results and the trained model):
> https://drive.google.com/drive/folders/1KW7zb2JRx_-rnzU4-GkarS1FG884zcdU

### Headline result
| Model | Test accuracy | Test error rate | Macro-F1 |
|---|---|---|---|
| **AraBERT v0.2 (BERT-FiT, paper settings)** | **96.20%** | **3.80%** | **0.9620** |
| BiLSTM baseline (team) | 94.20% | 5.80% | 0.9420 |

AraBERT makes **about 34% fewer errors** than the baseline (3.80% vs 5.80%) on the same 15,559 test reviews.

---

## Contents
1. [Dataset](#1-dataset)
2. [Repository layout](#2-repository-layout)
3. [Preprocessing and EDA (notebook 01)](#3-preprocessing-and-eda-notebook-01)
4. [AraBERT fine-tuning (notebook 03)](#4-arabert-fine-tuning-notebook-03)
5. [Results](#5-results)
6. [How to run](#6-how-to-run)
7. [References](#references)

---

## 1. Dataset
**HARD, Hotel Arabic-Reviews Dataset** (Elnagar, Khalifa, Einea, 2018), file `balanced-reviews.txt`:
https://github.com/elnagara/HARD-Arabic-Dataset. Notebook 01 downloads it automatically, so the dataset is **not** stored in this repo.

* Binary sentiment: rating 4-5 → positive (1), rating 1-2 → negative (0). The balanced file has no rating 3.
* After cleaning and de-duplication: **103,722 reviews**, split **70 / 15 / 15** (train / validation / test), stratified, seed 42.

| Split | Reviews | Negative | Positive |
|---|---|---|---|
| Train | 72,604 | 36,447 | 36,157 |
| Validation | 15,559 | 7,810 | 7,749 |
| Test | 15,559 | 7,811 | 7,748 |
| **Total** | **103,722** | 52,068 | 51,654 |

## 2. Repository layout
```
.
├── notebooks/
│   ├── 01_preprocessing_eda.ipynb   download, cleaning, de-duplication, EDA, stratified split, leakage checks
│   └── 03_arabert_finetune.ipynb    AraBERT fine-tuning with the paper's settings, test evaluation, error analysis
├── src/
│   └── finetune.py                  shared code: data loading, head+tail truncation, model, layer-wise LR,
│                                    slanted triangular schedule, training loop, metrics, plots
├── tests/
│   └── test_core.py                 quick sanity tests (no GPU, no internet)
├── data/processed/                  small summary tables from notebook 01 (the big split CSVs are git-ignored)
├── results/
│   ├── figures/                     EDA figures (notebook 01)
│   ├── arabert/                     training curves, confusion matrix, metrics, history,
│   │                                test predictions, errors by rating (notebook 03)
│   ├── runs/                        per-run JSON record
│   └── comparison_table.csv         paper vs baseline vs AraBERT
├── requirements.txt
└── .gitignore
```
Notebook numbers follow the team project (02 = BiLSTM baseline, 04 = bonus, 05 = demo, written by other members).
The notebooks are stored **with their outputs**, so all results can be read on GitHub without running anything.

## 3. Preprocessing and EDA (notebook 01)
The order of the steps matters for avoiding data leakage:

1. **Load** the original file (UTF-16, tab separated) and create labels from the rating.
2. **Two cleaned versions of the text**

   | column | cleaning | used by |
   |---|---|---|
   | `bert_text` (light) | remove diacritics (tashkeel) and tatweel, collapse whitespace | AraBERT (its tokenizer was trained on natural text) |
   | `lstm_text` (heavy) | light + unify alef forms (إأآٱ → ا) and ya (ى → ي) + punctuation → space | duplicate detection, BiLSTM baseline |

3. **Duplicates** are found on the heavy-normalized text. Texts that appear with conflicting labels are removed completely; for other duplicates the first copy is kept.
4. **EDA**: rating / label distribution, review length in words and in AraBERT tokens, most frequent words per class, reviews per hotel, a heuristic label-noise check (title contradicting the rating).
5. **Stratified split** 70 / 15 / 15 with seed 42, then an assertion that **no normalized text is shared** between train, validation and test.
6. A dataset summary table in the same layout as Table 1 of the paper.

**Rows after every step** (`data/processed/preprocessing_log.csv`)

| Step | Rows |
|---|---|
| Raw file | 105,698 |
| After removing reviews empty after cleaning (11) | 105,687 |
| After removing texts with conflicting labels (13 texts, 96 rows) | 105,591 |
| After removing duplicates on normalized text | **103,722** |

**Main EDA findings**
* The classes are balanced: 50.2% negative / 49.8% positive.
* Reviews are short: median 16 words; mean 37.2 AraBERT tokens. Only **0.02%** of reviews exceed 512 tokens and 2.34% exceed 128, so head+tail truncation almost never removes text.
* Negative reviews are longer than positive ones (mean 27.9 vs 19.8 words).
* 1,173 hotels; the most reviewed hotel has only 1.25% of the data (median 58 reviews per hotel).
* Label noise: about **0.6%** of reviews have a title that contradicts their star rating (e.g. title "excellent" with rating 2), which limits any classifier.

| Rating & label distribution | Length in AraBERT tokens |
|---|---|
| ![](../results/figures/eda_rating_label_distribution.png) | ![](../results/figures/eda_length_tokens.png) |

| Length in words | Top words per class |
|---|---|
| ![](../results/figures/eda_length_words.png) | ![](../results/figures/eda_top_words.png) |

## 4. AraBERT fine-tuning (notebook 03)
| Setting | Paper | Ours | Reason for a difference |
|---|---|---|---|
| Encoder | BERT-base (12 blocks, 12 heads, 768) | `aubmindlab/bert-base-arabertv02` (same architecture) | Arabic text |
| Classifier | softmax(W h), h = final [CLS] state | the same (no pooler) | |
| Optimizer | Adam (0.9, 0.999) | Adam, weight decay 0 | |
| Learning rate | 2e-5, slanted triangular, warm-up 0.1 | the same (ULMFiT formula, ratio 32) | |
| Layer-wise LR decay | ξ = 0.95 | ξ = 0.95 | |
| Batch size / dropout | 24 / 0.1 | 24 / 0.1 | |
| Epochs | max 4, best on validation | 4, best epoch by validation error rate | |
| Max length | 512, head+tail (128 + 382) | 512, head+tail (128 + 382) | |
| Gradient clipping / fp16 | not stated | 1.0 / on | stability and speed on a free GPU |
| Hardware | 4 × TITAN Xp | 1 × T4 (Colab) | free GPU |

The best epoch is chosen on the validation set; the test set is evaluated **once**, after all choices are made.

**Training log** (1 × T4, ~10 min per epoch, 12,104 steps in total)

| Epoch | Train loss | Val loss | Val error rate | Val macro-F1 |
|---|---|---|---|---|
| 1 | 0.1644 | 0.1519 | 4.33% | 0.9567 |
| 2 | 0.1054 | 0.1359 | 3.62% | 0.9637 |
| **3 (best)** | 0.0848 | **0.1322** | **3.62%** | **0.9638** |
| 4 | 0.0675 | 0.1466 | 3.64% | 0.9636 |

| Training curves | Test confusion matrix |
|---|---|
| ![](../results/arabert/arabert_training_curves.png) | ![](../results/arabert/arabert_confusion_matrix.png) |

## 5. Results
From `results/arabert/arabert_metrics.json` and `results/comparison_table.csv` (test set, 15,559 reviews, evaluated once).

| Model | Dataset | Test error rate (%) | Accuracy (%) | Macro-F1 |
|---|---|---|---|---|
| Paper: BERT-FiT | IMDb (English) | 5.40 | 94.60 | - |
| Paper: BERT-FiT | Yelp P. (English) | 2.28 | 97.72 | - |
| Paper: BERT-ITPT-FiT | IMDb (English) | 4.37 | 95.63 | - |
| Paper: BERT-ITPT-FiT | Yelp P. (English) | 1.92 | 98.08 | - |
| Team: BiLSTM baseline | HARD (Arabic) | 5.80 | 94.20 | 0.9420 |
| **Ours: AraBERT (BERT-FiT)** | **HARD (Arabic)** | **3.80** | **96.20** | **0.9620** |

The paper's rows are on English datasets and are only a rough reference (different language, data and labels).

**Per class (AraBERT, test)**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.9750 | 0.9487 | 0.9617 | 7,811 |
| Positive | 0.9496 | 0.9755 | 0.9624 | 7,748 |

**Error analysis.** 591 errors: 401 false positives and 190 false negatives, so the model leans towards "positive".
By star rating (`results/arabert/errors_by_rating.csv`), mistakes concentrate on the mild ratings, where the text is often mixed:

| Rating | Test reviews | Errors | Error rate |
|---|---|---|---|
| 1 | 2,111 | 76 | 3.60% |
| 2 | 5,700 | 325 | 5.70% |
| 4 | 3,918 | 178 | 4.54% |
| 5 | 3,830 | 12 | 0.31% |

All test predictions with probabilities: `results/arabert/arabert_test_predictions.csv`.

## 6. How to run
**Google Colab (recommended; notebook 03 needs a GPU).**
1. Put this repository in `MyDrive/projectall` (the `src/` folder must be there).
2. Run **01** (CPU). It downloads HARD and writes `data/processed/{train,val,test}.csv`.
3. Run **03** with *Runtime → Change runtime type → T4 GPU* (about 40 minutes).
   Its last cell (comparison table) also reads `results/baseline/baseline_metrics.json` from the team's baseline notebook.

**Locally:** `pip install -r requirements.txt`, then run the notebooks from the `notebooks/` folder (03 needs a CUDA GPU).
Quick code check: `python -m pytest tests -q`.

### Trained model and data
The files below are too large for GitHub and are kept on Google Drive:

| What | Size | Link |
|---|---|---|
| Fine-tuned AraBERT (`classifier_state.pt`, tokenizer, `meta.json`) | ~540 MB | [results/arabert/model](https://drive.google.com/drive/folders/15Vdhaegg1c8cbog5tRKXgF74e1J2DNQP) |
| Processed splits `train.csv`, `val.csv`, `test.csv` | ~56 MB | [data/processed](https://drive.google.com/drive/folders/1ggDoLT53VerBveegELVP7OgKWuKg444E) |
| Whole project folder | | [projectall](https://drive.google.com/drive/folders/1KW7zb2JRx_-rnzU4-GkarS1FG884zcdU) |

To use the model, download the `model` folder into `results/arabert/model/` and load it with `finetune.load_demo_model('results/arabert/model')`.

## References
* Sun, C., Qiu, X., Xu, Y., Huang, X. (2019). How to Fine-Tune BERT for Text Classification? arXiv:1905.05583.
* Elnagar, A., Khalifa, Y.S., Einea, A. (2018). Hotel Arabic-Reviews Dataset Construction for Sentiment Analysis Applications. Springer.
* Antoun, W., Baly, F., Hajj, H. (2020). AraBERT: Transformer-based Model for Arabic Language Understanding.
* Howard, J., Ruder, S. (2018). Universal Language Model Fine-tuning for Text Classification.
