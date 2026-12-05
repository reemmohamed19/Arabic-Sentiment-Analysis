# Bonus: Improving the Model with Further Pre-Training (ITPT)

Notebook: [`notebooks/04_bonus_itpt.ipynb`](../notebooks/04_bonus_itpt.ipynb)

## What we changed
Before fine-tuning, we continued pre-training AraBERT on the **training reviews** with the masked language model task
(15% of the tokens are hidden and the model learns to predict them). Then we fine-tuned it exactly like notebook 03.
The paper calls this **BERT-ITPT-FiT** (within-task further pre-training), and our original model is **BERT-FiT**.

| Setting | Further pre-training |
|---|---|
| Data | training reviews only (72,604), never validation or test |
| Task | masked language model only (no next-sentence prediction: reviews are single short texts) |
| Epochs | 3 (6,807 steps, about 32 minutes on a T4) |
| Batch size / max length | 32 / 128 |
| Learning rate | 5e-5, warm-up 10% |
| MLM loss | 2.65 → 2.26 → 2.10 |

The fine-tuning settings are the same for both models (notebook 03).

## Why it can help
AraBERT was pre-trained on general Arabic text (news, Wikipedia). Hotel reviews use a different vocabulary and a more
informal style. Further pre-training adapts the encoder to this kind of text before it learns the sentiment labels.

## How we compared
* Same data and same 70 / 15 / 15 split for both models.
* Each model trained 3 times with seeds 42, 43 and 44; we report the mean and the standard deviation.
* The decision rule was fixed before looking at the test set: keep the change only if its mean **validation** error is lower.
* The test results were read after the decision.

## Results

**Validation (used for the decision)**

| Model | Mean val error % | Std | Per seed (42, 43, 44) |
|---|---|---|---|
| BERT-FiT (original) | 3.62 | 0.004 | 3.618, 3.612, 3.618 |
| **BERT-ITPT-FiT (modified)** | **3.48** | 0.056 | 3.458, 3.445, 3.548 |

Decision: ITPT has a lower validation error, so we keep the change.

**Test (15,559 reviews)**

| Model | Test error % (mean ± std) | Accuracy % | Macro-F1 | Per seed error % (42, 43, 44) |
|---|---|---|---|---|
| BERT-FiT (original) | 3.78 ± 0.04 | 96.22 | 0.9622 | 3.80, 3.73, 3.81 |
| **BERT-ITPT-FiT (modified)** | **3.71 ± 0.04** | **96.29** | **0.9629** | 3.67, 3.73, 3.73 |

![Bonus comparison](../results/bonus/bonus_comparison.png)

## Discussion
* Further pre-training lowered the mean error on both validation (3.62% → 3.48%) and test (3.78% → 3.71%).
* The test gain is small (0.07 points, about 11 fewer wrong reviews out of 15,559) but it is larger than the
  seed-to-seed standard deviation (0.04), and with the same seed ITPT was better or equal every time (42: 3.80 → 3.67, 43: 3.73 → 3.73, 44: 3.81 → 3.73).
* The gain is smaller than in the paper. Likely reasons: our further pre-training was much shorter (6.8k steps instead of 100k),
  the training set is small compared with the paper's pre-training data, and the error is already low (around 3.7%), where part of
  the remaining errors come from noisy labels (about 0.6% of reviews have a title that contradicts their rating, see notebook 01).
* We compare with our own implementation of the original model on HARD. We do not claim to beat the paper itself, because that would
  also require running both models on the paper's English datasets.

## Files
| File | Content |
|---|---|
| `results/bonus/bonus_validation.csv` | validation table |
| `results/bonus/bonus_results.csv` | test table |
| `results/bonus/bonus_comparison.png` | bar chart (mean ± std, dots = seeds) |
| `results/runs/{original,itpt}_seed{42,43,44}.json` | every run: training history, best epoch, validation and test metrics |

The further pre-trained model (~540 MB) is on Google Drive: [results/itpt_model](https://drive.google.com/drive/folders/1QjW7-HEBi7AdgatlMULUr1DqTOnrM_iO).
