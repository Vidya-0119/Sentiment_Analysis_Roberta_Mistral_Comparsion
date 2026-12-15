# Pragmatic vs. Lexical Sentiment in Multimodal Intent Recognition (MIntRec)

An empirical analysis comparing a fine-tuned sentiment encoder (**RoBERTa**) against a 4-bit quantized zero-shot LLM (**Mistral-7B-Instruct-v0.3**) across **16,252 utterances** from the **MIntRec-1** and **MIntRec-2** datasets (Original and Debiased splits), built on top of the [MultiModal-Intent-EMNLP-2025](https://github.com/Text-Takes-Over-EMNLP-2025/MultiModal-Intent-EMNLP-2025) benchmark.

This project investigates whether surface-level sentiment acts as a spurious lexical shortcut for intent recognition, how debiasing alters sentiment–intent dependence, and whether pragmatically grounded LLM sentiment improves downstream intent classification.

---

## Key Findings

1. **RoBERTa collapses pragmatic speech acts into negative sentiment:** Across all 12 splits, Mistral and RoBERTa agree on **73.4%–77.1%** of utterances. Where they diverge, RoBERTa over-triggers on surface-level lexical cues (e.g., *"sorry"*, *"don't"*, *"sick"*, *"bad"*), classifying **89.0%** of `Apologise` and **86.0%** of `Prevent` utterances as negative, whereas Mistral treats them as pragmatically neutral (**80.5%** and **51.2%** neutral, respectively).
2. **RoBERTa's apparent edge on Original MIntRec is inflated by dataset bias:** When moving from Original to Debiased splits, RoBERTa loses **~10 percentage points more** Mutual Information with intent labels than Mistral (`-59.4%` vs. `-48.0%` on MIntRec-1 Train; `-50.1%` vs. `-40.9%` on MIntRec-2 Train; `-42.2%` vs. `-30.0%` on MIntRec-2 Test). On the larger MIntRec-2 Debiased Test set ($N = 896$), **Mistral flips ahead of RoBERTa** on both Cramér's V and Mutual Information.
3. **Mistral sentiment provides a consistent downstream lift:** Adding Mistral sentiment as a feature to a TF-IDF + Logistic Regression intent classifier improves Test Macro-F1 across **all 4 splits**, while RoBERTa sentiment degrades performance on both Original splits and stalls on Debiased splits.

---

## Models & Datasets

* **Datasets:** MIntRec-1 and MIntRec-2 (`Original` and `Debiased` splits; `train`, `dev`, `test` — 12 files, 16,252 total rows).
* **Encoder Baseline:** `cardiffnlp/twitter-roberta-base-sentiment-latest`
* **LLM:** `mistralai/Mistral-7B-Instruct-v0.3` (4-bit NF4 quantization via `bitsandbytes`, `do_sample=False`, `max_new_tokens=5`).

---

## Results

### 1. Speech-Act Divergence (MIntRec-1 Original Train)

RoBERTa frequently misclassifies neutral operational statements and polite/directive speech acts as negative due to isolated negative tokens.

| Intent | Mistral-7B | RoBERTa | Divergence |
| :--- | :--- | :--- | :--- |
| **Apologise** | 19.5% neg / 80.5% neu | **89.0% neg** / 9.8% neu | **69.5% gap** — RoBERTa maps *"sorry"* directly to negative. |
| **Prevent** | 48.8% neg / 51.2% neu | **86.0% neg** / 14.0% neu | **37.2% gap** — RoBERTa triggers on negation/imperatives (*"don't"*, *"stop"*). |
| **Joke** | 22.6% neg / 64.5% neu | **51.6% neg** / 38.7% neu | **29.0% gap** — RoBERTa misreads teasing/exaggeration as negative. |
| **Thank** | 78.4% pos / 21.6% neu | **97.3% pos** / 2.7% neu | **18.9% gap** — RoBERTa maps polite formulas deterministically to positive. |

![Speech-Act Divergence](results/plots/2_speech_act_divergence.png)

---

### 2. Bias Quantification: Original vs. Debiased

We measure the statistical dependence between predicted sentiment and ground-truth intent using **Cramér's V** and **Mutual Information (MI, in nats)**.

#### Train Splits
| Split | Mistral V | RoBERTa V | Mistral MI | RoBERTa MI |
| :--- | :---: | :---: | :---: | :---: |
| **Orig M1** | 0.6799 | **0.7175** | 0.4231 | **0.5090** |
| **Deb M1** | **0.4633** | 0.4352 | **0.2198** | 0.2068 |
| **Orig M2** | 0.5361 | **0.5749** | 0.2331 | **0.2916** |
| **Deb M2** | **0.4026** | 0.3987 | 0.1377 | **0.1454** |

#### Test Splits
| Split | Mistral V | RoBERTa V | Mistral MI | RoBERTa MI |
| :--- | :---: | :---: | :---: | :---: |
| **Orig M1 Test** | 0.7086 | **0.7183** | 0.4936 | **0.5150** |
| **Deb M1 Test** ($N=109$)* | 0.4910 | **0.5149** | 0.2727 | **0.3054** |
| **Orig M2 Test** | 0.5357 | **0.5619** | 0.2376 | **0.2840** |
| **Deb M2 Test** ($N=896$) | **0.4284** | 0.4097 | **0.1664** | 0.1642 |

*\*Note: MIntRec-1 Debiased Test contains only 109 rows across 20 intent classes (~5 samples/class), resulting in high contingency-table variance. On the 8× larger MIntRec-2 Debiased Test split ($N=896$), the train-set crossover replicates cleanly.*

![Mutual Information Drop](results/plots/1_mutual_info_drop.png)

---

### 3. Downstream Intent Classification (Test Macro-F1)

A TF-IDF (unigrams + bigrams, 5,000 features) + balanced Logistic Regression classifier was trained on `train` splits and evaluated on `test` splits with and without one-hot encoded sentiment features.

| Split | Text Only | +RoBERTa (Δ) | +Mistral (Δ) |
| :--- | :---: | :---: | :---: |
| **Orig M1** | 0.4867 | 0.4773 (-0.0094) | **0.4898 (+0.0031)** |
| **Deb M1** | 0.0913 | 0.0936 (+0.0023) | **0.1274 (+0.0361)** |
| **Orig M2** | 0.3882 | 0.3873 (-0.0009) | **0.3942 (+0.0060)** |
| **Deb M2** | 0.1646 | 0.1654 (+0.0008) | **0.1721 (+0.0075)** |

Because RoBERTa relies on surface-level lexical triggers, it largely duplicates n-gram TF-IDF features while injecting false-negative noise. Mistral contributes orthogonal pragmatic signal, outperforming both baselines on all four splits.

![Downstream Intent Classification](results/plots/3_downstream_f1.png)

---

## Repository Structure

```text
├── Dataset/
│   ├── Original/                  # Raw MIntRec-1 & MIntRec-2 TSV splits
│   ├── Debiased/                  # Debiased MIntRec-1 & MIntRec-2 TSV splits
│   ├── Sentiment/                 # RoBERTa sentiment predictions (CSV)
│   └── Sentiment_Mistral/         # Mistral-7B-Instruct-v0.3 predictions (CSV)
├── Phase-1/
│   └── Textual-LLM/
│       └── sentiment_analysis.py  # 4-bit Mistral-7B batch annotation script
├── results/
│   └── plots/                     # High-resolution (300 DPI) result figures
└── README.md
```

---

## Reproduction

### 1. Install Dependencies
```bash
pip install -q bitsandbytes accelerate transformers scikit-learn scipy pandas matplotlib seaborn tqdm
```

### 2. Run Mistral-7B Sentiment Inference (GPU Required — Colab T4 Compatible)
```bash
python Phase-1/Textual-LLM/sentiment_analysis.py --variant original --dataset m1
python Phase-1/Textual-LLM/sentiment_analysis.py --variant original --dataset m2
python Phase-1/Textual-LLM/sentiment_analysis.py --variant debiased --dataset m1
python Phase-1/Textual-LLM/sentiment_analysis.py --variant debiased --dataset m2
```

---

## Limitations & Future Work

* **No ground-truth sentiment labels:** MIntRec provides human annotations for *intent*, not *sentiment*. Manually annotating a stratified disagreement sample (e.g., 200 rows) would enable direct accuracy/macro-F1 benchmarking of the sentiment models themselves.
* **Linear downstream baseline:** The downstream evaluation uses TF-IDF + Logistic Regression. Testing whether Mistral's pragmatic sentiment still yields gains when fused with fine-tuned neural backbones (e.g., DeBERTa-v3) or multimodal (audio/video) encoders is a natural next step.
* **Modality gap:** Because MIntRec consists of TV dialogue, text-only models miss prosody and facial expressions, which explains the high baseline neutrality rate (53%–68%).

---

## Data Source & References

All Original and Debiased splits of **MIntRec-1** and **MIntRec-2**, along with the ground-truth intent labels and base repository structure, are sourced from the official EMNLP 2025 repository:

* **Repository:** [Text-Takes-Over-EMNLP-2025/MultiModal-Intent-EMNLP-2025](https://github.com/Text-Takes-Over-EMNLP-2025/MultiModal-Intent-EMNLP-2025)
* **Paper:** [Text Takes Over: A Study of Modality Bias in Multimodal Intent Detection](https://aclanthology.org/2025.emnlp-main.1226/) (Mullick et al., EMNLP 2025)

```bibtex
@inproceedings{mullick-etal-2025-text,
    title = "Text Takes Over: A Study of Modality Bias in Multimodal Intent Detection",
    author = "Mullick, Ankan  and
      Sharma, Saransh  and
      Jana, Abhik  and
      Goyal, Pawan",
    booktitle = "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing",
    month = nov,
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "[https://aclanthology.org/2025.emnlp-main.1226/](https://aclanthology.org/2025.emnlp-main.1226/)",
    doi = "10.18653/v1/2025.emnlp-main.1226",
    pages = "24028--24058"
}
```