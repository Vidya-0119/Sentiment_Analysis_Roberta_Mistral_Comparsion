# Sentiment vs. Intent on MIntRec (RoBERTa vs. Mistral-7B)

A pilot study comparing two sentiment models—**RoBERTa** (a fine-tuned encoder) and **Mistral-7B-Instruct-v0.3** (a 4-bit quantized zero-shot LLM)—across **16,252 utterances** from **MIntRec-1** and **MIntRec-2** (Original and Debiased splits). This builds on the dataset released with *[Text Takes Over](https://aclanthology.org/2025.emnlp-main.1226/)*[ (Mullick et al., EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.1226/).

> **Note:** This is an early pilot study based on single runs without human-annotated sentiment labels. The findings below are initial observations meant to guide next steps.

---

## What I Wanted to Check

1. **Where do the models disagree?** On which intent classes do RoBERTa and Mistral give different sentiment labels?
2. **Does debiasing change things?** How much does the link between predicted sentiment and ground-truth intent drop when moving from Original to Debiased splits?
3. **Does sentiment help predict intent?** If we add predicted sentiment to a simple text classifier, does intent prediction improve?

---

## Architecture Diagram

```mermaid
flowchart LR
    subgraph Input["1. Input Data (16,252 Utterances)"]
        D1["MIntRec-1 & MIntRec-2<br/>Original Splits"]
        D2["MIntRec-1 & MIntRec-2<br/>Debiased Splits"]
    end

    subgraph Models["2. Sentiment Models"]
        M1["RoBERTa Encoder<br/>twitter-roberta-base-sentiment"]
        M2["Mistral-7B-Instruct-v0.3<br/>4-bit NF4 · Zero-Shot"]
    end

    subgraph Eval["3. Evaluation & Analysis"]
        E1["Speech-Act Disagreement<br/>Intent vs. Sentiment %"]
        E2["Bias & Dependence<br/>Cramér's V & Mutual Info"]
        E3["Downstream Classifier<br/>TF-IDF + LogReg (Macro-F1)"]
    end

    subgraph Output["4. Outputs"]
        O1["3 Result Plots &<br/>Summary Tables"]
    end

    Input --> Models
    Models --> Eval
    Input --> E3
    Eval --> Output
```

---

## Setup

* **Data:** MIntRec-1 and MIntRec-2 (`Original` and `Debiased` splits; `train`, `dev`, `test` — 12 files, 16,252 rows).
* **RoBERTa:** `cardiffnlp/twitter-roberta-base-sentiment-latest` (off-the-shelf, trained on tweets).
* **Mistral-7B:** `mistralai/Mistral-7B-Instruct-v0.3` (4-bit NF4 via `bitsandbytes`, `do_sample=False`, `max_new_tokens=5`).
* **Input:** Each utterance is classified on its own (no conversation history) into `negative`, `neutral`, or `positive`.
* **Downstream model:** TF-IDF (1–2 word n-grams, 5,000 features) + balanced Logistic Regression, evaluated with Test Macro-F1.

*Note: Because RoBERTa was trained on Twitter data and Mistral is a general-purpose LLM, this compares these two specific setups rather than all encoders vs. all LLMs.*

---

## Results

### 1. Where the Models Disagree (MIntRec-1 Original Train)

Across all 12 splits, RoBERTa and Mistral agree on **73.4%–77.1%** of utterances. Most disagreements happen on a few specific intents:

| Intent | Mistral-7B | RoBERTa | Gap |
| :--- | :--- | :--- | :--- |
| **Apologise** | 19.5% neg / 80.5% neu | **89.0% neg** / 9.8% neu | 69.5 pts |
| **Prevent** | 48.8% neg / 51.2% neu | **86.0% neg** / 14.0% neu | 37.2 pts |
| **Joke** | 22.6% neg / 64.5% neu | **51.6% neg** / 38.7% neu | 29.0 pts |
| **Thank** | 78.4% pos / 21.6% neu | **97.3% pos** / 2.7% neu | 18.9 pts |

**Takeaway:** RoBERTa often reacts to single trigger words (like *"sorry"*, *"don't"*, or *"stop"*), while Mistral more often labels these utterances as neutral. Since MIntRec does not have gold sentiment labels, this shows *how* they differ, not which one is strictly right.

![Speech-Act Divergence](MultiModal-Intent-EMNLP-2025-main/results/plots/2_speech_act_divergence.png)

---

### 2. Sentiment–Intent Link: Original vs. Debiased

Higher **Cramér's V** and **Mutual Information (MI)** mean predicted sentiment is more closely tied to the intent label.

| Split | Mistral V | RoBERTa V | Mistral MI | RoBERTa MI |
| :--- | :---: | :---: | :---: | :---: |
| **Orig M1 (Train)** | 0.6799 | **0.7175** | 0.4231 | **0.5090** |
| **Deb M1 (Train)** | **0.4633** | 0.4352 | **0.2198** | 0.2068 |
| **Orig M2 (Train)** | 0.5361 | **0.5749** | 0.2331 | **0.2916** |
| **Deb M2 (Train)** | **0.4026** | 0.3987 | 0.1377 | **0.1454** |
| **Orig M1 (Test)** | 0.7086 | **0.7183** | 0.4936 | **0.5150** |
| **Deb M1 (Test, N=109)\*** | 0.4910 | **0.5149** | 0.2727 | **0.3054** |
| **Orig M2 (Test)** | 0.5357 | **0.5619** | 0.2376 | **0.2840** |
| **Deb M2 (Test, N=896)** | **0.4284** | 0.4097 | **0.1664** | 0.1642 |

*\*MIntRec-1 Debiased Test only has 109 rows across 20 intents (\~5 per class), so those numbers are noisy.*

**Takeaway:** On the Original splits, RoBERTa is always more strongly tied to intent. When moving to the Debiased splits, RoBERTa's MI drops roughly **10 percentage points more** than Mistral's (`-59.4%` vs `-48.0%` on M1 Train; `-50.1%` vs `-40.9%` on M2 Train; `-42.2%` vs `-30.0%` on M2 Test), and Mistral edges ahead on the larger MIntRec-2 Debiased Test set.

![Mutual Information Drop](MultiModal-Intent-EMNLP-2025-main/results/plots/1_mutual_info_drop.png)

---

### 3. Downstream Intent Classification (Test Macro-F1)

| Split | Text Only | \+ RoBERTa (Δ) | \+ Mistral (Δ) |
| :--- | :---: | :---: | :---: |
| **Orig M1** | 0.4867 | 0.4773 (−0.0094) | **0.4898 (+0.0031)** |
| **Deb M1** | 0.0913 | 0.0936 (+0.0023) | **0.1274 (+0.0361)** |
| **Orig M2** | 0.3882 | 0.3873 (−0.0009) | **0.3942 (+0.0060)** |
| **Deb M2** | 0.1646 | 0.1654 (+0.0008) | **0.1721 (+0.0075)** |

**Takeaway:** Adding Mistral sentiment improves Test Macro-F1 on all 4 splits, while RoBERTa slightly hurts performance on the Original splits. The gains are small (mostly under `0.01`) and come from a single run on a simple linear model, so this is a promising signal rather than a final proof.

![Downstream Intent Classification](MultiModal-Intent-EMNLP-2025-main/results/plots/3_downstream_f1.png)

---

## Limitations

* **No gold sentiment labels:** MIntRec only has intent labels, so we cannot directly measure sentiment accuracy without manual annotation.
* **Single runs:** No confidence intervals or multi-seed averages yet.
* **Text only, no context:** Both models see one utterance at a time without audio, video, or dialogue history, which likely explains why 53%–68% of utterances are labeled neutral.
* **Simple baseline:** Downstream results only test TF-IDF + Logistic Regression so far.

---

## Progress & Next Steps

* \[x\] Run RoBERTa and Mistral-7B sentiment inference on all 12 splits
* \[x\] Compute Cramér's V, Mutual Information, and intent-level disagreement tables
* \[x\] Run TF-IDF + Logistic Regression downstream baseline and generate plots
* \[ \] Add bootstrap confidence intervals and multi-seed runs
* \[ \] Manually annotate a small disagreement sample (\~200 rows) to check sentiment accuracy
* \[ \] Test stronger downstream models (e.g., DeBERTa-v3 and multimodal audio/video fusion)

---

## Repository Structure

```text
├── README.md
└── MultiModal-Intent-EMNLP-2025-main/
    ├── Dataset/
    │   ├── Original/                  # Raw MIntRec-1 & MIntRec-2 TSV splits
    │   ├── Debiased/                  # Debiased MIntRec-1 & MIntRec-2 TSV splits
    │   ├── Sentiment/                 # RoBERTa sentiment predictions (CSV)
    │   └── Sentiment_Mistral/         # Mistral-7B-Instruct-v0.3 predictions (CSV)
    ├── Phase-1/
    │   └── Textual-LLM/
    │       └── sentiment_analysis.py  # 4-bit Mistral-7B batch annotation script
    └── results/
        └── plots/                     # Result figures (300 DPI)
```

---

## How to Run

```bash
pip install -q bitsandbytes accelerate transformers scikit-learn scipy pandas matplotlib seaborn tqdm
```

Run Mistral-7B sentiment inference (works on a Colab T4 GPU):

```bash
cd MultiModal-Intent-EMNLP-2025-main
python Phase-1/Textual-LLM/sentiment_analysis.py --variant original --dataset m1
python Phase-1/Textual-LLM/sentiment_analysis.py --variant original --dataset m2
python Phase-1/Textual-LLM/sentiment_analysis.py --variant debiased --dataset m1
python Phase-1/Textual-LLM/sentiment_analysis.py --variant debiased --dataset m2
```

---

## Data Source & Attribution

The MIntRec-1 and MIntRec-2 splits (Original and Debiased) and ground-truth intent labels come from the official EMNLP 2025 repository: [Text-Takes-Over-EMNLP-2025/MultiModal-Intent-EMNLP-2025](https://github.com/Text-Takes-Over-EMNLP-2025/MultiModal-Intent-EMNLP-2025).

```bibtex
@inproceedings{mullick-etal-2025-text,
    title = "Text Takes Over: A Study of Modality Bias in Multimodal Intent Detection",
    author = "Mullick, Ankan and Sharma, Saransh and Jana, Abhik and Goyal, Pawan",
    booktitle = "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing",
    month = nov,
    year = "2025",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.emnlp-main.1226/",
    pages = "24028--24058"
}
```