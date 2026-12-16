# Sentiment vs. Intent on MIntRec (RoBERTa vs. Mistral-7B)

A pilot study comparing two sentiment models, **RoBERTa** (a fine-tuned encoder) and **Mistral-7B-Instruct-v0.3** (a 4-bit quantized zero-shot LLM), across **16,252 utterances** from **MIntRec-1** and **MIntRec-2** (Original and Debiased splits). It builds on the dataset and benchmark released with *Text Takes Over* ([Mullick et al., EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1226/)).

> **Note:** This is an early pilot study based on single runs, without human-annotated sentiment labels. The findings below are initial observations meant to guide next steps, not confirmed conclusions.

**What is mine vs. upstream:** the MIntRec data splits, intent labels and the multimodal/LLM intent-training code come from the [official EMNLP 2025 repository](https://github.com/Text-Takes-Over-EMNLP-2025/MultiModal-Intent-EMNLP-2025) (its original README is kept as [`README-Intent-EMNLP.md`](MultiModal-Intent-EMNLP-2025-main/README-Intent-EMNLP.md)). **My contributions** are the RoBERTa and Mistral sentiment annotations, the dependence analysis, the downstream experiments and the plots.

---

## What I Wanted to Check

1. **Where do the models disagree?** On which intent classes do RoBERTa and Mistral give different sentiment labels?
2. **Does debiasing change things?** How much does the link between predicted sentiment and ground-truth intent drop when moving from Original to Debiased splits?
3. **Does sentiment help predict intent?** If I add predicted sentiment to a simple text classifier, does intent prediction improve?

---

## Pipeline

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

* **Data:** MIntRec-1 and MIntRec-2 (`Original` and `Debiased` splits; `train`, `dev`, `test`: 12 files, 16,252 rows). The analysis uses the `train` and `test` splits.
* **RoBERTa:** `cardiffnlp/twitter-roberta-base-sentiment-latest` (off-the-shelf, trained on tweets, not fine-tuned on MIntRec).
* **Mistral-7B:** `mistralai/Mistral-7B-Instruct-v0.3` (4-bit NF4 via `bitsandbytes`, `do_sample=False`, `max_new_tokens=5`). The exact prompt is in [`prompts/mistral_sentiment_prompt.txt`](prompts/mistral_sentiment_prompt.txt). <!-- TODO: add this file, or paste the prompt here -->
* **Compute:** All inference was run on a free-tier **Google Colab T4 GPU**; the 4-bit quantization is what makes the 7B model fit on it.
* **Compute:** Sentiment inference was run on a Google Colab **NVIDIA T4 GPU** (16 GB).
* **Input:** Each utterance is classified on its own (no conversation history) as `negative`, `neutral` or `positive`.
* **Downstream model:** TF-IDF (1–2 word n-grams, 5,000 features) + class-balanced Logistic Regression, evaluated with test Macro-F1. Sentiment is added as one-hot features.

*Note: RoBERTa was trained on Twitter data and Mistral is a general-purpose prompted LLM, so this compares these two specific setups, not encoders vs. LLMs in general.*

---

## Results

### 1. Where the Models Disagree (MIntRec-1 Original Train)

Across all 12 splits, RoBERTa and Mistral agree on **73.4%–77.1%** of utterances. Most disagreements concentrate on a few intents:

| Intent | Mistral-7B | RoBERTa | Gap |
| :--- | :--- | :--- | :--- |
| **Apologise** | 19.5% neg / 80.5% neu | **89.0% neg** / 9.8% neu | 69.5 pts |
| **Prevent** | 48.8% neg / 51.2% neu | **86.0% neg** / 14.0% neu | 37.2 pts |
| **Joke** | 22.6% neg / 64.5% neu | **51.6% neg** / 38.7% neu | 29.0 pts |
| **Thank** | 78.4% pos / 21.6% neu | **97.3% pos** / 2.7% neu | 18.9 pts |

**Takeaway:** RoBERTa often seems to react to single trigger words (like *"sorry"*, *"don't"* or *"stop"*), while Mistral more often labels these utterances neutral. MIntRec has no gold sentiment labels, so this shows *how* the models differ, not which one is right.

![Speech-Act Divergence](MultiModal-Intent-EMNLP-2025-main/results/plots/2_speech_act_divergence.png)

---

### 2. Sentiment–Intent Link: Original vs. Debiased

Higher **Cramér's V** and **Mutual Information (MI, in nats)** mean predicted sentiment is more closely tied to the intent label.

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

*\*MIntRec-1 Debiased Test has only 109 rows across 20 intents (~5 per class), so those numbers are noisy.*

**Relative drop in MI, Original → Debiased:**

| Split | Mistral | RoBERTa |
| :--- | :---: | :---: |
| M1 Train | −48.0% | −59.4% |
| M2 Train | −40.9% | −50.1% |
| M2 Test | −30.0% | −42.2% |

**Takeaway:** On the Original splits, RoBERTa's sentiment is always more strongly tied to intent. After debiasing, RoBERTa's MI falls by a roughly 9–12 point larger *relative* amount than Mistral's in all three comparable splits. On the Debiased splits the ordering is mixed and the margins are small (e.g., MI of 0.1664 vs. 0.1642 on M2 Test, within what noise could explain). Two caveats apply: debiasing removes cue-heavy samples, so any lexically sensitive signal should shrink, and Mistral's smaller drop could partly reflect a higher share of neutral outputs, which leaves less signal to lose. Without confidence intervals, the post-debiasing ordering should be treated as tentative.

![Mutual Information Drop](MultiModal-Intent-EMNLP-2025-main/results/plots/1_mutual_info_drop.png)

---

### 3. Downstream Intent Classification (Test Macro-F1)

| Split | Text Only | + RoBERTa (Δ) | + Mistral (Δ) |
| :--- | :---: | :---: | :---: |
| **Orig M1** | 0.4867 | 0.4773 (−0.0094) | **0.4898 (+0.0031)** |
| **Deb M1** | 0.0913 | 0.0936 (+0.0023) | **0.1274 (+0.0361)** |
| **Orig M2** | 0.3882 | 0.3873 (−0.0009) | **0.3942 (+0.0060)** |
| **Deb M2** | 0.1646 | 0.1654 (+0.0008) | **0.1721 (+0.0075)** |

**Takeaway:** Adding Mistral sentiment gives the highest Test Macro-F1 on all 4 splits, while RoBERTa sentiment does not help (−0.0094 and −0.0009 on the Original splits, near zero on the Debiased ones). The gains are small (mostly under 0.01), come from a single run of a simple linear model, and the largest one (+0.036) is on the 109-row Deb M1 test set, so this is a promising signal rather than a final result.

![Downstream Intent Classification](MultiModal-Intent-EMNLP-2025-main/results/plots/3_downstream_f1.png)

---

## Limitations

* **No gold sentiment labels:** MIntRec only has intent labels, so I cannot directly measure each model's sentiment accuracy without manual annotation.
* **Single runs:** No confidence intervals, significance tests or multi-seed averages yet.
* **One LLM, one prompt:** Results may reflect Mistral with this prompt rather than LLMs in general. Prompt sensitivity and the rate of unparseable outputs are not yet reported.
* **Text only, no context:** Both models see one utterance at a time, without audio, video or dialogue history. This may contribute to the high share of neutral labels (53%–68%).
* **Confounded comparison:** An off-the-shelf Twitter encoder vs. a prompted general LLM is not a controlled encoder-vs-LLM test.
* **Simple baseline:** Downstream results only test TF-IDF + Logistic Regression.

---

## Progress & Next Steps

* [x] Run RoBERTa and Mistral-7B sentiment inference on all 12 splits
* [x] Compute Cramér's V, Mutual Information and intent-level disagreement tables
* [x] Run the TF-IDF + Logistic Regression downstream baseline and generate plots
* [ ] Publish the exact Mistral prompt and the analysis commands
* [ ] Add bootstrap confidence intervals and multi-seed runs
* [ ] Add a control: shuffled-sentiment features in the downstream classifier
* [ ] Manually annotate a stratified disagreement sample (~200 rows) to measure each model's sentiment accuracy
* [ ] Report neutral-label rates and invalid-output rates per model
* [ ] Add a second LLM or prompt variant
* [ ] Test stronger downstream models (e.g., DeBERTa-v3, multimodal audio/video fusion)

---

## Repository Structure

Items marked ▲ come from the upstream repository.

```text
├── README.md
└── MultiModal-Intent-EMNLP-2025-main/
    ├── Dataset/
    │   ├── Original/                      # ▲ Raw MIntRec-1 & MIntRec-2 TSV splits
    │   ├── Debiased/                      # ▲ Debiased MIntRec-1 & MIntRec-2 TSV splits
    │   ├── Sentiment/                     # RoBERTa sentiment predictions (CSV)
    │   └── Sentiment_Mistral/             # Mistral-7B-Instruct-v0.3 predictions (CSV)
    ├── Phase-1/
    │   ├── Textual-LLM/
    │   │   ├── roberta_sentiment_analysis.py   # RoBERTa sentiment annotation
    │   │   ├── sentiment_analysis.py           # 4-bit Mistral-7B batch annotation
    │   │   ├── colabnotebook.ipynb             # TODO: describe (analysis? plots?)
    │   │   └── train_*.py                      # ▲ Upstream intent-training scripts
    │   ├── Multimodal-LLM/                # ▲ Upstream
    │   └── Small_multimodal_models/       # ▲ Upstream
    ├── Wordclouds/                        # TODO: confirm whether mine or upstream
    ├── results/plots/                     # Result figures (300 DPI)
    ├── Phase-2.md, Phase-3.md             # ▲ Upstream
    ├── README-Intent-EMNLP.md             # ▲ Original upstream README
    └── requirements.txt                   # ▲ Upstream
```

<!-- TODO: verify the ▲ markers against the upstream repo and delete any that are wrong -->

---

## How to Run

```bash
pip install -q bitsandbytes accelerate transformers scikit-learn scipy pandas matplotlib seaborn tqdm
cd MultiModal-Intent-EMNLP-2025-main
```

**1. Sentiment inference**

RoBERTa:

```bash
python Phase-1/Textual-LLM/roberta_sentiment_analysis.py   # TODO: add arguments, if any
```

Mistral-7B (GPU required; I ran it on a Google Colab T4):

```bash
python Phase-1/Textual-LLM/sentiment_analysis.py --variant original --dataset m1
python Phase-1/Textual-LLM/sentiment_analysis.py --variant original --dataset m2
python Phase-1/Textual-LLM/sentiment_analysis.py --variant debiased --dataset m1
python Phase-1/Textual-LLM/sentiment_analysis.py --variant debiased --dataset m2
```

**2. Analysis and plots**

<!-- TODO: confirm that colabnotebook.ipynb contains the analysis; if so, keep the text below -->
Open `Phase-1/Textual-LLM/colabnotebook.ipynb` in Jupyter or Colab and run all cells. It reads the prediction CSVs in `Dataset/Sentiment/` and `Dataset/Sentiment_Mistral/` and produces the speech-act tables, Cramér's V / MI per split, the downstream TF-IDF + Logistic Regression results and the three figures in `results/plots/`. No GPU is needed for this step, since the predictions are precomputed.

---

## Data Source & Attribution

The MIntRec-1 and MIntRec-2 splits (Original and Debiased) and the ground-truth intent labels come from the official EMNLP 2025 repository: [Text-Takes-Over-EMNLP-2025/MultiModal-Intent-EMNLP-2025](https://github.com/Text-Takes-Over-EMNLP-2025/MultiModal-Intent-EMNLP-2025).

```bibtex
@inproceedings{mullick-etal-2025-text,
    title = "Text Takes Over: A Study of Modality Bias in Multimodal Intent Detection",
    author = "Mullick, Ankan and Sharma, Saransh and Jana, Abhik and Goyal, Pawan",
    booktitle = "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing",
    month = nov,
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.emnlp-main.1226/",
    doi = "10.18653/v1/2025.emnlp-main.1226",
    pages = "24028--24058"
}
```