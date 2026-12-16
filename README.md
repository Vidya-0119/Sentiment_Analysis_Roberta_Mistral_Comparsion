# Lexical vs. Pragmatic Sentiment in Multimodal Intent Recognition (MIntRec)

A preliminary empirical study comparing a fine-tuned sentiment encoder (**RoBERTa**) with a 4-bit quantized, zero-shot LLM (**Mistral-7B-Instruct-v0.3**) on **16,252 utterances** from **MIntRec-1** and **MIntRec-2** (Original and Debiased splits). It builds on the benchmark released with [*Text Takes Over* (Mullick et al., EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.1226/).

> **Status: preliminary.** All results below come from single runs, without confidence intervals and without human-annotated sentiment labels. Interpretations are framed as hypotheses; the [Status & Roadmap](#status--roadmap) section lists what is still needed to confirm them.

---

## Research Questions

1. **Disagreement:** Where and why do a lexically driven sentiment encoder and a prompted LLM disagree on conversational utterances?
2. **Shortcut hypothesis:** Does predicted sentiment act as a lexical shortcut for intent labels? If so, its statistical dependence on intent should shrink more when moving from Original to Debiased splits.
3. **Downstream value:** Does adding predicted sentiment as a feature improve text-based intent classification, and does the answer depend on which sentiment model is used?

---

## Setup

| Component | Details |
| :--- | :--- |
| **Data** | MIntRec-1 and MIntRec-2; `Original` and `Debiased` variants; `train` / `dev` / `test` (12 files, 16,252 rows) |
| **Encoder** | `cardiffnlp/twitter-roberta-base-sentiment-latest`, used off the shelf (not fine-tuned on MIntRec) |
| **LLM** | `mistralai/Mistral-7B-Instruct-v0.3`, zero-shot, 4-bit NF4 (`bitsandbytes`), `do_sample=False`, `max_new_tokens=5` |
| **Prompt** | See [`prompts/mistral_sentiment_prompt.txt`](prompts/mistral_sentiment_prompt.txt) <!-- TODO: add the exact prompt --> |
| **Labels** | negative / neutral / positive. Both models see each utterance in isolation (no dialogue context). |
| **Dependence metrics** | Cramér's V and Mutual Information (nats) between predicted sentiment and gold intent |
| **Downstream model** | TF-IDF (uni+bigrams, 5,000 features) + class-balanced Logistic Regression; sentiment added as one-hot features; evaluated by test Macro-F1 |

**Important framing note:** the comparison differs in more than model family. RoBERTa is a Twitter-domain classifier applied to TV dialogue, while Mistral is a prompted general-purpose LLM. Differences below should be read as properties of *these two systems in this setup*, not of encoders vs. LLMs in general.

---

## Results (Preliminary)

### 1. Agreement and speech-act divergence

Across all 12 splits, the two models agree on **73.4%–77.1%** of utterances. Disagreements concentrate on a few intents. The table shows MIntRec-1 Original Train:

| Intent | Mistral-7B | RoBERTa | Gap |
| :--- | :--- | :--- | :--- |
| **Apologise** | 19.5% neg / 80.5% neu | 89.0% neg / 9.8% neu | 69.5 pts |
| **Prevent** | 48.8% neg / 51.2% neu | 86.0% neg / 14.0% neu | 37.2 pts |
| **Joke** | 22.6% neg / 64.5% neu | 51.6% neg / 38.7% neu | 29.0 pts |
| **Thank** | 78.4% pos / 21.6% neu | 97.3% pos / 2.7% neu | 18.9 pts |

Qualitatively, RoBERTa appears to react to isolated cue words (*"sorry"*, *"don't"*, *"stop"*), while Mistral more often labels such speech acts neutral. **This shows the models disagree, not which one is correct:** no gold sentiment labels exist for MIntRec, and whether *"I'm sorry"* is "negative" is itself debatable. Resolving this requires human annotation (see roadmap).

![Speech-Act Divergence](results/plots/2_speech_act_divergence.png)

---

### 2. Sentiment–intent dependence: Original vs. Debiased

Higher values mean predicted sentiment is more strongly tied to intent labels.

#### Train splits

| Split | Mistral V | RoBERTa V | Mistral MI | RoBERTa MI |
| :--- | :---: | :---: | :---: | :---: |
| **Orig M1** | 0.6799 | **0.7175** | 0.4231 | **0.5090** |
| **Deb M1** | **0.4633** | 0.4352 | **0.2198** | 0.2068 |
| **Orig M2** | 0.5361 | **0.5749** | 0.2331 | **0.2916** |
| **Deb M2** | **0.4026** | 0.3987 | 0.1377 | **0.1454** |

#### Test splits

| Split | Mistral V | RoBERTa V | Mistral MI | RoBERTa MI |
| :--- | :---: | :---: | :---: | :---: |
| **Orig M1 Test** | 0.7086 | **0.7183** | 0.4936 | **0.5150** |
| **Deb M1 Test** (N=109)* | 0.4910 | **0.5149** | 0.2727 | **0.3054** |
| **Orig M2 Test** | 0.5357 | **0.5619** | 0.2376 | **0.2840** |
| **Deb M2 Test** (N=896) | **0.4284** | 0.4097 | **0.1664** | 0.1642 |

\*MIntRec-1 Debiased Test has only 109 rows over 20 intent classes (about 5 per class), so contingency-table estimates are very noisy.

**Relative change in MI, Original → Debiased:**

| Split | Mistral | RoBERTa |
| :--- | :---: | :---: |
| M1 Train | −48.0% | −59.4% |
| M2 Train | −40.9% | −50.1% |
| M2 Test | −30.0% | −42.2% |

**What the data show:**
- On the Original splits, RoBERTa's predictions are more strongly tied to intent in every comparison.
- RoBERTa's MI drops by a larger relative amount than Mistral's after debiasing (roughly 9–12 points more, in relative terms) in all three comparable splits.
- After debiasing, the ordering is mixed: Mistral is ahead on Deb M1 Train (both metrics) and Deb M2 Test (both metrics), RoBERTa is ahead on Deb M2 Train MI and Deb M1 Test. The margins on the Debiased splits are small (e.g., 0.1664 vs. 0.1642 MI on Deb M2 Test).

**What they do not yet show:**
- That the drop reflects "bias" specifically. Debiasing removes cue-heavy samples, so any lexically sensitive signal should fall. Mistral's smaller drop could also reflect a higher share of neutral outputs (less signal to lose).
- That the Debiased-split ordering is statistically meaningful. Plug-in MI and Cramér's V are biased upward at small N with many classes, so cross-split comparisons need bootstrap CIs or bias-corrected estimators.

![Mutual Information Drop](results/plots/1_mutual_info_drop.png)

---

### 3. Downstream intent classification (test Macro-F1)

| Split | Text only | + RoBERTa (Δ) | + Mistral (Δ) |
| :--- | :---: | :---: | :---: |
| **Orig M1** | 0.4867 | 0.4773 (−0.0094) | **0.4898 (+0.0031)** |
| **Deb M1** | 0.0913 | 0.0936 (+0.0023) | **0.1274 (+0.0361)** |
| **Orig M2** | 0.3882 | 0.3873 (−0.0009) | **0.3942 (+0.0060)** |
| **Deb M2** | 0.1646 | 0.1654 (+0.0008) | **0.1721 (+0.0075)** |

Mistral features give the highest Macro-F1 on all four splits, while RoBERTa features are roughly neutral (slightly negative on the Original splits). The effects are **small** (mostly under 0.01), come from **single runs**, and the largest gain (+0.036) is on the 109-row Deb M1 test set, where the baseline is very low. This is suggestive but not yet established. A plausible but untested explanation is that Mistral's labels carry information that TF-IDF n-grams do not already capture.

![Downstream Intent Classification](results/plots/3_downstream_f1.png)

---

## Limitations

* **No sentiment ground truth.** MIntRec annotates intent, not sentiment, so neither model's sentiment accuracy is measured directly.
* **Single run, no uncertainty estimates.** No confidence intervals, seeds or significance tests yet.
* **One LLM, one prompt.** Results may reflect Mistral and this prompt rather than LLMs in general. Prompt sensitivity and the rate of unparseable outputs (with `max_new_tokens=5`) are not yet reported.
* **Utterance-level only.** Neither model sees dialogue context, which matters for pragmatics.
* **Confounded comparison.** Off-the-shelf Twitter encoder vs. prompted general LLM; not a controlled encoder-vs-LLM test.
* **Weak downstream baseline.** TF-IDF + Logistic Regression only.
* **Text only.** MIntRec is multimodal (TV dialogue); prosody and facial cues are ignored, which may contribute to the high neutral rate (53%–68%).

---

## Status & Roadmap

- [ ] Annotate all 12 splits with RoBERTa and Mistral sentiment
- [ ] Compute Cramér's V and MI per split; speech-act divergence tables
- [ ] TF-IDF + LR downstream baseline
- [ ] Publish analysis code (dependence metrics, downstream classifier, plots) and the exact Mistral prompt
- [ ] Bootstrap 95% CIs for V, MI and Macro-F1; multiple seeds for the downstream model
- [ ] Control experiment: shuffled-sentiment feature in the downstream classifier
- [ ] Manually annotate a stratified sample (~200 rows, with more than one annotator if possible) to measure each model's sentiment accuracy and inter-annotator agreement
- [ ] Report neutral-label rates and invalid-output rates per model; consider bias-corrected MI
- [ ] Add at least one more LLM or prompt variant
- [ ] Test with stronger downstream models (e.g., DeBERTa-v3, multimodal encoders)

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
│   └── plots/                     # Result figures (300 DPI)
└── README.md
```

---

## Reproduction

```bash
pip install -q bitsandbytes accelerate transformers scikit-learn scipy pandas matplotlib seaborn tqdm
```

Mistral inference (GPU required; works on a Colab T4):

```bash
python Phase-1/Textual-LLM/sentiment_analysis.py --variant original --dataset m1
python Phase-1/Textual-LLM/sentiment_analysis.py --variant original --dataset m2
python Phase-1/Textual-LLM/sentiment_analysis.py --variant debiased --dataset m1
python Phase-1/Textual-LLM/sentiment_analysis.py --variant debiased --dataset m2
```

<!-- TODO: add commands for the analysis and downstream scripts once published -->

---

## Data Source & Attribution

The MIntRec-1 / MIntRec-2 splits (Original and Debiased) and the gold intent labels come from the official repository of Mullick et al.: [Text-Takes-Over-EMNLP-2025/MultiModal-Intent-EMNLP-2025](https://github.com/Text-Takes-Over-EMNLP-2025/MultiModal-Intent-EMNLP-2025). **This repository's own contributions** are the RoBERTa and Mistral sentiment annotations, the dependence analysis and the downstream experiments.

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
    url = "https://aclanthology.org/2025.emnlp-main.1226/",
    doi = "10.18653/v1/2025.emnlp-main.1226",
    pages = "24028--24058"
}
```
