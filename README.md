# Logistic Regression from Scratch & Text Complexity Classification (TF-IDF vs. BERT vs. LLMs)

A two-part project built around a logistic regression classifier implemented from scratch in PyTorch (no `autograd`, no scikit-learn for training), first validated on synthetic data and then applied to a real-world NLP task: classifying financial texts as *simple* or *complex*. The second part benchmarks four fundamentally different approaches to the same classification problem — engineered features (TF-IDF), contextual embeddings (BERT), and large language models in both zero-shot and few-shot settings — with results validated through a paired statistical significance test.

## Why this project stands out

Beyond training a model, this project asks *why* each approach succeeds or fails, and backs every claim with evidence: hand-verified unit tests, 10–30 independent runs to measure stability (not just a single lucky split), and a Wilcoxon signed-rank test to confirm that an observed performance difference is statistically significant rather than noise. It also reports the LLM zero-shot/few-shot experiments failing outright — a more honest and more informative result than cherry-picking a favorable configuration.

## Part 1 — Logistic Regression on Synthetic Data

A binary logistic regression classifier built entirely with PyTorch tensor operations (forward pass, BCE loss, manual gradient computation, gradient descent), validated with 5 unit tests against theoretical properties (loss monotonicity, scalar reduction, NaN/Inf safety, convergence guarantees). Learning rate tuned automatically with Optuna.

**Key result — the geometry of the data determines what's possible, not the optimizer:**

| Scenario | Best α (Optuna) | Accuracy | MAE |
|---|---|---|---|
| Linearly separable | 0.0035 | **100.00%** | 0.0000 |
| Non-linearly separable (concentric rings) | 4.3751 | 58.33% | 0.4167 |

Across 10 independent reruns with freshly generated data, the linearly separable case stayed at **99.67% ± negligible std**, while the non-separable case averaged **54.17% ± 5.46%** — barely above chance, confirming this is a structural limitation of linear decision boundaries, not a training failure.

## Part 2 — Text Complexity Classification (FEINA dataset)

Four approaches to classifying financial texts as *Simple* or *Complex*, evaluated on the same criteria:

| Approach | Accuracy (full dataset) | MCC | Notes |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.7154 | 0.4309 | Best on full-dataset fit |
| BERT (BETO) embeddings + Logistic Regression | 0.6772 | 0.4235 | Frozen embeddings, linear classifier |
| `facebook/opt-125m` (zero-shot) | 0.5001 | 0.0000 | Collapsed to predicting "Simple" for nearly everything |
| `google/flan-t5-base` (zero-shot) | 0.5007 | 0.0014 | Collapsed to predicting "Complex" for nearly everything |
| Both LLMs (few-shot, 3 configs each) | 0.5000 | 0.0000 | No improvement from adding examples — both models converged to a trivial "always Complex" classifier |

**The generalization test flips the full-dataset result.** When TF-IDF and BERT were re-evaluated across **30 independent 80/20 splits** (not just fit-and-report on the full set), BERT pulled ahead:

| Treatment | Mean Accuracy | Std | Mean MCC |
|---|---|---|---|
| TF-IDF + Logistic Regression | 53.84% | 0.77% | 0.0768 |
| BERT + Logistic Regression | **66.03%** | 0.91% | **0.3817** |

A paired **Wilcoxon signed-rank test** on accuracy across the 30 matched splits confirmed the difference is statistically significant (p = 0.00000173 < 0.05, rejecting H₀). This reversal — TF-IDF looking better on the training-set fit, BERT actually generalizing better — is the core methodological finding of Part 2: evaluating only on data the model has already seen can be misleading.

## Why the LLM zero-shot/few-shot experiments failed (and why that's still a useful result)

Both `facebook/opt-125m` and `google/flan-t5-base` collapsed into predicting a single class for nearly the entire dataset (opposite biases in zero-shot: OPT → "Simple", FLAN-T5 → "Complex"; both converged to "Complex" once few-shot examples were added). Likely causes documented in the report: small model scale (125M–250M parameters), no domain-specific fine-tuning, and a task where the simple/complex distinction depends on subtle structural and register cues rather than explicit vocabulary. Reporting a null result with proper methodology (balanced few-shot configs, exclusion of example texts from the test set, qualitative + quantitative analysis) is itself a demonstration of rigor.

## Tech stack

- **PyTorch** — logistic regression implemented from scratch (no autograd)
- **Optuna** — hyperparameter tuning
- **NLTK** — text preprocessing (tokenization, stopword removal, lemmatization)
- **scikit-learn** — TF-IDF vectorization, stratified splits
- **Hugging Face Transformers** — BETO (`dccuchile/bert-base-spanish-wwm-uncased`) for embeddings; `facebook/opt-125m` and `google/flan-t5-base` for LLM classification
- **SciPy** — Wilcoxon signed-rank test

## Structure

```
├── notebooks
│   ├── TP2_part1_logistic_regression.ipynb   # Synthetic data experiments
│   └── TP2_part2_text_classification.ipynb   # TF-IDF, BERT, LLM zero/few-shot, statistical test
├── report
    └── TP2_logistic_regression_report.pdf
```

## How to run

1. Install dependencies: `torch`, `optuna`, `nltk`, `scikit-learn`, `transformers`, `scipy`, `matplotlib`.
2. Download NLTK resources (Spanish stopwords, WordNet) on first run.
3. Part 1 is self-contained and runs on synthetic data — no external dataset needed.
4. Part 2 requires the FEINA dataset (financial text complexity corpus); running the full LLM zero-shot/few-shot classification over ~10,600 samples took 12–24 minutes per model/configuration on a Colab T4 GPU — expect similar runtimes.

## Limitations and future work

- The LLM experiments used small, general-purpose models without fine-tuning; larger or domain-adapted models would be a natural next step.
- BERT was used only as a frozen feature extractor; fine-tuning it end-to-end (rather than pairing it with a linear classifier) would likely close more of the gap with its theoretical capacity.
- The Friedman test across all four treatments was planned but not completed in this run (cached LLM predictions weren't available for the 30-split evaluation) — worth revisiting for a full comparison across all methods.

## Academic context

Practical Assignment 2 for the *Artificial Intelligence* course (IC-6200), School of Computer Engineering, Costa Rica Institute of Technology. Developed as a team by Josué Quintana Serrano.

## References

- Devlin, J. et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL*.
- Cañete, J. et al. BETO: Spanish BERT. `dccuchile/bert-base-spanish-wwm-uncased`.
- Zhang, S. et al. (2022). OPT: Open Pre-trained Transformer Language Models.
- Chung, H. W. et al. (2022). Scaling Instruction-Finetuned Language Models (FLAN-T5).
- Akiba, T. et al. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.
- Wilcoxon, F. (1945). Individual Comparisons by Ranking Methods. *Biometrics Bulletin*.
