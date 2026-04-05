# PHO-Agents: A Multi-Agent LLM Framework for Health Outcome Prediction

> **Integrating structured EHR modeling with collaborative LLM reasoning for clinical decision support.**

---

## Overview

Predicting health outcomes from electronic health records (EHRs) is challenging because traditional models rely on structured data and often ignore external medical knowledge. **PHO-Agents** addresses this by combining longitudinal EHR encoding with a multi-agent LLM system to improve both predictive performance and clinical interpretability.

### How It Works

1. **EHR Encoder** — Structured EHR sequences are encoded to produce attention-based representations and initial logits.
2. **Data Agent** — Converts EHR model outputs into natural-language patient summaries.
3. **Retrieval Agent** — Gathers relevant clinical guidelines via retrieval-augmented generation.
4. **Research & Practical Doctor Agents** — Independently assess the patient from different clinical perspectives.
5. **Leader Agent** — Synthesizes all agent analyses into a unified reasoning output.
6. **Fusion** — Logit-level fusion of EHR model outputs and LLM agent outputs produces final predictions and explanation reports.

<img src="assets/framework.png" alt="PHO-Agents Framework" width="600"/>


---

## Evaluated Cohorts

| Cohort | Task | Outcome Window |
|---|---|---|
| Acute Kidney Injury (AKI) | In-hospital mortality | During admission |
| Chronic Kidney Disease (CKD) | AKI onset | Within 2 years |
| Cancer / ICI | Immune-related adverse events | Within 1 year |

### Key Results

PHO-Agents outperformed all single-agent and multi-agent LLM baselines across every cohort. On the AKI mortality task, it achieved a **PR-AUC of 90.20 ± 2.07**, compared to 56.46 ± 2.98 for the best single-agent baseline. Ablation studies confirmed that both multi-agent reasoning and logit-level fusion independently contribute to performance gains.

---

## Repository Structure

```
PHO-Agents/
├── environment.yml             # Conda environment specification
├── ehr_datasets/               # Dataset preprocessing and processing notebooks
│   ├── aki.preprocessing.ipynb
│   ├── aki.processing.ipynb
│   ├── ckd.preprocessing.ipynb
│   ├── ckd.processing.ipynb
│   ├── ici.preprocessing.ipynb
│   └── ici.processing.ipynb
├── ehr_models/                 # EHR-based sequential model
│   ├── train_test.py           # Model training and evaluation
│   └── importance.py           # Feature importance extraction
├── collaboration.py            # Multi-agent collaboration pipeline
├── agents_outs.py              # Collect and format agent outputs
└── fusion.ipynb                # Logit-level fusion and final results
```

---

## Getting Started

### Prerequisites

- [Conda](https://docs.conda.io/en/latest/) (Miniconda or Anaconda)
- Python 3.8+
- An LLM API key (e.g., OpenAI / compatible provider) configured in your environment

### 1. Set Up Environment

```bash
conda env create -f environment.yml
conda activate pho-agents   # replace with actual env name if different
```

### 2. Data Processing

Navigate to the dataset folder and run the notebooks for your target cohort (`aki`, `ckd`, or `ici`):

```bash
cd ehr_datasets
# Open and run in order:
# {dataset_name}.preprocessing.ipynb
# {dataset_name}.processing.ipynb
```

> Repeat for each cohort you wish to evaluate.

### 3. Train the EHR-Based Model

```bash
cd ehr_models
python train_test.py    # trains and evaluates the EHR encoder
python importance.py    # extracts feature importance scores
```

### 4. Run the Multi-Agent System

```bash
cd ..   # return to PHO-Agents root
python collaboration.py   # runs the multi-agent reasoning pipeline
python agents_outs.py     # collects and formats agent outputs
```

### 5. Fusion & Final Results

Open and run `fusion.ipynb` to perform logit-level fusion and generate final predictions and explanation reports.

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{phoagents2025,
  title   = {PHO-Agents: A Multi-Agent LLM Framework for Health Outcome Prediction from Electronic Health Records},
  author  = {[Authors]},
  journal = {[Venue]},
  year    = {2025}
}
```

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Acknowledgements

We thank the clinical teams and data providers behind the AKI, CKD, and ICI cohorts used in this study.