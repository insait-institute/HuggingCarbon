# <img src="assets/hugging-face-logo.jpg" alt="Hugging Face logo" width="40"> HuggingCarbon

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/2605.01549)
[![Website](https://img.shields.io/badge/Project-Website-brightgreen)](https://insait-institute.github.io/HuggingCarbon-Website/)
[![ICML 2026](https://img.shields.io/badge/Accepted-ICML%202026-blue)](https://icml.cc/)
[![Nebius Science Award](https://img.shields.io/badge/Nebius-Papers%20That%20Matter-purple)](https://nebius.science/stories/icml-papers-that-matter)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)


Training modern AI models can require substantial computational resources, leading to non-negligible energy use and carbon emissions. Although the environmental impact of AI is increasingly recognized by researchers and policymakers, systematic estimates remain limited for two central questions: **how large is the problem today, and how large might it become in the near future?**

**HuggingCarbon** provides a scalable pipeline for estimating the training-related carbon emissions of widely used Hugging Face models (Downloads>5,000). The framework combines public model metadata, hardware disclosures, compute information, regional electricity carbon intensities, and LLM-assisted evidence extraction.

This repository contains a Jupyter notebook-based research pipeline to illustrate and extend the analysis. For detailed methods, please refer to our paper **[“Hugging Carbon: Quantifying the Training Carbon Emissions of AI Models at Scale,”](https://arxiv.org/abs/2605.01549)**.

<p align="center">
  <img src="assets/concept_new.png" alt="concept figure" width="950">
</p>

🚀 **August 2026: The official [Hugging Carbon website](https://insait-institute.github.io/HuggingCarbon-Website/) is now live!** 🚀

🎉 **July 2026: Hugging Carbon is selected among [ICML 2026 Papers That Matter](https://nebius.science/stories/icml-papers-that-matter) by Nebius Science.** 🎉

✨ **May 2026: Hugging Carbon is accepted at ICML 2026** ✨


## Pipeline

Run notebooks in this order:

| Step | Notebook | Role |
|------|----------|------|
| 1 | `HF_Repos_Retrieve_and_Analysis_with_LLM_Agent.ipynb` | Pull HF model metadata; optional LLM agent to extract GPU / training evidence |
| 2 | `NLP_emissions_calculation.ipynb` | Tiered emissions estimation for NLP models |
| 3 | `CV_emissions_calculation.ipynb` | Tiered emissions estimation for vision models |
| 4 | `Aggregate_Emissions.ipynb` | Merge NLP + CV; region fixes, manual disclosures, MoE adjustments |

```mermaid
flowchart LR
  HF[HF Hub metadata] --> Agent[LLM agent optional]
  Agent --> NLP[NLP emissions]
  Agent --> CV[CV emissions]
  NLP --> Agg[Aggregate]
  CV --> Agg
  OWID[Our World in Data EF] --> NLP
  OWID --> CV
  Agg --> Final[Final CSV]
```

**Primary deliverable:** `Data/HF_models_over_5000_downloads_training_emissions.final.cleaned.moe_adjusted.csv`

## External APIs & data sources

| Service | Used in | Auth | Purpose |
|---------|---------|------|---------|
| [Hugging Face Hub](https://huggingface.co/docs/hub/api) | `HF_Repos_Retrieve_...ipynb` | `HF_TOKEN` (via `huggingface_hub.login`) | `list_models()` metadata |
| [OpenAI Responses API](https://platform.openai.com/docs/api-reference/responses) | `HF_Repos_Retrieve_...ipynb` | `OPENAI_API_KEY` | Structured extraction + `web_search` tool |
| Hugging Face raw README URLs | `HF_Repos_Retrieve_...ipynb` | None (public repos) | Fallback README fetch via `requests` |
| [Our World in Data](https://ourworldindata.org/grapher/carbon-intensity-electricity) | `Aggregate_Emissions.ipynb` | None | Country electricity carbon intensity CSV/JSON |

No other third-party APIs are required. Set secrets via environment variables (see `.env.example`); do not commit keys.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then edit .env
```

For the HF notebook, either export `HF_TOKEN` or call `login()` with your token. For the LLM agent section, export `OPENAI_API_KEY`.

## Data layout

```
Data/
├── huggingface_all_models_SDK_300w.csv      # HF metadata snapshot (~500 MB)
├── huggingface_models_for_carbon_0920.csv   # Filtered subset for carbon analysis
├── huggingface_model_readmes.csv
├── NLP/                                     # NLP branch tables & agent outputs
├── CV/                                      # CV branch tables, calc helpers, agent outputs
└── HF_models_over_5000_downloads_*.csv      # Aggregated / cleaned final tables
```

`Data/CV/calc_class.py` — FLOPs estimators for ViT, CNN, diffusion, etc.

### Large files & Git

Several CSVs are **hundreds of MB**. If you push to GitHub, consider [Git LFS](https://git-lfs.github.com/) for files over ~50 MB (especially `huggingface_all_models_SDK_300w.csv`).

### Re-running from scratch

The repo ships **final and late-stage intermediates**. Many earlier pipeline artifacts are **not** checked in (they are regenerated by running notebooks). Notable gaps if you rerun everything:

| Missing path | Needed by |
|--------------|-----------|
| `Data/CV/CV_flops_extracted.csv` | Start of `CV_emissions_calculation.ipynb` |
| `Data/NLP/Agent_output/agent_NLP_GPU_*.csv/jsonl` (partial set present) | LLM agent section in HF notebook |
| Intermediate `Data/CV/CV_flops_GPU_merged*.csv` | Mid CV pipeline (produced by earlier cells) |
| `huggingface_all_models_SDK_5w.csv` | `Data/CV/clear_data.py` only (utility script; repo has `*_300w.csv` instead) |

To reproduce end-to-end: run step 1 to refresh HF data, run the LLM agent cells if you need new GPU findings, then run NLP → CV → Aggregate in order.

## Notebooks vs scripts

- **Notebooks** — main reproducible workflow.
- `Data/CV/clear_data.py` — standalone filter script; update the input filename if you use the 300w export instead of `5w`.


## Citation

If you use this repository, the associated data, or the methodology in your work, please cite:

```bibtex
@inproceedings{wang2026huggingcarbon,
  title     = {Hugging Carbon: Quantifying the Training Carbon Emissions of AI Models at Scale},
  author    = {Wang, Xinlei and Ming, Ruibo and Qiu, Jing and Zhao, Junhua and Gu, Jinjin},
  booktitle = {Proceedings of the Forty-Third International Conference on Machine Learning},
  year      = {2026}
}
````


## License and Data Use

The code, notebooks, and scripts in this repository are released under the MIT License.

The data files in this repository are derived from publicly available sources, including Hugging Face Hub metadata, public model cards/READMEs, and other publicly accessible web sources. These source materials may be subject to their own licenses, terms of use, and attribution requirements. We do not claim ownership over the original third-party content.

The released tables provide research-oriented, derived estimates of training-related carbon emissions. They are intended for academic and non-commercial research, reproducibility, and transparency. Users are responsible for ensuring that their use of the underlying source materials complies with the applicable licenses and terms of the original data providers.

If you use this repository, the derived data, or the methodology in academic work, please cite the associated paper.


## Contact
For questions or feedback, please contact: xinlei.wang@insait.ai
