# SLUMA-CA: System One Foundation Model for Multimodal Ultrasound Liver Understanding

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Release](https://img.shields.io/badge/Release-Preprint%20Core-C46D53.svg)](#repository-structure)
[![medRxiv](https://img.shields.io/badge/medRxiv-10.64898%2F2026.12.31.26371212-B31B1B.svg)](https://doi.org/10.64898/2026.12.31.26371212)

Official core repository accompanying the manuscript:

> **System One Foundation Model for Multimodal Ultrasound Liver Understanding**  
> Yusi Huang<sup>1†</sup>, Shuyi Zhang<sup>1†</sup>, Han Liu<sup>2,3†</sup>, Liyun Xue<sup>2</sup>, Dong Jiang<sup>4</sup>, Jinghao Yang<sup>2</sup>, Yuli Zhu<sup>5</sup>, Hongcheng Guo<sup>1\*</sup>, Hong Ding<sup>2,6\*</sup>  
> <sup>1</sup>School of Data Science, Fudan University · <sup>2</sup>Department of Ultrasound, Huashan Hospital, Fudan University · <sup>3</sup>Shanghai Institute of Medical Imaging · <sup>4</sup>Eastern Hepatobiliary Surgery Hospital, Naval Medical University · <sup>5</sup>Zhongshan Hospital, Fudan University · <sup>6</sup>National Clinical Research Center for Aging and Medicine, Huashan Hospital, Fudan University  
> medRxiv 2026.12.31.26371212 · https://doi.org/10.64898/2026.12.31.26371212  
> <sup>†</sup>Equal contribution · <sup>\*</sup>Corresponding authors: `guohc@fudan.edu.cn`, `ding_hong@fudan.edu.cn`

<p align="center">
  <img src="assets/sluma_ca_overview.png" alt="SLUMA-CA Study Cohort and Model Architecture Overview" width="100%"/>
</p>

---

## Highlights

- **Non-generative System One multimodal triage**: Built on a locally deployable 4-billion-parameter backbone (`Qwen3.5-4B`), SLUMA-CA jointly estimates **hepatic steatosis** ($\ge\mathrm{S1}$), **significant liver fibrosis** ($\ge\mathrm{F2}$), and **metabolic dysfunction-associated steatohepatitis (MASH)** directly from routine multiview grayscale B-mode ultrasound and 18 outpatient clinical variables without free-text generation.
- **Conflict-aware cross-modal calibration**: Retains an independent image-only anchor ($\ell_{\mathrm{img},t}$, minimum weight $w_{\mathrm{img},t} \ge 0.15$) alongside early-fusion ($\ell_{\mathrm{early},t}$) and clinical-only ($\ell_{\mathrm{clin},t}$) logits, calibrating the fused risk using cross-modal disagreement and clinical data completeness $r \in [0, 1]$:

$$\ell_{\mathrm{final},t} = w_{\mathrm{img},t} \cdot \ell_{\mathrm{img},t} + w_{\mathrm{early},t} \cdot \ell_{\mathrm{early},t} + w_{\mathrm{clin},t} \cdot r \cdot \ell_{\mathrm{clin},t} + w_{\mathrm{conf},t} \cdot r \cdot \lvert p_{\mathrm{early},t} - p_{\mathrm{img},t}\rvert \cdot (\ell_{\mathrm{img},t} - \ell_{\mathrm{early},t}) + b_t$$

- **Multicenter generalization**: Evaluated across **921 patients from 17 clinical sources** (two scanner platforms: Siemens ACUSON Sequoia and Canon Aplio i900), including two held-out external centers ($n = 127$).
- **Fast local single-GPU deployment**: Encodes each patient's ultrasound views once and reuses visual features across all three endpoints in **2.38 s per task** on a single NVIDIA A100 GPU without transmitting patient data externally.

---

## Key Benchmark Results

| Cohort | Model | Fibrosis ($\ge\mathrm{F2}$) AUROC | Steatosis ($\ge\mathrm{S1}$) AUROC | MASH AUROC | Macro AUROC [95% CI] | Macro Acc. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Internal Test** ($n = 119$) | Image-Only Anchor (DeLoRA) | 0.694 | 0.841 | 0.766 | 0.767 [0.703–0.828] | 67.7% |
| | Clinical-Only | 0.799 | 0.827 | 0.780 | 0.802 [0.740–0.859] | 71.8% |
| | Early Fusion | 0.768 | 0.891 | **0.855** | 0.838 [0.782–0.889] | **76.8%** |
| | **SLUMA-CA** | **0.842** | **0.895** | 0.851 | **0.863** [0.812–0.907] | 73.3% |
| **External Centers** ($n = 127$) | Image-Only Anchor (DeLoRA) | 0.755 | **0.917** | **0.859** | 0.844 [0.786–0.896] | 70.4% |
| | Clinical-Only | 0.854 | 0.795 | 0.760 | 0.803 [0.743–0.858] | 75.2% |
| | Early Fusion | 0.919 | 0.887 | 0.835 | 0.880 [0.832–0.924] | 80.8% |
| | **SLUMA-CA** | **0.924** | 0.902 | 0.834 | **0.887** [0.838–0.930] | **81.6%** |

- **Clinical index comparisons (external complete-case paired)**: On significant fibrosis, SLUMA-CA surpassed **APRI** (+0.114 AUROC, $P = 0.032$), **FIB-4** (+0.306 AUROC, $P < 0.001$), and standalone **pSWE E** (+0.299 AUROC, $P < 0.001$). On hepatic steatosis, grayscale SLUMA-CA surpassed **HSI** (0.902 vs 0.868) and matched scanner-measured **UDFF** (0.902 vs 0.900).
- **Multimodal model benchmarks (external)**: Three-task equal-weighted accuracy of **81.6%**, outperforming GPT-5.5 (79.6%), HuatuoGPT-Vision-2-27B (75.8%), Claude Sonnet 5 (68.5%), Qwen3.8-27B (65.2%), and Lingshu-32B (45.2%).

---

## Repository Structure

At the preprint stage, this lightweight NumPy/SciPy package provides the **Stage 2 conflict-aware calibration module** (including the manuscript's validation-locked parameters and operating thresholds) and **general statistical evaluation utilities** (exact Wilcoxon–Mann–Whitney AUROC, paired stratified bootstrap, decision-curve net benefit, and Bayes-projected NPV), together with unit tests and a CPU smoke test.

```text
SLUMA-CA/
├── assets/
│   └── sluma_ca_overview.png          # Study cohort & SLUMA-CA architecture overview (Figure 1)
├── examples/
│   └── dummy_sluma_ca_logits.json     # Synthetic branch logits for CPU verification
├── scripts/
│   └── run_sluma_ca_demo.sh           # One-command CPU smoke test
├── src/sluma/
│   ├── __init__.py                    # Package exports
│   ├── sluma_ca.py                    # Stage 2 conflict-aware calibration & locked paper weights
│   └── bootstrap_metrics.py           # Exact AUROC, paired stratified bootstrap, DCA & NPV
├── tests/
│   └── test_sluma_ca.py               # Unit tests (pytest)
├── LICENSE
├── pyproject.toml
├── README.md
└── requirements.txt
```

---

## Quick Start

### 1. Install (CPU-only, lightweight NumPy/SciPy)

```bash
pip install -e .
```

### 2. Run the CPU smoke test

Fit Stage 2 calibration on synthetic branch logits (<2 s on CPU, no clinical data required):

```bash
bash scripts/run_sluma_ca_demo.sh
```

Or run directly with the manuscript's validation-locked weights and operating thresholds (`0.427` fibrosis, `0.806` steatosis, `0.434` MASH):

```bash
python3 -m sluma.sluma_ca \
    --input examples/dummy_sluma_ca_logits.json \
    --use-paper-weights
```

### 3. Run unit tests

```bash
pytest
```

---

## Data, Ethics & Release Roadmap

- **Ethics & Clinical Data**: This multicenter study was approved by the Institutional Review Board of Huashan Hospital, Fudan University (`KY2023-056`) and registered in the Chinese Clinical Trial Registry (`ChiCTR2300069459`). Raw ultrasound images and patient-level clinical records are not publicly shared to protect participant privacy; de-identified research data may be requested from the corresponding authors for non-commercial academic use upon peer-reviewed publication.
- **Stage 2 Calibration Parameters**: Validation-locked Stage 2 weights and operating thresholds for all three endpoints are included in `src/sluma/sluma_ca.py` (`PAPER_LOCKED_WEIGHTS`).
- **Stage 1 Weights & Full Training Pipeline**: The base `Qwen3.5-4B` checkpoint is publicly available under its original license. Fine-tuned Stage 1 adapter weights and the complete Stage 1 multi-task training pipeline will be released and archived with a permanent version tag upon peer-reviewed publication.

---

## Citation

If you find SLUMA-CA useful in your research, please cite:

```bibtex
@article{huang2026slumaca,
  title        = {System One Foundation Model for Multimodal Ultrasound Liver Understanding},
  author       = {Huang, Yusi and Zhang, Shuyi and Liu, Han and Xue, Liyun and Jiang, Dong and Yang, Jinghao and Zhu, Yuli and Guo, Hongcheng and Ding, Hong},
  journal      = {medRxiv},
  elocation-id = {2026.12.31.26371212},
  year         = {2026},
  month        = {dec},
  doi          = {10.64898/2026.12.31.26371212},
  url          = {https://doi.org/10.64898/2026.12.31.26371212},
  note         = {Preprint}
}
```

## License

This repository is released under the [MIT License](LICENSE). Clinical use requires independent prospective validation and regulatory clearance.
