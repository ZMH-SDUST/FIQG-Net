# FIQG-Net: Closed-Loop Generative Image Super-Resolution

### Database, Metric, and Optimization

**Yixiao Li\*, Minghao Zou\*, Xiaoyuan Yang, Peirong Zhang, Hantao Liu, Paul L. Rosin, Weisi Lin, and Wei Zhou**

\* Equal contribution.

[![Dataset](https://img.shields.io/badge/Dataset-SRGen--QA-blue)](https://drive.google.com/file/d/1IL53CERsU21bxAuA53vmSKvbrVWCZvLz/view?usp=drive_link)
[![Code](https://img.shields.io/badge/Code-FIQG--Net-black?logo=github)](https://github.com/ZMH-SDUST/FIQG-Net)

## Overview

Modern generative image super-resolution (SR) methods can recover visually convincing details, but the generated textures do not always agree with the high-resolution reference. Conversely, images with high reconstruction fidelity may appear overly smooth or blurred. This fidelity–perception misalignment poses a challenge for both image quality assessment (IQA) and SR optimization.

We present a closed-loop framework that connects subjective quality assessment, perceptual metric learning, and SR optimization through three components:

- **SRGen-QA:** A subjective quality assessment database tailored to modern generative SR, designed to complement existing SR-IQA databases by covering underrepresented generation-induced distortions.
- **FIQG-Net:** An efficient full-reference SR-IQA model that jointly exploits fidelity and texture statistics through a quadrant-inspired gating mechanism to predict human-aligned perceptual quality directly from whole images, without dense patch sampling.
- **Closed-Loop SR Optimization:** An end-to-end optimization framework that combines structural fidelity constraints with differentiable perceptual guidance from FIQG-Net to improve the balance between reconstruction fidelity and perceptual quality.

## SRGen-QA Dataset

**Download: [SRGen-QA on Google Drive](https://drive.google.com/file/d/1IL53CERsU21bxAuA53vmSKvbrVWCZvLz/view?usp=drive_link)**

SRGen-QA covers both conventional reconstruction artifacts and emerging generation-induced distortions. Subjective quality annotations are collected using a single-stimulus protocol and expressed as mean opinion scores (MOS).

| Property | Description |
| :--- | :--- |
| HR reference images | 19 |
| SR images | 779 |
| SR methods | 16 |
| Upscaling factors | ×2, ×3, ×4, ×8 |
| Reference resolution | Approximately 2K |
| Reference source | DIV2K |
| Method coverage | Diffusion, GAN, attention-based, regression-based, and flow-based SR |
| Subjective annotations | Mean opinion scores (MOS) |

Our database analysis identifies a higher incidence of texture-rich samples with high subjective quality yet low reference fidelity. Controlled training experiments on CVIU and RealSRQ further demonstrate the complementary value of SRGen-QA under the evaluated training protocol.

## FIQG-Net

FIQG-Net (Fidelity–Perception Interaction-Driven Quadrant Gating Network) consists of two branches:

- **Coarse Quality Prediction Branch:** Extracts quality-related features from an SR image using a pretrained CNN and predicts an initial perceptual quality score.
- **Quadrant-Specific Modulation Branch:** Combines fidelity and texture statistics to adaptively modulate the coarse quality score. Its continuous gating function is inspired by the observed quadrant structure of fidelity–texture distributions.

Whole-image processing avoids the computational overhead of dense patch sampling. The model's computational efficiency and differentiability also support its integration into end-to-end SR optimization.

### Quality Assessment Results

Performance of FIQG-Net on the three evaluated SR-IQA benchmarks, as reported in the manuscript:

| Dataset | SRCC ↑ | PLCC ↑ |
| :--- | ---: | ---: |
| SRGen-QA | 0.8836 | 0.9278 |
| CVIU | 0.9771 | 0.9834 |
| RealSRQ | 0.7633 | 0.8228 |

## Closed-Loop SR Optimization

After training FIQG-Net on subjective quality annotations, its predicted quality score can be used as a differentiable perceptual objective alongside an SSIM-based fidelity constraint. This feeds human-aligned perceptual guidance back into SR model training.

The manuscript evaluates this optimization framework on CAMixerSR and BFSR, using objective fidelity metrics, perceptual quality metrics, and subjective quality assessment.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/ZMH-SDUST/FIQG-Net.git
cd FIQG-Net
```

Download SRGen-QA from the link above. The quality assessment experiments in the manuscript use PyTorch 1.7.1, Adam with an initial learning rate of 1e-4, a batch size of 8, and 50 training epochs. See the implementation and the manuscript for model-specific configurations and evaluation protocols.

## Citation

If you find this work useful in your research, please cite our manuscript:

```bibtex
@unpublished{li_closed_loop_sr,
  title  = {Closed-Loop Generative Image Super-Resolution: Database, Metric, and Optimization},
  author = {Li, Yixiao and Zou, Minghao and Yang, Xiaoyuan and Zhang, Peirong
            and Liu, Hantao and Rosin, Paul L. and Lin, Weisi and Zhou, Wei},
  note   = {Manuscript}
}
```

## Acknowledgements

We thank the participants in the subjective quality assessment experiments and the authors of the SR and IQA methods used in this work.

This work was supported in part by the National Natural Science Foundation of China under Grant 62371017.

## Contact

For questions or feedback, please open an issue in this repository.
