# Accuracy, latency and energy use of industrial anomaly detection on an embedded GPU

This repository accompanies a research manuscript that has been submitted to *Sustainable Computing: Informatics and Systems* (Elsevier). It provides an overview of the study, the architecture and result figures, and summary tables of the main measurements.

The repository is a project page. It does not contain the implementation. Scripts, configuration files and raw measurement logs are available on request (see [Data and materials](#data-and-materials)).

![Graphical abstract](figures/graphical_abstract.png)

## Authors

| Author | Affiliation | ORCID |
|---|---|---|
| Vu Minh Anh Nguyen<sup>a,1</sup> | Department of Artificial Intelligence, FPT University, Ho Chi Minh City, Vietnam | [0009-0007-8206-3329](https://orcid.org/0009-0007-8206-3329) |
| Cao-Phuc Ha<sup>a,1</sup> | Department of Artificial Intelligence, FPT University, Ho Chi Minh City, Vietnam | [0009-0004-7024-5166](https://orcid.org/0009-0004-7024-5166) |
| Trung Nguyen Quoc<sup>a,b,*</sup> | Department of Artificial Intelligence, FPT University, Ho Chi Minh City, Vietnam; Department of Cybernetics and Biomedical Engineering, Faculty of Electrical Engineering and Computer Science, VSB-Technical University of Ostrava, Ostrava, Czechia | [0000-0002-5500-3554](https://orcid.org/0000-0002-5500-3554) |
| Huy Nguyen Xuan<sup>a</sup> | Department of Artificial Intelligence, FPT University, Ho Chi Minh City, Vietnam | [0009-0007-4947-4003](https://orcid.org/0009-0007-4947-4003) |
| Vinh Truong Hoang<sup>c</sup> | Faculty of Information Technology, Ho Chi Minh City Open University, Ho Chi Minh City, Vietnam | [0000-0002-3464-3894](https://orcid.org/0000-0002-3464-3894) |

<sup>1</sup> These authors contributed equally to this work. <sup>*</sup> Corresponding author of the manuscript.

## Overview

Industrial visual inspection increasingly runs on embedded GPUs placed next to the camera. On such devices, detection accuracy, latency and energy per inspected image must be balanced within a small power budget.

The study evaluates four established unsupervised anomaly detectors on an NVIDIA Jetson Orin Nano Super (8 GB):

- a convolutional autoencoder;
- PaDiM;
- PatchCore;
- EfficientAD.

All four were evaluated on the four printed circuit board categories (PCB1 to PCB4) of the VisA benchmark. The detectors were converted from PyTorch through ONNX to TensorRT engines in FP32, FP16 and INT8 precision. They were then measured at three clearly separated scopes:

- **S1 engine level:** execution of the TensorRT engine only.
- **S2 single call:** one inference call including host and device copies.
- **S3 end to end:** the complete file-based inspection pipeline.

The measurements cover four device power modes, batch sizes from 1 to 32 and 300 s sustained runs.

The study does not propose a new detection algorithm. Its contribution is a transparent measurement of where time and energy are spent when established detectors are deployed on an embedded GPU.

## Main findings

- The intermediate **15 W and 25 W power modes gave the lowest engine energy per image** for all detectors: 8.6 to 9.7 mJ for the three lighter networks. The 7 W mode was the least energy-efficient despite its lowest power.
- **Batching raised throughput by up to 25% but did not reduce energy per image**, because power rose with throughput.
- **Sustained operation drew 16 to 21% more mean power than short benchmark runs.** Energy figures from short runs therefore underestimate the steady-state energy of continuous operation (300 s runs).
- In the complete autoencoder pipeline, **image loading and preprocessing took 90 to 92% of the latency**. Faster inference engines therefore changed application throughput very little.
- **Numerical portability was detector specific.** The autoencoder kept its accuracy after TensorRT conversion. The EfficientAD engine lost 0.09 to 0.47 in image-level AUROC.

## Architecture

**Evaluated detectors and the stages executed on the GPU (TensorRT engine) and on the CPU**

![Detector structures](figures/architecture/fig1_detector_structures.png)

**Deployment path and measurement scopes S1 to S3**

![Deployment path and measurement scopes](figures/architecture/fig2_deployment_path_and_scopes.png)

**Deployment target and per-image inspection pipeline**

![Deployment target](figures/architecture/fig3_deployment_target.png)

## Results

| Figure | Content |
|---|---|
| ![](figures/results/fig4_engine_throughput.png) | Engine throughput on PCB1 by detector and precision (25 W mode) |
| ![](figures/results/fig5_auroc_after_conversion.png) | Image-level AUROC along the conversion path (autoencoder and EfficientAD) |
| ![](figures/results/fig6_power_modes_energy.png) | Throughput against power and energy per image in the four power modes |
| ![](figures/results/fig7_pipeline_latency.png) | Stage-wise end-to-end latency per image |
| ![](figures/results/fig8_robustness.png) | AUROC under four image corruptions |
| ![](figures/results/fig9_training_data_fraction.png) | AUROC against the fraction of normal training images |
| ![](figures/results/fig10_cross_category_transfer.png) | Cross-category transfer between PCB categories |
| ![](figures/results/fig11_accuracy_vs_throughput.png) | Accuracy against engine throughput |

### Summary tables

The values below are taken from the manuscript. The complete tables are provided as CSV files in [`results/`](results/).

**Power modes, TensorRT FP16, PCB1** ([CSV](results/power_modes_fp16_pcb1.csv))

| Detector | 7 W | 15 W | 25 W | MAXN |
|---|---|---|---|---|
| Autoencoder, energy (mJ/img) | 16.0 | 9.0 | **8.6** | 9.1 |
| PaDiM backbone, energy (mJ/img) | 16.3 | **9.7** | 9.9 | 10.0 |
| PatchCore backbone, energy (mJ/img) | 16.3 | **9.6** | 9.8 | 9.9 |
| EfficientAD, energy (mJ/img) | 240.3 | **129.7** | 134.7 | 139.0 |

**End-to-end pipeline, autoencoder, TensorRT FP16, PCB1, 25 W** ([CSV](results/pipeline_latency_fp16_pcb1_ms.csv))

| Protocol | Load (ms) | Preprocess (ms) | Inference incl. copies (ms) | Total (ms) | Images/s |
|---|---|---|---|---|---|
| A (OpenCV/NumPy) | 30.8 | 5.0 | 3.4 | 39.7 | 25.2 |
| B (torchvision) | 29.45 | 15.08 | 3.31 | 48.40 | 20.7 |

The same engine reached 1,429 images/s at the engine level (scope S1).

Further CSV files:
- [`baseline_pytorch_auroc.csv`](results/baseline_pytorch_auroc.csv): detection performance in PyTorch.
- [`conversion_auroc_throughput_25W.csv`](results/conversion_auroc_throughput_25W.csv): AUROC and throughput along the conversion path.
- [`batch_size_autoencoder_fp16_25W.csv`](results/batch_size_autoencoder_fp16_25W.csv): batch size sweep.
- [`sustained_300s_fp16_pcb1.csv`](results/sustained_300s_fp16_pcb1.csv): sustained-load runs.

### Notes on interpretation

- The TensorRT engines of PaDiM and PatchCore contain the ResNet-18 backbone only. Their Gaussian and nearest-neighbour scoring runs on the CPU. Their AUROC after conversion was not measured, and their pipeline latencies exclude the scoring stage.
- The INT8 engines were built without a calibration cache. INT8 throughput values are valid performance measurements, but INT8 accuracy values do not represent a calibrated INT8 deployment.
- Power is the mean of the on-board VDD_IN telemetry (tegrastats). It was not calibrated against an external meter. The reported energy per image covers engine execution only.

## Experimental setup

| Component | Configuration |
|---|---|
| Device | NVIDIA Jetson Orin Nano Super developer kit, 8 GB |
| GPU / CPU | Ampere GPU, 1,024 CUDA cores, 32 tensor cores / 6-core Arm Cortex-A78AE |
| Software | JetPack 6.1 (L4T R36.4.7), CUDA 12.6, cuDNN 9.3 |
| Frameworks | Python 3.10, PyTorch 2.5.0, anomalib 2.3.3 |
| Runtimes | TensorRT 10.3.0.30, ONNX Runtime 1.23.2 (CPU execution provider) |
| Dataset | VisA, categories PCB1 to PCB4, images resized to 256 × 256 |
| Default power mode | 25 W (power mode sweep: 7 W, 15 W, 25 W, MAXN) |
| Power telemetry | tegrastats, VDD_IN rail, 500 ms interval |

## How to use this repository

1. Start with the overview and the graphical abstract above for the purpose and main results.
2. Use the architecture figures to see which stages of each detector run on the GPU and which run on the CPU, and which pipeline stages each measurement scope covers.
3. Use the CSV files in `results/` to reuse the reported values. Each file name states the precision, category and power mode.
4. To reproduce the measurements, use the configuration in the table above. Request the scripts and logs as described below.

## Data and materials

- **Dataset:** the VisA dataset is publicly available under the CC BY 4.0 licence: [amazon-science/spot-diff](https://github.com/amazon-science/spot-diff). The PCB image shown in the architecture figures is taken from VisA.
- **Code, configuration files and raw logs:** available from the authors upon reasonable request, for example to editors and reviewers during peer review.

## Citation

If you use the figures or results, please cite the manuscript. The reference will be updated after publication.

```bibtex
@unpublished{nguyen_ha_2026_anomaly_energy,
  author = {Nguyen, Vu Minh Anh and Ha, Cao-Phuc and Nguyen Quoc, Trung and Nguyen Xuan, Huy and Truong Hoang, Vinh},
  title  = {Accuracy, latency and energy use of industrial anomaly detection on an embedded {GPU}},
  note   = {Manuscript submitted to Sustainable Computing: Informatics and Systems},
  year   = {2026}
}
```

Vu Minh Anh Nguyen and Cao-Phuc Ha contributed equally to this work.

Please also cite the VisA dataset:

```bibtex
@inproceedings{zou2022spot,
  author    = {Zou, Yang and Jeong, Jongheon and Pemula, Latha and Zhang, Dongqing and Dabeer, Onkar},
  title     = {{SPot-the-Difference} Self-supervised Pre-training for Anomaly Detection and Segmentation},
  booktitle = {Computer Vision -- ECCV 2022},
  series    = {Lecture Notes in Computer Science},
  volume    = {13690},
  publisher = {Springer, Cham},
  pages     = {392--408},
  year      = {2022},
  doi       = {10.1007/978-3-031-20056-4_23}
}
```

## Contact

Cao-Phuc Ha, Department of Artificial Intelligence, FPT University, Ho Chi Minh City, Vietnam
E-mail: caophucai@gmail.com
