<h1 align="center">AeroTTA: Presence-Guided Dual-Granularity Test-Time Adaptation for Open-Vocabulary UAV Segmentation</h1>

<p align="center">
<div style="text-align: center;">
<strong>
Mingzhong Jiang<sup>1</sup>,
Shao-Yuan Li<sup>1,*</sup>,
Junyi Mei<sup>2</sup>,
Sheng-Jun Huang<sup>1</sup>,
Songcan Chen<sup>1</sup>
</strong><br>
<sup>1</sup>Nanjing University of Aeronautics and Astronautics, Nanjing, China<br>
<sup>2</sup>The University of Melbourne, Melbourne, Australia<br>
</div>
  
</p>

## Abstract

Open-vocabulary semantic segmentation enables recognition beyond fixed
taxonomies, yet its application to low-altitude UAV imagery remains challenging
due to substantial scale and viewpoint variations, which induce uneven
category-wise spatial responses and pronounced category confusion. To address
these issues, we propose AeroTTA, a test-time adaptation framework for
open-vocabulary UAV semantic segmentation. AeroTTA first performs
presence-guided class-aware evidence mining to construct sparse, conflict-free
spatial evidence for each category, preventing test-time supervision from
concentrating on a few dominant categories. Building on this evidence, we
introduce a dual-granularity collaborative calibration mechanism. A local
branch constructs Presence-Tempered Spatial Targets (PTSTs) to temper overly
strong local responses, while a global branch calibrates image-level presence
scores to reinforce present categories and suppress absent ones. This joint
calibration suppresses spurious responses in ambiguous regions and alleviates
category confusion. AeroTTA updates only a small set of LoRA parameters,
requiring neither source data nor target annotations. Experiments demonstrate
state-of-the-art performance on UAV benchmarks, achieving an average 2.1% mIoU
improvement over existing methods, with favorable generalization and
transferability. 



## Environment Setup


Create the environment from the provided file:

```bash
conda env create -f environment.yml
conda activate aerotta
```

Install the full MMCV package after PyTorch is available:

```bash
mim install "mmcv==2.1.0"
```

## Checkpoint and Data

### SAM3 Checkpoint

Place the SAM3 checkpoint at:

```text
weight/sam3.pt
```

### Dataset Preparation

Place the five evaluation datasets under `AeroTTA/data`. The released
configurations expect the following minimum directory structure:

```text
AeroTTA/
`-- data/
    |-- potsdam/
    |   |-- img_dir/
    |   |   `-- val/
    |   `-- ann_dir/
    |       `-- val/
    |-- vaihingen/
    |   |-- img_dir/
    |   |   `-- val/
    |   `-- ann_dir/
    |       `-- val/
    |-- UAVid/
    |   |-- img_dir/
    |   |   `-- test/
    |   `-- ann_dir/
    |       `-- test/
    |-- UDD5/
    |   `-- val/
    |       |-- src/
    |       `-- gt/
    `-- VDD/
        `-- test/
            |-- src/
            `-- gt/
```

Potsdam, Vaihingen, and UAVid use `.png` images and `.png` masks. UDD5 and
VDD use `.JPG` images and `.png` masks. Each image and its annotation must
share the same filename stem. If a different directory layout is used, update
`data_root` and `data_prefix` in the corresponding `configs/cfg_*.py` file.

Dataset downloads:

- **ISPRS Potsdam:** [official benchmark](https://www.isprs.org/education/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx), [Google Drive](https://drive.google.com/drive/folders/1w3EJuyUGet6_qmLwGAWZ9vw5ogeG0zLz?usp=sharing), or [OpenDataLab](https://opendatalab.com/ISPRS_Potsdam/download). Download `2_Ortho_RGB.zip` and `5_Labels_all_noBoundary.zip`.
- **ISPRS Vaihingen:** [official benchmark](https://www2.isprs.org/commissions/comm2/wg4/benchmark/2d-sem-label-vaihingen/) or [Google Drive](https://drive.google.com/drive/folders/1w3NhvLVA2myVZqOn2pbiDXngNC7NTP_t?usp=sharing). Download `ISPRS_semantic_labeling_Vaihingen.zip` and `ISPRS_semantic_labeling_Vaihingen_ground_truth_eroded_COMPLETE.zip`.
- **UAVid:** [official download page](https://www.uavid.nl/#download).
- **UDD5:** [official repository](https://github.com/MarcWong/UDD).
- **VDD:** [official repository](https://github.com/RussRobin/VDD).

For the Potsdam, Vaihingen, and UAVid conversion/cropping protocol, refer to
the [SegEarth-OV dataset preparation guide](https://github.com/likyoo/SegEarth-OV/blob/main/dataset_prepare.md).



## Model evaluation

The launcher uses one GPU and does not start tmux by default. For example:

```bash
python lora-tta/eval.py tta-configs/cfg_uavid.py 
```

Replace `cfg_uavid.py` with `cfg_udd5.py`, `cfg_vdd.py`, `cfg_potsdam.py`, or
`cfg_vaihingen.py` to evaluate another dataset.

## Results

<p align="center">
  <img src="assets/zhu.png" width="70%" alt="Main experimental results">
  <br>
  <em>Main results.</em>
</p>

<p align="center">
  <img src="assets/fu.png" width="70%" alt="Extended experimental results">
  <br>
  <em>Extended results.</em>
</p>

## Segmentation Visualization

<p align="center">
  <img src="assets/visual.png" width="100%" alt="Qualitative segmentation visualization">
</p>

## Acknowledgements

This work was supported by the National Key R&D Program of China
(2024YFB3311401), NSFC (62576168), and the Fundamental Research Funds for the
Central Universities (NXD2026008).

AeroTTA is built upon [SAM 3](https://github.com/facebookresearch/sam3) and
[SegEarth-OV3](https://github.com/earth-insights/SegEarth-OV-3). We sincerely thank the authors for making
their models and code publicly available.
