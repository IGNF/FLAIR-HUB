<div align="center">

# FLAIR-HUB
# Multimodal & multitask semantic segmentation of Earth Observation imagery


![Static Badge](https://img.shields.io/badge/Code%3A-lightgrey?color=lightgrey) [![license](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE) <a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
<a href="https://pytorchlightning.ai/"><img alt="Lightning" src="https://img.shields.io/badge/-Lightning-792ee5?logo=pytorchlightning&logoColor=white"></a> &emsp; ![Static Badge](https://img.shields.io/badge/Dataset%3A-lightgrey?color=lightgrey) [![license](https://img.shields.io/badge/License-IO%202.0-green.svg)](https://github.com/etalab/licence-ouverte/blob/master/open-licence.md)


Participate in obtaining more accurate maps for a more comprehensive description and a better understanding of our environment! Come push the limits of state-of-the-art semantic segmentation approaches on a large and challenging dataset. <br> Get in touch at :email: flair@ign.fr


![Alt bandeau FLAIR-HUB](imgs/flair_bandeau.jpg?raw=true)

</div>

## :new: Code update (v2)

This version replaces the original FLAIR-HUB code. The main changes are:

- **Configuration**: reorganized and validated YAML files, bands selected by name, and a complete `resolved_config.yaml` saved by every run and reused by zonal inference.
- **Model**: configurable UPerNet decoder and auxiliary heads; modality fusion by gated residual, window cross-attention or aligned concatenation at selected pyramid levels (instead of concatenation and 1×1 convolution at every level).
- **Training**: cross-entropy + Lovasz-Softmax with optional OHEM; step-based schedules with warmup and cosine decay; full-state recovery checkpoints; synchronized zoom, crop and rotation augmentation, per-modality radiometric augmentation and resolution blur (instead of flips and 90° rotations).
- **Classes**: label codes no longer need to be consecutive (e.g. 1, 5, 12, 40) and predictions are written with these codes. A class with weight 0 is removed from the model outputs, the loss and the metrics (instead of only cancelling its cross-entropy term).
- **Zonal inference**: model, bands and normalization are read from the training run. Windows crossing the image border are completed by mirroring, and the optional `blending` averages neighbouring windows across their seams to avoid visible tile edges, without extra computation.

<div style="border-width:1px; border-style:solid; border-color:#d2db8c; padding-left: 1em; padding-right: 1em; ">

<h2 style="margin-top:5px;">:mag_right:Quicklinks</h2>


- **Entry page :**  [Overall FLAIR-HUB page](https://ignf.github.io/FLAIR/FLAIR-HUB/flairhub.html) <br>

- **Datapaper :** [ISPRS Journal](https://www.sciencedirect.com/science/article/pii/S0924271626001899) / [arXiv Preprint](https://arxiv.org/abs/2506.07080)

- **Dataset links :**  [Dataset link](https://huggingface.co/datasets/IGNF/FLAIR-HUB)

- **Pre-trained models :** [Pretrained models](https://huggingface.co/collections/IGNF/flair-models-684035e78bd5bff99199ff87)

- **Toy dataset direct download :** [Dataset link](https://storage.gra.cloud.ovh.net/v1/AUTH_366279ce616242ebb14161b7991a8461/defi-ia/flair_hub/FLAIR-HUB_TOY_DATASET.zip)

</div>
<hr>

## Context and data

This repository is built on top of the **FLAIR-HUB** dataset, the largest multi-sensor land cover dataset with very-high-resolution (20 cm) annotations, covering 2,528 km² of France. It combines six aligned modalities: aerial imagery, Sentinel-1/2 time series, SPOT imagery, topographic data and historical aerial images. Key figures of the dataset are: <br>

<center>
<table style="width:95%;max-width:600px;">

  <tbody>
    <tr><td>🗺️</td><td>ROI / Area Covered</td><td style="text-align: center">2,822 ROIs / 2,528 km²</td></tr>
    <tr><td>🏛️</td><td>Departments (France)</td><td style="text-align: center">74</td></tr>
    <tr><td>🧩</td><td>AI Patches (512×512 px)</td><td style="text-align: center">241,100</td></tr>
    <tr><td>🖼️</td><td>Annotated Pixels</td><td style="text-align: center">63.2 billion</td></tr>
    <tr><td>🛰️</td><td>Sentinel-2 Acquisitions</td><td style="text-align: center">256,221</td></tr>
    <tr><td>📡</td><td>Sentinel-1 Acquisitions</td><td style="text-align: center">532,696</td></tr>
    <tr><td>📁</td><td>Total Files</td><td style="text-align: center">~2.5 million</td></tr>
    <tr><td>💾</td><td>Total Dataset Size</td><td style="text-align: center">~750 GB</td></tr>
  </tbody>
</table>
</center>

<hr>

## Model

Mono-temporal modalities (aerial, SPOT, elevation) use timm/SMP encoders (e.g. Swin) with a UPerNet decoder. Temporal modalities (Sentinel-1/2) use U-TAE. Features of the other modalities are fused into the feature pyramid of the first active mono-temporal modality (aerial when enabled). Losses combine cross-entropy (optionally with online hard-example mining) and Lovasz-Softmax, with optional auxiliary losses per modality. One or several modalities and segmentation tasks can be enabled.

## Installation

1. Conda env
```
$ conda create -n FLAIRHUB python=3.12 pip -y
```

2. Force torch with GPU support
```
$ conda activate FLAIRHUB
$ pip install torch==2.7.1 torchvision==0.22.1 --extra-index-url https://download.pytorch.org/whl/cu128
```

3. Install flair-hub
```
$ pip install -e .
```

<hr>

## Entry points :mag_right:

#### :file_folder: src/flair_hub --> train, predict and compute metrics at the patch level. <br>
```
$ flairhub --conf_folder /path/configs/train/
```

#### :file_folder: src/flair_zonal_detection --> predict a trained model over larger areas. <br>
```
$ flairhub_zonal --config /path/configs/config_zonal_detection.yaml
```

<hr>

## Configuration for flair-hub :page_facing_up:

`--conf_folder` takes the folder of the five YAML files below ([`configs/train`](configs/train)), or a single YAML file. Relative paths are resolved from the working directory. Each run writes its full configuration to `resolved_config.yaml`.

| File | Content |
|---|---|
| `config_task.yaml` | CSV and output paths, execution stages, training, hardware, checkpoints, logging |
| `config_modalities.yaml` | modalities (bands, normalization, auxiliary loss), preprocessing |
| `config_augmentation.yaml` | geometry shared by inputs and labels, per-modality radiometry and resolution blur |
| `config_models.yaml` | mono-temporal encoder/decoder, temporal model, fusion |
| `config_supervision.yaml` | segmentation tasks, classes, class weights, loss |

#### config_task.yaml

```yaml
experiment:
  output_folder: ../results/ # parent directory of the run
  name: test-flair-hub # run name: output directory, checkpoints and logs
  train_csv: ../toy/TRAIN_FLAIR-INC_TOY.csv
  validation_csv: ../toy/VALID_FLAIR-INC_TOY.csv
  test_csv: ../toy/TEST_FLAIR-INC_TOY.csv # labels optional for prediction without metrics
  metadata_folder: /FLAIR-HUB/GLOBAL_ALL_MTD/ # acquisition dates of temporal inputs

execution:
  train: true
  predict: true # predict the test CSV after training, or from a checkpoint
  metrics_only: false # compute metrics from saved predictions
  write_prediction_files: false # write prediction rasters
  georeference_predictions: true

training:
  duration: {unit: steps, total: 90000} # unit: [steps, epochs]; total includes resumed steps
  validation: {every: 7000}
  batch_size: 2 # per GPU
  seed: 2058167048
  optimizer:
    name: adamw # [adamw, adam, sgd]
    learning_rate: 0.00006
    weight_decay: 0.01
    betas: [0.9, 0.999]
  scheduler:
    name: cosine # [cosine, one_cycle_lr, reduce_on_plateau, cycle_then_plateau, none]
    warmup_steps: 9000 # cosine, one_cycle_lr, cycle_then_plateau
    warmup_ratio: 0.000001 # cosine: initial LR / configured LR
    minimum_lr_ratio: 0.000001 # cosine: final LR / configured LR
    plateau_patience: 10 # reduce_on_plateau, cycle_then_plateau

hardware:
  accelerator: gpu # [gpu, cpu, auto]
  precision: 16-mixed # [16-mixed, bf16-mixed, 32-true]
  num_nodes: 1
  gpus_per_node: 1
  num_workers: 8
  pin_memory: auto # optional
  strategy: auto # optional Lightning strategy

checkpoints:
  initialize_from: null # [null, /path/to/checkpoint.ckpt, /path/to/weights.safetensors]
  reset_task_heads: false # reinitialize the task output layers when initializing from a checkpoint
  resume_from: null # [null, auto, /path/to/full_checkpoint.ckpt]; auto = recovery checkpoint of this run
  best:
    monitor: val_miou
    mode: max
    weights_only: false
    also_save_last: false
  recovery:
    enabled: true
    every_steps: 2000
    directory: recovery_checkpoints
  early_stopping: {enabled: false, patience: 20}

logging:
  progress: true
  checkpoint_messages: true
  verbose_config: false
  copy_input_csv: true
```

#### config_modalities.yaml

`data.modalities` has one entry per modality: `AERIAL_RGBI`, `AERIAL-RLT_PAN`, `DEM_ELEV`, `SPOT_RGBI`, `SENTINEL2_TS`, `SENTINEL1-ASC_TS`, `SENTINEL1-DESC_TS`.

```yaml
data:
  modalities:
    AERIAL_RGBI:
      enabled: true
      band_names: {1: R, 2: G, 3: B, 4: NIR} # file band number -> band name
      input_bands: [NIR, R, G] # network input order, by name
      normalization:
        type: custom # [custom, scaling, without]
        mean: {NIR: 123.675, R: 116.28, G: 103.53}
        std: {NIR: 58.395, R: 57.12, G: 57.375}
      auxiliary_loss: {enabled: true, weight: 0.4}
      dropout_probability: 0.0 # probability of dropping the modality during training
```

- Bands are selected by name (`band_names` + `input_bands`, `mean`/`std` keyed by name) or by position (`input_band_order: [4, 1, 2]`, `mean`/`std` as lists in input order). For temporal rasters, positions refer to the bands within each date.
- Any number of bands can be used, including one (e.g. `band_names: {1: PAN}`). With 3 bands, the pretrained RGB filters are used as is; with another band count, they are adapted by timm.
- `scaling` normalization computes `image * scale + offset` (`scale` and `offset` under `normalization`).
- FLAIR-HUB aerial statistics (train split): mean `{R: 105.66, G: 111.36, B: 102.19, NIR: 106.83}`, std `{R: 52.40, G: 45.81, B: 44.61, NIR: 39.71}`.
- `DEM_ELEV` files store DSM (band 1) and DTM (band 2). Normalization takes one value per network channel (see `elevation` below). Over all FLAIR-HUB patches: DSM mean 326.43 m, std 535.41 m; DSM − DTM mean 4.01 m, std 7.91 m.
- At start-up, one line per network channel gives its source band, name and normalization.

```yaml
data:
  preprocessing:
    sentinel2:
      filter_clouds: true
      maximum_cloud: 1 # [0-100]
      maximum_snow: 1 # [0-100]
      maximum_covered_fraction: 0.05 # maximum share of cloudy/snowy pixels in a kept date
      temporal_average: false # [false, monthly, semi-monthly]
    sentinel1:
      temporal_average: false # [false, monthly, semi-monthly]
    elevation:
      derive_elevation: true # DSM - DTM
      stack_with_dsm: true # input [DSM, DSM - DTM] instead of [DSM - DTM]
```

If no Sentinel-2 date passes the cloud filter, the five least cloudy dates are kept. If no date is available, a masked zero frame is used.

#### config_augmentation.yaml

`geometry` is drawn once per sample and applied to every input and every label. `per_modality` changes input pixel values only, never labels; its entries are skipped when the modality is disabled. `enabled: false` turns everything off.

```yaml
augmentation:
  enabled: true
  geometry: # every input and every label, one draw per sample
    zoom_range: [0.5, 2.0] # < 1 shrinks objects: apparent GSD = native GSD / zoom (0.2 m: 0.5 -> 0.4 m, 2.0 -> 0.1 m)
    crop: {reference_task: AERIAL_LABEL-COSIA, max_class_share: 0.75}
    flip: {horizontal_probability: 0.0, vertical_probability: 0.0}
    rotation: {probability: 0.5, degrees: [-90.0, 90.0]}

  per_modality: # pixel values only, never labels
    AERIAL_RGBI:
      radiometry:
        enabled: true
        mode: hsv # [hsv, gain_offset]; hsv requires 3 bands in [0, 255]
        brightness_delta: 32 # [0, 255] units
        contrast_range: [0.5, 1.5]
        saturation_range: [0.5, 1.5]
        hue_delta: 18 # OpenCV hue units (0-179), 18 = 36 degrees
      resolution_blur: # coarser GSD on the same pixel grid: removes detail, object size unchanged
        enabled: false
        probability: 0.8 # share of blurred samples
        native_gsd: 0.20 # metres
        simulated_gsd: {range: [0.20, 1.00], mean: 0.50, std: 0.15, normal_share: 0.70}
    SPOT_RGBI:
      radiometry:
        enabled: false
        mode: gain_offset # any band count, native units
        per_band_gain_range: [0.9, 1.1]
        per_band_offset_range: [0.0, 0.0]
        global_gain_range: [0.6, 1.4] # optional: one factor for all bands and dates
      resolution_blur:
        enabled: false
        probability: 0.8
        native_gsd: 1.60
        simulated_gsd: {range: [1.60, 3.20], mean: 2.00, std: 0.40, normal_share: 0.70}
```

- Order: resolution blur, zoom, crop, flips, radiometry, rotation. Normalization is applied after augmentation.
- `zoom_range` is the only setting that changes object size in pixels, hence the input GSDs a model is robust to. A model trained on 0.2 m data with `zoom_range: [0.8, 1.2]` only sees objects at an apparent 0.17-0.25 m.
- `crop`: after zooming in, up to ten crop positions are tried until the dominant class of `reference_task` covers less than `max_class_share`.
- `rotation`: the angle is drawn uniformly in `degrees`; uncovered corners are 0 for inputs and ignored for labels.
- `resolution_blur` area-downsamples the input to a GSD drawn from a truncated normal (`mean`, `std`) mixed with a uniform over `range` (`normal_share` of the draws from the normal), then restores it bilinearly to its pixel grid. It applies to any modality, `[C, H, W]` or `[T, C, H, W]`; a time series gets one GSD for all dates.
- `gain_offset` computes `value * gain * global_gain + offset`, with `gain` and `offset` drawn per band; draws are shared across the dates of a time series. `hsv` parameters and `gain_offset` parameters cannot be mixed.
- `hsv` with a band count other than 3 switches to `gain_offset` with its default ranges, with a warning.

#### config_models.yaml

```yaml
model:
  monotemporal:
    encoder:
      name: swin_large_patch4_window12_384.ms_in22k # timm/SMP encoder name
      weights: imagenet # [imagenet, null]
      drop_path_rate: 0.3 # stochastic depth; applied with provider flair_hub, ignored with smp
    decoder:
      name: upernet # e.g. [upernet, unet, unetplusplus, deeplabv3plus]
      provider: flair_hub # [flair_hub, smp]; flair_hub provides upernet only
      upernet_flair_hub_params:
        channels: 768
        pool_scales: [1, 2, 3, 6]
        dropout: 0.1
        norm: sync_batchnorm # [sync_batchnorm, batchnorm, groupnorm]
        align_corners: false
    auxiliary_head: # used by modalities with auxiliary_loss enabled
      channels: 256
      dropout: 0.1
      norm: sync_batchnorm # [sync_batchnorm, batchnorm, groupnorm]

  multitemporal:
    ref_date: '05-15' # MM-DD
    encoder_widths: [64, 64, 64, 128]
    decoder_widths: [32, 32, 64, 128]
    head_hidden_channels: [32, 19] # the output channel count is derived from the active classes
    str_conv_k: 3
    str_conv_s: 1
    str_conv_p: 1
    agg_mode: att_group # [att_group, att_mean, mean]
    encoder_norm: group # [group, batch, instance]
    n_head: 16
    d_model: 256
    d_k: 4
    pad_value: 0
    padding_mode: reflect # [zeros, reflect, replicate, circular]

  fusion: # optional, values below are the defaults
    feature_source: encoder # [encoder, decoder]
    method: gated_residual # [aligned_concat, gated_residual, window_cross_attention]
    levels: [1, 2, 3] # encoder stages 0-3 (/4, /8, /16, /32 for Swin)
    gate_init: -2.0 # initial gate sigmoid(-2) = 0.12
    attention_channels: 128 # window_cross_attention
    attention_heads: 4 # window_cross_attention, divides attention_channels
    window_size: 8 # window_cross_attention
```

#### config_supervision.yaml

```yaml
segmentation_tasks:
  AERIAL_LABEL-COSIA:
    enabled: true
    task_weight: 1.0 # weight of the task loss
    label_band: 1
    classes: # source code -> class name; codes may be non-consecutive
      0: building
      1: greenhouse
      ...
      18: undefined
    class_weights:
      default: 1.0
      exceptions: {15: 0.0, 16: 0.0, 17: 0.0, 18: 0.0} # weight 0 excludes the class
      per_modality_exceptions: {} # e.g. {AERIAL_RGBI: {1: 2.0, 14: 0.5}}
    loss:
      ohem:
        enabled: true
        threshold: 0.7
        minimum_pixels: 100000
        normalize_by: all_pixels # [all_pixels, valid_pixels]
    nomenclature_version: null # optional, saved in checkpoints
```

- Classes with weight 0 and unknown codes are ignored in the loss, the outputs and the metrics. Predictions are written with the source codes.
- mIoU is the macro average over active classes; with several tasks, the checkpoint metric is the mean of the task mIoUs.
- Training and validation rows need at least one annotation; prediction can run without labels.

### Configuration for flair_zonal_detection :page_facing_up:

[`configs/config_zonal_detection.yaml`](configs/config_zonal_detection.yaml):

```yaml
training_artifacts:
  resolved_config: /path/to/run/resolved_config.yaml # of the training run: model, inputs, band order, normalization, tasks
  checkpoint: /path/to/run/checkpoints/best.ckpt # [.ckpt, .safetensors] of the same run

inputs: # one entry per modality enabled in the training run, and only those:
        # [AERIAL_RGBI, AERIAL-RLT_PAN, DEM_ELEV, SPOT_RGBI, SENTINEL2_TS, SENTINEL1-ASC_TS, SENTINEL1-DESC_TS]
        # allowed keys: [raster, dates_file, cloud_mask_raster]
  AERIAL_RGBI:
    raster: /path/to/aerial_mosaic.tif # GeoTIFF with the band layout of the training run
  # SENTINEL2_TS:
  #   raster: /path/to/sentinel2_timeseries.tif # all bands of each date stored consecutively
  #   dates_file: /path/to/dates.txt # required for every *_TS input: one YYYYMMDD date per line
  #   cloud_mask_raster: /path/to/cloud_masks.tif # required when the training run filtered clouds

inference:
  use_gpu: true # [true, false]; falls back to CPU when no GPU is available
  precision: auto # [auto, 32-true, 16-mixed, bf16-mixed]; auto = training precision; always 32-true on CPU
  batch_size: 1 # integer >= 1
  num_workers: 0 # integer >= 0
  patch_size: 2048 # integer > 2 * margin, window size in pixels of the finest input grid
  margin: 512 # integer >= 0 and < patch_size / 2, border removed from each window
  blending: false # [true, false]; cross-fades neighbouring windows over margin / 8 pixels on each side of a seam
                  # (needs margin >= 8; ignored when output_resolution differs from the finest input resolution)
  output_resolution: 0.2 # metres, > 0; nearest-neighbour resampling when it differs from the finest input resolution

output:
  folder: ./results/zonal # created if missing; relative paths in this file are relative to the file itself
  name: aerial_prediction # prefix of the written files
  type: argmax # [argmax, class_prob]; argmax: one band of class codes, class_prob: one uint8 band per class (softmax x 255)
  cloud_optimized_geotiff: true # [true, false]; write the result as a Cloud Optimized GeoTIFF (*_COG.tif)
  write_slicing_grid: false # [true, false]; also save the processing windows as a GeoPackage
```

Input rasters must share a projected CRS in metres with square north-up pixels. Windows crossing the raster border are completed by mirroring.

<hr>

## Inference classes and colors

```yaml
flair_LC =
0    : 'building'                'bâtiment'                   '#db0e9a'
1    : 'greenhouse'              'serre'                      '#9999ff'
2    : 'swimming_pool'           'piscine'                    '#3de6eb'
3    : 'impervious surface'      'zone imperméable'           '#f80c00'
4    : 'pervious surface'        'zone perméable'             '#938e7b'
5    : 'bare soil'               'sol nu'                     '#a97101'
6    : 'water'                   'eau'                        '#1553ae'
7    : 'snow'                    'neige'                      '#ffffff'
8    : 'herbaceous vegetation'   'surface herbacée'           '#55ff00'
9    : 'agricultural land'       'culture'                    '#fff30d'
10   : 'plowed land'             'terre labourée'             '#e4df7c'
11   : 'vineyard'                'vigne'                      '#660082'
12   : 'deciduous'               'feuillu'                    '#46e483'
13   : 'coniferous'              'conifère'                   '#194a26'
14   : 'brushwood'               'broussaille'                '#f3a60d'
15   : 'clear cut'               'coupe'                      '#8ab3a0'
16   : 'ligneous'                'ligneux'                    '#c5dc42'
17   : 'mixed'                   'mixte'                      '#6b714f'
18   : 'undefined'               'indéterminé'                '#000000'

flair_LPIS =
0    : 'Grasses'                 'Herbe prédominante'         '#92d050'
1    : 'Wheat'                   'Blé'                        '#d7e600'
2    : 'Barley'                  'Orge'                       '#e0e000'
3    : 'Maize'                   'Maïs'                       '#fff100'
4    : 'Other cereals'           'Autres céréales'            '#ffff00'
5    : 'Rice'                    'Riz'                        '#e8e8e8'
6    : 'Hemp/Flax/Tobacco'       'Lin/Chanvre/Tabac'          '#dceaf7'
7    : 'Sunflower'               'Tournesol'                  '#d29ead'
8    : 'Rapeseed'                'Colza'                      '#d29ed0'
9    : 'Other oilseed crops'     'Autres oléagineux'          '#ffbe99'
10   : 'Soy'                     'Soja'                       '#ffc000'
11   : 'Other protein crops'     'Autres protéagineux'        '#ff9000'
12   : 'Fodder legumes'          'Légumineuse fourragères'    '#009999'
13   : 'Beetroots'               'Betterave'                  '#808000'
14   : 'Potatoes'                'Pomme de terre'             '#a7a700'
15   : 'Other arable crops'      'Autres arables'             '#89896d'
16   : 'Vineyard'                'Vigne'                      '#f2cfee'
17   : 'Olive groves'            'Oliveraie'                  '#6f6633'
18   : 'Fruit orchards'          'Verger fruits'              '#ac8141'
19   : 'Nut orchards'            'Verger noix'                '#996633'
20   : 'Other permanent crops'   'Autres pérenne'             '#80c1d7'
21   : 'Mixed crops'             'Mélange'                    '#000000'
22   : 'Background'              'Autres'                     '#000000'

```

QGIS styles are provided in [`color-styles`](color-styles).


## 🔎 Filter dataset with the FLAIR-HUB Dataset Browser

A small desktop GUI to browse and download subsets of the IGNF/FLAIR-HUB dataset from Hugging Face, with filters for domain, year, modality or data type.

Requirements:

- Python 3.9+
- Tkinter (usually included; on Linux you may need: `sudo apt-get install python3-tk`)
- Python packages: `huggingface_hub`

Run:
1. Get the `flair-hub-HF-dl.py` file.
2. In a terminal: ```pip install huggingface_hub```
3. Launch: ```python flair-hub-HF-dl.py```

<br><br>


## Reference
Cite the following article if you use the FLAIR-HUB dataset:

```bibtex
@article{GARIOUD2026271,
title = {FLAIR-HUB: Large-scale multimodal dataset for land cover and crop mapping},
author = {Anatol Garioud and Sébastien Giordano and Nicolas David and Nicolas Gonthier},
journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
volume = {237},
pages = {271-300},
year = {2026},
issn = {0924-2716},
doi = {https://doi.org/10.1016/j.isprsjprs.2026.04.017},
url = {https://www.sciencedirect.com/science/article/pii/S0924271626001899},
}
```

```
Anatol Garioud, Sébastien Giordano, Nicolas David, Nicolas Gonthier.
FLAIR-HUB: Large-scale Multimodal Dataset for Land Cover and Crop Mapping.
ISPRS Journal of Photogrammetry and Remote Sensing, Volume 237, 2026.
DOI: https://doi.org/10.1016/j.isprsjprs.2026.04.017
```


## Acknowledgment
The experiments conducted in this study were performed using HPC/AI resources provided by GENCI-IDRIS (Grant 2024-A0161013803, 2024-AD011014286R2 and 2025-A0181013803).

## Dataset license

The "OPEN LICENCE 2.0/LICENCE OUVERTE" is a license created by the French government specifically for the purpose of facilitating the dissemination of open data by public administration.
If you are looking for an English version of this license, you can find it on the [official licence page](https://github.com/etalab/licence-ouverte).<br>
Applicable legislation : This licence is governed by French law.<br>
Compatibility of this licence : This licence has been designed to be compatible with any free licence that at least requires an acknowledgement of authorship, and specifically with the previous version of this licence as well as with the following licences: United Kingdom’s “Open Government Licence” (OGL), Creative Commons’ “Creative Commons Attribution” (CC-BY) and Open Knowledge Foundation’s “Open Data Commons Attribution” (ODC-BY).
