# LoRA on a UNet: teach a car segmenter to find teeth

The hands-on part of a LoRA workshop. Three short notebooks teach a 31 M-parameter UNet to segment teeth by training
1.5% of its weights with LoRA, and compare it with the full fine-tuning and from-scratch runs we did beforehand.

| Notebook | What you do | Time |
|---|---|---|
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/K-prog/lora-unet-workshop/blob/main/notebooks/00_intro_unet_and_lora.ipynb) `00_intro_unet_and_lora` | The task, the UNet, LoRA in one picture, what we found. No training. | ~10 min |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/K-prog/lora-unet-workshop/blob/main/notebooks/01_lora_on_carvana.ipynb) `01_lora_on_carvana` | LoRA on a UNet trained on cars: 500 vs 50 images, rank 8 vs 1. | ~20 min |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/K-prog/lora-unet-workshop/blob/main/notebooks/02_lora_on_duts.ipynb) `02_lora_on_duts` | Same runs on a better base, then save and merge the adapter. | ~25 min |
| | Questions | ~5 min |

Each training run is 500 steps: ~50 s on an RTX 4000 Ada, ~2-3 min on a Colab T4 (estimate), ~6-7 min on an Apple M5.

## Quickstart

**Colab:** click a badge, then *Runtime > Change runtime type > T4 GPU*. The first cell clones this repo.

**Your own machine** (Linux, Windows or Mac), with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone https://github.com/K-prog/lora-unet-workshop && cd lora-unet-workshop
uv run jupyter lab notebooks/
```

`uv` installs everything on the first run. The code picks the best device it finds: NVIDIA GPU, Apple GPU, or CPU.
On CPU, notebook 00 is fine, but 500 training steps take about an hour. Use Colab, or set `STEPS = 50` for a rough
run: the IoU then reaches about 0.55 on Carvana and 0.82 on DUTS.

Data and weights download on first use from the [v1.0 release](#release-assets) into `~/.cache/lora_workshop`.

## Repo layout

```
lora_workshop/        all code the notebooks use
  data.py             pick the device, download + load the teeth set, augmentations
  unet.py             milesial UNet, trimmed to our configuration
  lora.py             LoRAConv2d, add_lora, merge_lora, lora_state_dict, count_params
  train.py            load_unet, train (AMP), predict, iou
  viz.py              plots: samples, predictions, losses, scores; show_image / show_gif; the colour palette
notebooks/            00, 01, 02
assets/memes/         memes used in the notebooks (scripts/make_memes.py)
assets/visuals/       animations used in the notebooks (scripts/make_visuals.py)
assets/curation/      accepted / rejected label examples
results/runs/         one JSON per research run (args, IoU, params, time, memory, IoU curve)
results/figures/      README figure (scripts/make_figures.py)
results/rejected_labels.txt   the 91 images removed by curation, with their scores
scripts/research/     the scripts behind every number below
scripts/make_release_data.py  builds teeth_dataset.zip
```

## The task and the data

Binary segmentation: tooth vs background, on intra-oral photos.

**Source:** [DentalAI](https://datasetninja.com/dentalai) (Supervisely format), 2,495 photos with polygons for
Tooth / Caries / Cavity / Crack. License **CC BY 4.0**: "DentalAI" dataset, via Dataset Ninja / Supervisely.
We only use the Tooth polygons.

**Preprocessing:** polygons rendered to masks, images and masks resized to **384 x 256**.

**Curation (2 steps):**

| Step | Rule | Images |
|---|---|---|
| 0. DentalAI | all photos | 2,495 |
| 1. Filter | short side >= 600 px, >= 4 labeled teeth, tooth area > 5% | 900 |
| 2. Label check | 2 "curator" UNets, each trained on one half and predicting the other half. Reject if IoU with the label < 0.70, or > 15% confident tooth pixels with no label (missed teeth), or > 15% labeled pixels the model calls background (sloppy labels) | 809 kept, **91 rejected** |
| Eval | all clean DentalAI valid + test images | **165** |
| Train | best 500 of the 644 clean train images (label agreement, then resolution and sharpness), shuffled so the first *n* are a random subset | **500** |

Accepted (the first 24 training images):
[assets/curation/accepted_samples.jpg](assets/curation/accepted_samples.jpg) ·
rejected (cyan = label, red = curator prediction): [assets/curation/rejected_samples.jpg](assets/curation/rejected_samples.jpg)

Metric: **IoU** of predicted vs true tooth pixels, pooled over the 165 eval images.

## Base models

Same architecture for both: [milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet), 31,037,698 params,
2 classes, `bilinear=False` (ConvTranspose2d upsampling).

| Base | What it learned | How | Zero-shot teeth IoU |
|---|---|---|---|
| `unet_carvana.pth` | cars on a studio background ([Carvana](https://www.kaggle.com/c/carvana-image-masking-challenge)) | milesial's official checkpoint (2 epochs) | 0.245 |
| `unet_duts.pth` | the main object in everyday photos ([DUTS](http://saliencydetection.net/duts/)) | trained by us from scratch on DUTS-TR (10,553 images): 384x256, 20k steps, batch 16, AdamW lr 5e-4 + cosine, CE + Dice, same augmentations, bf16. 68 min on an RTX 4000 Ada | 0.369 (finds the mouth, not the teeth) |

On the released dataset the notebooks print slightly higher zero-shot values: 0.252 and 0.376.

## LoRA implementation

`lora_workshop/lora.py`:

- `LoRAConv2d` wraps a frozen `nn.Conv2d`. Its weight (out, in, k, k) is treated as an out x (in·k·k) matrix.
  `B` (out x r) starts at 0, `A` (r x in·k·k) is random, so training starts from the exact base model.
- **Fused forward:** one conv with `W + B·A` (alpha = r, so the scale is 1).
- `add_lora(model, r)` wraps **all 19 Conv2d** layers. The 4 ConvTranspose2d upsamplers stay frozen.
- `merge_lora` adds `B·A` into `W` and puts the plain conv back: zero inference overhead.
- **BatchNorm:** weights frozen, but running stats keep updating on the new images in train mode.
  `lora_state_dict` ships A, B **and** the BN running stats: **1.8 MB** at r8 vs 118 MB for the full model.

The research runs used an equivalent two-conv form (`conv(x) + B(A(x))`, `scripts/research/lora.py`, which can also put
LoRA on a subset of layers); the fused form gives the same IoU (0.9077 both).

## Results

IoU on the 165 eval images. 384x256, batch 8, 2000 steps, AdamW, warm-up + cosine, one seed unless two values are shown
(seed 0 / seed 1). LoRA lr 3e-3 on DUTS; on Carvana lr 1e-3 unless noted. Full fine-tuning and scratch: lr 3e-4.
Head only and BatchNorm only: lr 1e-3. Every number comes from `results/runs/`.

![IoU vs training images and vs LoRA rank](results/figures/results.png)

**What to train** (500 images)

| Trained | Params | Carvana base | DUTS base |
|---|---|---|---|
| nothing (zero-shot) | 0 | 0.245 | 0.369 |
| head only (last 1x1 conv) | 130 | 0.280 / 0.297 | 0.391 |
| BatchNorm only | 11.8 k | 0.636 | 0.846 |
| LoRA r8, lr 3e-3 | 467 k (1.5%) | 0.890 | **0.908** |
| full fine-tune | 31.0 M | 0.898 / 0.897 | 0.907 |
| from scratch (no base) | 31.0 M | 0.895 | |

**Training images**

| Images | Scratch | Carvana full | Carvana LoRA r8 (lr 1e-3) | Carvana LoRA r8 (lr 3e-3) | DUTS full | DUTS LoRA r8 |
|---|---|---|---|---|---|---|
| 25 | 0.839 | 0.834 | 0.810 | | 0.851 | **0.859** |
| 50 | 0.874 / 0.860 | 0.865 | 0.844 | 0.855 | 0.886 / 0.887 | **0.888 / 0.888** |
| 100 | 0.881 | 0.878 | 0.851 | | 0.887 | **0.888** |
| 200 | 0.894 | 0.894 | 0.873 | 0.890 | 0.900 | **0.901** |
| 500 | 0.895 | 0.898 / 0.897 | 0.874 / 0.877 | 0.890 | 0.907 | **0.908** |

**LoRA rank** (500 images)

| Rank | Trainable params | Carvana (lr 1e-3) | Carvana (lr 3e-3) | DUTS (lr 3e-3) |
|---|---|---|---|---|
| 1 | 58,397 (0.19%) | 0.812 | 0.855 | 0.902 |
| 2 | 116,794 | 0.835 | 0.876 | 0.903 |
| 4 | 233,588 | 0.859 / 0.858 | 0.889 | 0.904 |
| 8 | 467,176 (1.5%) | 0.874 / 0.877 | **0.890** / 0.888 | 0.908 |
| 16 | 934,352 | 0.885 | 0.878 | 0.908 |
| 32 | 1,868,704 (6.0%) | 0.889 | 0.870 | 0.910 |
| 64 | 3,737,408 (12%) | **0.890** | 0.849 | **0.912** |

On the car base, high ranks need the lower learning rate. At 3e-3 they get worse.
The two rank-8 values at lr 3e-3 are the two-conv and the fused LoRA form (see above), both with seed 0.

**Learning rate** (LoRA r8)

| lr | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---|---|---|---|
| Carvana | 0.821 | 0.874 | **0.890** | 0.790 |
| DUTS | | 0.903 | 0.908 | **0.909** |

**Where to put LoRA** (r8)

| Layers | Params | Carvana (lr 1e-3) | DUTS |
|---|---|---|---|
| all 19 convs | 467,176 | **0.874** | **0.908** |
| encoder (inc + down1-4) | 243,928 | 0.861 | 0.906 |
| bottleneck (down3, down4, up1) | 309,248 | 0.770 | |
| decoder (up1-4 + outc) | 223,248 | 0.727 | 0.877 |

**BatchNorm** (LoRA r8)

| BN | Carvana (lr 1e-3) | DUTS |
|---|---|---|
| frozen (eval mode) | 0.832 | 0.906 |
| running stats update (default) | **0.874** | **0.908** |
| stats + affine trained (+11.8 k params) | 0.874 | |

**Training steps** (500 images)

| Steps | 250 | 500 | 1000 | 2000 |
|---|---|---|---|---|
| Carvana LoRA r8 (lr 1e-3) | 0.737 | 0.797 | 0.840 | 0.874 |
| Carvana full | | 0.851 | 0.881 | 0.898 |
| DUTS LoRA r8 | | 0.898 | 0.904 | 0.908 |
| DUTS full | | 0.895 | 0.905 | 0.907 |

**Cost** (DUTS base, 500 images, 2000 steps, alone on an RTX 4000 Ada; other runs shared the GPU, so their times are not comparable)

| | Time | Peak memory | IoU | File |
|---|---|---|---|---|
| LoRA r8 (fused) | 202 s | 2.7 GB | 0.908 | 1.8 MB adapter |
| full fine-tune | 216 s | 2.9 GB | 0.907 | 118 MB model |

- Merging LoRA changes IoU by 6e-5 (at most 9e-4 over all LoRA runs).
- Package check (fp16 + GradScaler, as on a T4): DUTS LoRA r8, 1000 steps = 0.903, merged 0.903, 127 s on the Ada.
- Notebooks (500 steps, LoRA lr 3e-3, ~48 s per run on the Ada). Training is not seeded, so every run differs a little.
  Range over our runs (reruns, the saved notebook outputs, the recorded GIFs): Carvana r8 0.806-0.823,
  50 images 0.813-0.819, r1 0.776-0.790; DUTS r8 0.894-0.897, 50 images 0.874-0.878, r1 0.879-0.884.

### Takeaways

1. **The base matters most.** Carvana + LoRA < training from scratch; DUTS + LoRA > scratch at every data size.
2. **LoRA = full fine-tuning on a good base** with 1.5% of the params, slightly better with 25 images.
3. **Rank barely matters on a good base** (r1 0.902 vs r64 0.912). On the car base, rank 1 is too small (0.855) and rank 4-8 is
   enough (0.89).
4. **LoRA needs a high learning rate:** 3e-3, 10x the 3e-4 we used for full fine-tuning. At 3e-4, LoRA on Carvana only
   reaches 0.821.
5. **Encoder LoRA ≈ all layers**; decoder-only is clearly worse. Head-only fails: the features must adapt.
6. **Small model, small savings:** memory and time barely drop because activations dominate. The big savings come with
   billion-parameter models.
7. **Curation removed ~10% bad labels.**

## Reproduce the research

`scripts/research/` holds the scripts behind every number. They were written for our GPU pod and use hard-coded paths
under `/workspace/lora_workshop` (`data_raw/`, `data_proc/`, `duts/` = DUTS-TR as `img/` + `mask/`, `splits/`, `preds/`,
`exp/` = these scripts + base weights, `code/unet/` = a milesial clone, `runs/`, `logs/`). Adjust the paths to run them
elsewhere. `curate.py` and `rej_grid.py` also need `scipy`.

| Step | Command (from `/workspace/lora_workshop`) | Output |
|---|---|---|
| 1. Masks + stats | `python exp/prep.py` | `data_proc/` (images, tooth masks, `stats.json`) |
| 2. Splits | `python exp/make_splits.py` | curator folds `cur_A/B.txt`, `duts_train.txt` |
| 3. Curators + DUTS base | `bash exp/queue.sh exp/jobs_base.txt 3` | out-of-fold predictions, `unet_duts.pth` |
| 4. Curate | `python exp/curate.py` | `splits/eval.txt`, `train_pool.txt`, `rejected.txt` |
| 5. Experiments | `bash exp/queue.sh exp/jobs_main.txt 4`, `jobs_fill.txt`, `jobs_duts.txt`, then `jobs_fused.txt` and `jobs_rank.txt` with parallel = 1 | `runs/*/<name>.json` |
| 6. Summary | `python exp/summary.py runs/main` | one line per run |

Then `python scripts/make_release_data.py /workspace/lora_workshop` builds the dataset zip and
`python scripts/make_figures.py` (from the repo root) redraws the figure.
`python scripts/make_visuals.py` redraws the animations in `assets/visuals/` (`training_progress` trains LoRA for
500 steps and records it, so it needs a GPU the first time).

## Release assets

Tag **v1.0** ([releases](https://github.com/K-prog/lora-unet-workshop/releases/tag/v1.0)), downloaded automatically by `lora_workshop`:

| File | Size | Contents |
|---|---|---|
| `teeth_dataset.zip` | 22 MB | `teeth/images/*.jpg` (384x256, JPEG q95), `teeth/masks/*.png` (0/255), `train.txt` (500), `eval.txt` (165), `sources.csv` (our name → DentalAI file name) |
| `unet_carvana.pth` | 118 MB | milesial's Carvana checkpoint |
| `unet_duts.pth` | 118 MB | our DUTS-TR pretrained UNet |

## References

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- UNet code and Carvana weights: [milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet)
- DentalAI dataset: [datasetninja.com/dentalai](https://datasetninja.com/dentalai)
- DUTS: Wang et al., *Learning to Detect Salient Objects with Image-level Supervision*, CVPR 2017. [saliencydetection.net/duts](http://saliencydetection.net/duts/)
- [Carvana Image Masking Challenge](https://www.kaggle.com/c/carvana-image-masking-challenge) (Kaggle)
- LoRA for big models: Hugging Face [PEFT](https://huggingface.co/docs/peft), [diffusers LoRA training](https://huggingface.co/docs/diffusers/training/lora)

## License

- **Code:** GPL-3.0 ([LICENSE](LICENSE)), because the UNet is vendored from milesial/Pytorch-UNet (GPL-3.0).
- **Teeth dataset** (`teeth_dataset.zip`): CC BY 4.0, derived from DentalAI. Credit DentalAI / Dataset Ninja when you use it.
- **DUTS** is for research use. We do not redistribute it; we only ship `unet_duts.pth`, weights trained on it.
