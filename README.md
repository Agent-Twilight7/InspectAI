# InspectAI

Anomaly detection for industrial parts, trained only on normal images. Given a photo of a part, it gives an anomaly score, a normal/defective decision and a heatmap of where the defect is.

I used it to compare a CNN (ResNet-18) with a Vision Transformer (DINOv2 ViT-S/14) on the MVTec AD `transistor` category. Both use the same detection method, data and evaluation, so the only thing that changes is the feature extractor.

![CNN vs ViT on a damaged case](reports/figures/transistor/side_by_side/damaged_case_000.png)

## How it works

1. Pass the normal training images through a frozen pretrained backbone and keep the patch embeddings (ResNet-18 `layer2`, 28×28 grid; DINOv2 patch tokens, 16×16 grid).
2. Sample 10,000 patches, spread evenly across the 170 training images, into a memory bank with a cosine nearest-neighbour index.
3. For a new image, each patch's score is its distance to the closest normal patch. The image score is the mean of the top 1% of patch scores, and the patch scores, upsampled and smoothed, form the heatmap.
4. Thresholds are set at the 99th percentile of scores on 43 held-out normal images. Test labels are never used for tuning.

Both models get identical 224×224 inputs, and each keeps its own feature grid.

## Results

All 100 test images (60 good, 40 defective), RTX 4060 Laptop GPU. Full numbers are in [`reports/results/transistor/`](reports/results/transistor/).

| | ResNet-18 | DINOv2 |
|---|---|---|
| Image AUROC | 0.917 | 0.919 |
| Precision / recall / F1 (p99 threshold) | 1.00 / 0.53 / 0.69 | 0.92 / 0.58 / 0.71 |
| Pixel AUROC | 0.766 | **0.942** |
| Mean latency | 140 ms | 142 ms |

- **Detection is a tie.** The two models are equally good at spotting defective images.
- **DINOv2 is much better at localization.** ResNet heatmaps often light up the printed marking on the transistor body, which varies between normal parts.
- **The p99 threshold is strict.** Precision is high but about half of the defects are missed. At p95, F1 rises to 0.83 (ResNet) and 0.77 (DINOv2). With only 43 validation images, p99 is basically the maximum normal score.
- **Latency is mostly CPU work** (image decoding and the scikit-learn search), not the networks.

![ROC](reports/figures/transistor/roc_comparison.png)

### Experiments

These change one setting at a time ([summary](reports/results/transistor/experiments/summary.md)):

- **Memory bank size** matters most. With 1k patches, image AUROC drops to about 0.80; with 5k it is 0.85 (ResNet) and 0.90 (DINOv2). Keeping all 133k ResNet patches gets 0.948, but the search then takes 1.1 s per image.
- **Resolution 280 vs 224:** DINOv2 improves (AUROC 0.955, F1 0.79) while ResNet gets worse (0.866). This is one run on one category, so I didn't switch the default, since choosing it after seeing test results would be tuning on the test set.

### Where it fails

- **Cut leads** are the worst class for both models (detected in 2/10 and 1/10 images). After the cut, the area just looks like normal circuit board, which a patch-matching method can't flag.
- **Missing transistor:** ResNet gives these images the lowest scores of the whole test set, while DINOv2 catches them, probably because self-attention gives each patch context from the whole image.
- **Slightly shifted parts** fool DINOv2, because every patch still looks normal.
- **False positives** come from patches at the image border, where the board's hole pattern is cut off differently in each image.

| ResNet-18: normal (missed) | DINOv2: anomalous (caught) |
|---|---|
| <img src="reports/figures/demo/gradio_misplaced_resnet.png" width="400"> | <img src="reports/figures/demo/gradio_misplaced_dinov2.png" width="400"> |

Example panels for false positives, false negatives and true positives are in `reports/figures/transistor/<backbone>/`.

## Setup

Python 3.11. A GPU is optional (`INSPECTAI_DEVICE=cpu` runs on CPU).

```bash
python -m venv .venv
.venv\Scripts\activate             # or: source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126   # or /whl/cpu
pip install -r requirements.txt
```

Download `transistor.tar.xz` from the [MVTec AD page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and extract it into `data/mvtec_ad/` so that `data/mvtec_ad/transistor/train/good/` exists. Then:

```bash
python scripts/download_data.py      # check the dataset
python scripts/explore_data.py       # stats + train/val split
python scripts/build_memory_bank.py  # build both models
python scripts/evaluate.py           # metrics, figures, error analysis
python scripts/run_experiments.py    # memory bank / resolution experiments
pytest
```

Settings live in [`configs/default.yaml`](configs/default.yaml).

## Demo and API

```bash
python app.py                              # Gradio demo at http://127.0.0.1:7860
uvicorn src.api.main:app --port 8000       # REST API, docs at /docs
```

![Gradio demo](reports/figures/demo/gradio_demo.png)

```bash
curl -F "file=@data/mvtec_ad/transistor/test/damaged_case/000.png" -F "backbone=dinov2_small" http://127.0.0.1:8000/predict
```

This returns the score, threshold, decision, latency breakdown and a base64 heatmap, plus an optional overlay and mask. Other endpoints are `GET /health` and `GET /models`.

### Docker

```bash
docker build -t inspectai .
docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" -v inspectai-cache:/cache inspectai
```

The image contains only code, so mount the built `artifacts/`. For GPU, build with `--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126` and run with `--gpus all`. If pip times out inside Docker, run `python scripts/prefetch_docker_wheels.py` first and the build will install from local wheels.

## Testing

- 29 unit tests on synthetic data, all passing.
- Rebuilding from scratch reproduces the same metrics.
- The API and Gradio demo were tested by hand locally and in the CPU Docker container, and Docker scores match the GPU results.

## Limitations

- One category, one seed and 100 test images, so differences of a few AUROC points aren't meaningful.
- The calibration set has only 43 images, which makes the threshold unstable.
- Patch matching can't detect missing or rearranged parts.
- Next steps: confidence intervals, more categories, GPU/FAISS nearest-neighbour search, and coreset sampling.

## Dataset and license

[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) by MVTec Software GmbH, licensed under CC BY-NC-SA 4.0. The dataset is not included in this repo and can't be used commercially.

> P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger. *The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* IJCV, 2021.
