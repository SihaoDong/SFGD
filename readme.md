# SFGD

Scattering-guided dual diffusion for SAR ship detection.

This PyTorch reimplementation uses a five-level spatial and frequency feature pyramid. A dense anchor-free branch associates image regions with candidate boxes. The refinement head jointly denoises box coordinates and local scattering masks using attention and dynamic convolution. The original matching procedure was underspecified, so this implementation uses dynamic top-k assignment and a 7 × 7 mask per proposal.

## Setup

Use Python 3.9 or later and a CUDA-compatible PyTorch installation for training.

```bash
python -m pip install -r requirements.txt
python test_models.py -v
```

The backbone initializes from torchvision Faster R-CNN ResNet-50 FPN V2 COCO weights. The detector uses its own proposal and refinement heads. The first training run may download the backbone weights.

## Data

For SSDD, place the 928 training and 232 test images in the directories below. Use matching filenames for the single-class YOLO labels. Each label row consists of class 0 and normalized center x, center y, width and height.

```text
data/SSDD/
  images/train/   images/test/
  labels/train/   labels/test/
```

For [HRSID](https://github.com/chaozhong2010/HRSID), the following commands fetch metadata and images from a [research mirror](https://huggingface.co/datasets/dronefreak/HRSID). Check its terms before using or redistributing the data. Rerun the image downloader to resume an interrupted download.

```bash
bash fetch.sh
python download_hr.py
```

The full training split combines 3,096 training and 546 validation crops. The test set contains 1,962 images. The optional `--holdout` training flag keeps validation images separate. For SSDD it reserves 93 training images.

## Training and evaluation

```bash
bash run_detection.sh ssdd
python evaluate.py --run runs/ssdd --steps 5 --nms 0.7
bash run_detection.sh hrsid
python evaluate.py --run runs/hrsid --steps 5 --nms 0.7
```

The HRSID command fine-tunes the SSDD checkpoint. For independent training from COCO initialization, run the following instead.

```bash
python audit.py HRSID
python train.py --dataset HRSID --size 512 --batch 32 --epochs 12 --lr 0.00035 --run runs/hrsid_coco
python evaluate.py --run runs/hrsid_coco --nms 0.7
```

Use `--resume` with the original training arguments to continue from `last.pt`. Configuration, EMA weights and evaluation outputs are stored under the selected run directory. The audit compares SHA-256 hashes across splits and enables an additional evaluation excluding exact train/test duplicates. Nearby crops from the same acquisition can still overlap.

The evaluator reports Ultralytics 8.2.50 precision and recall at the smoothed F1 maximum, mAP50, mAP50–95 and pycocotools metrics. Set `--nms` explicitly when comparing results. It controls suppression of overlapping predictions. The default value in this script is 0.5.

## Inference and diagnostics

```bash
python predict.py image.jpg --detector runs/ssdd --threshold 0.8 --out runs/demo
python ablate.py
```

The prediction files contain original-image pixel coordinates and a preview. The ablation compares the dense branch and one-step inference using the same jointly trained SSDD weights. Use the five-step evaluation above for comparison. To compare the HRSID training sample with test performance, run `python diagnose_fit.py` after full-split fine-tuning. For two-scale voting, run the 512-pixel HRSID evaluation above, then run the following commands.

```bash
python evaluate.py --run runs/hrsid --size 800 --nms 0.7
python multiscale.py
```

Optional despeckling with `--sgid` requires [SGID](https://github.com/SihaoDong/SGID) on the Python import path and a trained SGID checkpoint. The default detector uses the original SAR image.

## HRSID small-ship fine-tuning

Start with the SSDD EMA weights at `runs/ssdd/ema.pt`. This recipe uses the 3,096 training images for gradient updates and the 546 validation images for model selection. Train on a CUDA GPU with BF16 support.

```bash
python -m unittest -v test_models test_hrsid_opt test_selection
python audit.py HRSID
python hrsid_opt.py
python select_inference.py
python select_inference.py --test
python predict.py image.jpg --detector runs/hrsid_opt --selected --out runs/demo_opt
```

Most early batches contain 320-pixel crops sampled at varying magnifications. The final eight epochs of the default 50-epoch schedule favor larger fields of view at 512, 640 and 768 pixels. Small ships can match their nearest high-resolution feature cell even when their width is below one stride. The classification targets depend on the IoU of each predicted box. The model keeps both the box and scattering-mask diffusion paths.

Use `python hrsid_opt.py --resume` after an interruption. Keep any custom training flags unchanged. The script writes `last.pt` after each epoch and selects `ema.pt` by validation mAP50 at 640 pixels, five steps and NMS IoU 0.7. Training and selection outputs are under `runs/hrsid_opt/`.

The first selection command compares three single-view NMS thresholds (0.70, 0.55 and 0.45) with voting across the original image, a horizontal flip at 640 and a transposed view at 768. Each view contributes at most one box per seed and missing views contribute zero confidence. The resulting `selection.json` records the checkpoint hash, views, batch size and validation metrics. The test command checks this plan and reports both the fixed single-view setting and the selected setting when they differ. The optional audit excludes exact matches to either training or validation images in a separate metric. For single-image inference, `--selected` uses the validation F1 threshold by default. Override it with `--threshold` if needed. Diffusion samples can vary with batch size.

For a controlled comparison of the original and fine-tuned weights, run the following after both training recipes and the test command above. Both training diagnostics use the same random sample of 960 unaugmented images from the 3,096-image pool. The baseline test output and `runs/hrsid_opt/final_0_7.json` use the same 640-pixel resolution, batch size, step count and suppression threshold.

```bash
python evaluate.py --run runs/hrsid --size 640 --batch 24 --steps 5 --nms 0.7
python diagnose_fit.py --run runs/hrsid --train-only --size 640 --batch 24
python diagnose_fit.py --run runs/hrsid_opt --train-only --size 640 --batch 24
```

Run `python hrsid_diagnostics.py` after this comparison to check the top 100 predictions per image for coverage of small ships (square root of box area below 32 original pixels) and other ships at IoU 0.5. This diagnostic allows multiple ground truths to share a prediction. The separate fixed-threshold P/R calculation uses one-to-one matches at the confidence selected on validation data.
The dense-image subset contains at least ten annotated ships per image.
