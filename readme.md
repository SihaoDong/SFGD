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

## Dense HRSID scenes and single-view inference

This recipe starts with the 50-epoch HRSID EMA checkpoint at `runs/hrsid_opt/ema.pt`. Use a fresh set of output directories for a new study. The scripts expect the same HRSID split and image layout described above.

```bash
python -m unittest -v test_models test_hrsid_opt test_selection test_dense
bash run_dense.sh train
bash run_dense.sh select
bash run_dense.sh refit
bash run_dense.sh test
python single_ship.py --run runs/single --image image.jpg --out runs/demo_single
```

Training uses additional samples from images with at least ten ships and mixes integer-aligned crops with rescaled crops. Both diffusion branches are trained. The fine-tuning stage saves EMAs and validation predictions at epochs 4, 8 and 12. Use `python dense_train.py --resume` to resume an interrupted fine-tuning stage. The small RoI head is trained separately on native-pixel regions using training predictions and ground truth. Its checkpoint is chosen using validation AP50–95.

The selection step compares input sizes on validation data. Each forward pass uses one view at one size. No flip, tiling, cross-scale fusion or ensemble is used at test time. Each image yields up to 1,800 initial candidates. The single-view rule groups aligned candidates from the same feature pyramid, averages their coordinates with cubed confidence weights and returns up to 300 detections. Optional five-step corrections first remove near-duplicates before allocating the 300 refinement slots. The 800-pixel path can also use a small RoI head for score calibration and boundary corrections. It reads pixel regions of the same image. These regions do not trigger additional backbone passes.

Validation mAP50 selects the plan in `runs/single`. A second selection in `runs/single640` restricts the input to 640. The field `steps` in `plan.json` indicates whether the selected model uses the diffusion head at inference. A value of zero means the trained dense branch supplies the boxes directly. The test and demo commands verify the checkpoint hashes. The demo uses the validation confidence threshold unless `--threshold` is supplied.

The optional refit updates the detector on all 3,642 training and validation images for exactly four epochs with the chosen settings. It keeps the RoI head and threshold frozen and performs no additional validation. Use `bash run_dense.sh refit --resume` after an interruption. Its output directory is `runs/single_full`. If skipping refitting, use `python single_ship.py --test --run runs/single` for the holdout-selected model. The test command reports YOLO metrics, COCO metrics, coverage by size, and precision and recall at the validation threshold. A separate `python check_ssdd.py` checks the proposal consolidation rule on the original SSDD weights.

For a native RoI plan, optionally calibrate the output confidence for crowded images. Use the validation file corresponding to the selected detector hash. The example uses epoch 12. The threshold search prioritizes small-ship recall in labeled validation scenes with at least ten ships. It requires at least 92% validation precision and an overall F1 decrease no larger than 0.005. At deployment, six detections at the original threshold trigger the alternate threshold. The flag does not modify AP evaluation.

```bash
python crowd_threshold.py --validation runs/dense_ft/e12/val_800_1.pt
python crowd_threshold.py --evaluate runs/single/crowd.json
python single_ship.py --run runs/single --image image.jpg --crowd runs/single/crowd.json
python crowd_recall.py runs/single runs/single640 runs/single_full
```

The last command checks distinct detections against Ultralytics and compares them with the earlier holdout model. It requires the saved baseline predictions from `select_inference.py --test`. Candidate coverage can be higher because it does not require a unique prediction or the deployment confidence threshold.

For an equal false-positive comparison on dense scenes, use the saved predictions from both runs. This FROC diagnostic matches detections in descending score order to unused ground truths at IoU 0.5. It reports small-ship recall at four false-positive limits per image, matching all ship sizes and counting duplicate detections as false positives. These points describe the test curve and do not set a deployment threshold.

```bash
python dense_froc.py runs/hrsid_opt/final_0_7.jsonl runs/single640/test.jsonl runs/single/test.jsonl
```

## Localizing ship boundaries on the native pixel grid

The optional second RoI head uses the original 800 × 800 frame and proposals from the locked native-resolution plan. Each selected proposal receives one 96 × 96 crop. The head predicts four distributions over extremal pixels. It estimates the offset and uncertainty of each side and can learn a mask as an auxiliary task. There is one detector pass per image. The two local heads add inference cost. Both diffusion branches are trained, but the selected native plan uses zero iterative diffusion steps at inference.

Run the dense training and selection procedures above. The following recipe expects the holdout-selected native RoI plan in `runs/single`, its validation cache and the HRSID COCO training annotations with instance polygons. The audit accepts copies of COCO annotation files named `*train.json` and `*test.json`. For example, save `train2017.json` as `annotations/hr_train.json` and `test2017.json` as `annotations/hr_test.json`. Compare the image names and horizontal box counts with the mirror. Only training annotations are needed to train the head.

```bash
python -m unittest -v test_pixel
python contour_audit.py annotations
python pixel_data.py annotations/hr_train.json
python pixel_val.py
python pixel_head.py
python pixel_head.py --box-only
python pixel_policy.py
python pixel_ablate.py
python single_ship.py --test --run runs/single
python pixel_test.py --test
python pixel_compare.py
python pixel_test.py --image image.jpg --out runs/pixel_demo
```

The training script selects from the 3,096 training images and checks that none of their filenames occur in the 546-image validation split. Use `--resume` with the original training flags to recover from the last completed epoch. Both 30-epoch runs use the same seed, training boxes and augmentation. The box-only control disables the mask loss. The default validation grid chooses the highest AP50–95 subject to an AP50 decrease of at most 0.20 percentage points relative to the frozen detector. Results are saved in `runs/contour/selection.json`.

The test command reuses frozen detections in `runs/single/test.jsonl` after checking both baseline AP values. Skip the preceding single-ship test command if that file and its matching report already exist. The comparison script checks paired annotations, reports AP at each IoU and counts dense small ships gained and lost at the two validation thresholds. Its FROC comparison uses the same false-positive budgets for both systems. Inference on a new image only needs the selected weights and plans, without annotations or cached predictions.

The optional ablation reads validation predictions after selection. It compares direct coordinate rounding and the two boundary heads with and without rounding, keeping the same score rule. It writes a separate `ablation.json` without changing the selected policy.

## Measuring missed ships and learning candidate scores

Start with the dense and pixel-boundary runs above, including the earlier detector's `runs/dense/train.pt`. The first two commands are diagnostics. Only the miss audit reads test annotations, to categorize the frozen detector's misses. It measures overlap before consolidation on validation data and after boundary refinement on both splits. The neighborhood probe checks simple spatial scoring rules on validation data. Neither command trains a model or changes predictions.

```bash
python miss_audit.py
python neighbor_probe.py
python -m unittest -v test_quality
python quality_cache.py
python quality_features.py train validation
python quality_rank.py
```

The training cache uses an earlier detector to produce candidate regions for the 3,096 training images. Both splits use the same frozen local heads. The quality network learns whether a candidate overlaps any annotated ship at ten IoU thresholds. Its geometry control uses nine features including score, size, distance to the frame edge, and overlap with stronger proposals. The second model also uses 29 measurements from the native image, predicted mask and side distributions. Only boxes with score above 0.06 and both dimensions between 3 and 74 pixels are rescored. The model changes neither the coordinates nor the number of boxes.

The validation grid mixes the detector score with each model's estimate of ship presence or localization quality. Selection requires no AP50 decrease, no more than a 0.10 percentage point AP50–95 decrease, and more dense small ships detected at a mean of one false positive per image. Among those options the script maximizes AP50 + 0.4 × AP50–95 + 0.1 × mean dense small-ship recall across the four false-positive budgets, requiring an improvement over the baseline. The validation-selected confidence threshold is used for deployment. If `winner` is null in `runs/quality/plan.json`, keep the previous detector and skip the following commands.

```bash
python quality_test.py --test
python pixel_compare.py --base runs/contour --root runs/quality
python quality_test.py --image image.jpg --out runs/quality_demo
```

The test command reads the original images and the previously verified pixel-boundary predictions. It checks the reference AP before modifying scores. The image command performs one full-frame detector pass and reads the native pixel patches again for score estimation. The extra local work increases inference cost. Single-image inference needs only the weights and plans.

### Pairwise ranking and pixel verification

The two additional experiments below reuse the quality caches and reference metrics. They have independent output directories and the same validation criteria. The pairwise model samples a positive proposal and the closest detector score from ten sampled negatives. One version uses IoU 0.5, the other also samples thresholds of 0.7, 0.8 and 0.9. Both learn a bounded correction to the detector logit.

The local verifier reads a native 96 × 96 patch for each eligible proposal. It learns three overlap targets (0.5, 0.65 and 0.8) and a spatial map of nearby ship centers. Center targets use the nearest 16 training annotations, with zero-padded entries excluded. Each epoch uses all positive proposals and an equal number of negatives sampled without replacement, favoring high-scoring false alarms. Checkpoints are compared using validation binary cross-entropy every four epochs. Resume with `python instance_head.py --resume`. No center annotations are needed for validation crops or inference.

```bash
python pair_rank.py
python instance_data.py
python instance_head.py
python instance_rank.py
python -m unittest -v test_instance
```

Only evaluate a locked winner. For example, the following commands apply to a non-null winner in `runs/quality/instance/plan.json`. Use `runs/quality/pair` for an eligible pairwise model. A null result preserves the previous detector and does not trigger an additional test evaluation.

```bash
python quality_test.py --root runs/quality/instance --test
python pixel_compare.py --base runs/contour --root runs/quality/instance
python quality_test.py --root runs/quality/instance --image image.jpg
```

## Ranking one matched proposal per ship during detector fine-tuning

This training variant starts at the native holdout checkpoint and keeps the joint diffusion losses. For each ship, select one assigned location by IoU plus 0.2 times the detector score. For each image, inspect the top 96 unassigned candidates and use the highest-scoring one whose IoU with every ship is below 0.30. A smooth margin loss raises the selected positive logits relative to that hard negative. Small targets receive extra weight. The new loss has no inference cost. The original training recipes leave it disabled.

Run the native, pixel and quality procedures through `quality_rank.py` first. The quality plan supplies the frozen validation reference. No quality or pairwise model is used at inference. The default training schedule is four epochs. Use `python ship_margin.py --resume` after an interruption. To run an equal-schedule control, pass `--ship-margin 0 --run runs/ship_control` and use `--root runs/ship_control` with each validation command.

```bash
python -m unittest -v test_ship_margin
python ship_margin.py
python margin_val.py --epoch 2
python margin_val.py --epoch 4
python margin_val.py --lock
```

The two validation commands use the fixed confidence and boundary heads at 800 pixels. They record results separately from the iterative diffusion validation logged by the training loop. The lock step uses the same validation criteria as the quality ranker and writes `runs/ship_margin/selection.json`. If a checkpoint qualifies, evaluate it as follows.

```bash
chosen=runs/ship_margin/chosen
python single_ship.py --run "$chosen/detector" --test
python pixel_test.py --base "$chosen/detector" --root "$chosen/boundary" --test
python pixel_compare.py --base runs/contour --root "$chosen/boundary"
python dense_uncertainty.py runs/contour/test.jsonl "$chosen/boundary/test.jsonl" --out "$chosen/boundary/uncertainty.json"
python pixel_test.py --base "$chosen/detector" --root "$chosen/boundary" --image image.jpg
```

The last comparison resamples filename prefixes as approximate scene groups. It draws 2,000 paired bootstrap samples and recomputes the dense-scene FROC curve under each false-positive budget. Percentile intervals describe test-set sampling variability with fixed weights. They do not quantify training-seed variability or correct for repeated validation.

### Native COCO scale audit

For a separate check against the HRSID test annotation JSON, use `scale_audit.py` on saved prediction directories. The script checks image identities and native integer boxes against each result. It assigns positive annotation IDs because COCOeval uses zero to indicate an unmatched object. It leaves the detections unchanged. One evaluation sets the ground-truth area to box width times height. Another uses the supplied annotation area. The strict size counts use 32 and 96 pixels as square-side boundaries, while AP uses the evaluator's standard area ranges. P and R use confidence 0.25, IoU 0.50 and a maximum of 100 detections per image. Integer ground-truth coordinates can shift scores slightly compared to the regular evaluator's normalized floating-point input.

```bash
python -m unittest -v test_scale_audit
python scale_audit.py annotations/hr_test.json runs/ship_margin/chosen/boundary runs/contour runs/single --out runs/ship_margin/scales.json
```
