# Requirement 1: INT8 on the DPU vs the float model

Requirement: the deployed INT8 model scores within 3 percentage points of mIoU of the pre-quantization floating-point model. Produced by `fpga_tests/pc_accuracy.py score`.

## Protocol

-- both arms see exactly the same pixels, so the only difference is the model:
  * The deployed build, 512x768 (board/models/coral_milestone_7c_512x768.xmodel).
  * 100-photo benchmark (segmentation/benchmark, 7-class masks): each photo at 1024 px on the long
    side (segmentation/eval/evaluate.py), then resized (bilinear) to fit inside 512x768; the mask
    nearest-resized to the same size. Scored at that size.
  * CoralScapes v2 TEST (473 frames, 4-class health labels, 1024x512, from the decoded cache):
    two 512x768 windows per frame (x 0-768 and 256-1024); the left half of the frame comes from
    the first window, the right half from the second.
  * Each image is padded bottom/right by reflection to 512x768 (the board's rule) and the prediction
    cropped back. float = segmentation/weights/MILESTONE_R34_DAPPM_7c.pt in fp32 (the checkpoint the
    xmodels were compiled from); dpu = the board's VartBackend (int8 LUT input, DPU, argmax on the
    int8 logits); float_int8in = the float model on the board's int8 input, which separates input
    rounding from weight/activation quantization.

## Results (512x768 build)

| set | scheme | float mIoU | INT8 DPU mIoU | Δ points (95% CI) | within 3 | float, int8 input | BLEACHED IoU float / DPU |
|---|---|---:|---:|---|---|---:|---|
| benchmark | **4c_health** (headline) | 0.5666 | 0.5530 | -1.36 (-2.55, -0.26) | yes | 0.5667 | 0.5246 / 0.5035 |
| benchmark | 7c | 0.4644 | 0.4590 | -0.54 (-1.40, +0.26) | yes | 0.4645 | 0.5246 / 0.5035 |
| benchmark | 6c_lenient | 0.5454 | 0.5362 | -0.92 (-1.87, -0.01) | yes | 0.5454 | 0.5246 / 0.5035 |
| benchmark | bleached_vs_rest | 0.6971 | 0.6832 | -1.39 (-3.25, +0.03) | yes | 0.6968 | 0.5246 / 0.5035 |
| coralscapes | **rock_degraded** (headline) | 0.4824 | 0.4719 | -1.05 (-2.53, +0.04) | yes | 0.4821 | 0.6487 / 0.609 |
| coralscapes | rock_other | 0.4963 | 0.4834 | -1.29 (-2.68, -0.24) | yes | 0.4963 | 0.6487 / 0.609 |
| coralscapes | lenient | 0.8118 | 0.7930 | -1.88 (-3.45, -0.72) | yes | 0.8117 | 0.6487 / 0.609 |
| coralscapes | bleached_vs_rest | 0.8210 | 0.8004 | -2.06 (-4.86, +0.06) | yes | 0.8212 | 0.6487 / 0.609 |

## Bleaching detection (BLEACHED class)

Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN), IoU = TP/(TP+FP+FN), pooled over the set. Identical in every scheme that keeps BLEACHED as its own class. Δ F1 CI: the same paired bootstrap.

| set | arm | precision | recall | F1 | IoU | Δ F1 points vs float (95% CI) |
|---|---|---:|---:|---:|---:|---|
| benchmark | float | 0.7571 | 0.6307 | 0.6881 | 0.5246 | — |
| benchmark | float_int8in | 0.7571 | 0.6301 | 0.6878 | 0.5241 | -0.03 (-0.13, +0.04) |
| benchmark | dpu | 0.7396 | 0.6119 | 0.6697 | 0.5035 | -1.84 (-4.40, +0.05) |
| coralscapes | float | 0.8763 | 0.7140 | 0.7869 | 0.6487 | — |
| coralscapes | float_int8in | 0.8759 | 0.7148 | 0.7872 | 0.6490 | +0.03 (-0.15, +0.21) |
| coralscapes | dpu | 0.7874 | 0.7287 | 0.7570 | 0.6090 | -2.99 (-7.66, +0.10) |

Pixel agreement with the float prediction (7-class ids): benchmark {'float': 1.0, 'float_int8in': 0.99381, 'dpu': 0.91277}, CoralScapes {'float': 1.0, 'float_int8in': 0.99507, 'dpu': 0.95583}.

Headline rows use the 4-class coral-health taxonomy the requirement names, with the board's own 7->4 table (DEAD + ROCK -> DEGRADED). These mIoUs are at the board's 512x768 input, so they differ from the model's published scores (benchmark at 1024 px); the requirement is about the float-to-INT8 gap.
