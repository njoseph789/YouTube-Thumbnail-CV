# Thumbnail generation conditioned on success features

Second cognitive problem of the project: given a creator, a video topic and the features that go with
high-performing thumbnails, generate a new thumbnail. Two competing models take **the same condition**:

| | Champion: SDXL pipeline | Challenger: conditional GAN |
|---|---|---|
| What | SDXL base + ControlNet-union (pose map at the face box) + IP-Adapter (creator style) + PIL text | Written from scratch in PyTorch (`cgan.py`), trained on our 13k train thumbnails |
| Training | none (off-the-shelf weights, as agreed on 10/29) | ~70-100 min on a MacBook (M5 Pro, MPS) |
| Output | 1280x720 | 128x72 |
| Speed | ~25 s per thumbnail on the laptop | milliseconds |

Background and the design rationale: [`docs/thumbnail_generation_research.md`](../docs/thumbnail_generation_research.md).

## The condition and where it comes from

| Condition | Source |
|---|---|
| creator | style references (champion) / learned embedding (challenger) |
| face box | Nick's face detections, `results/face_detection/full_run/faces_final.csv` |
| text box | Nathan's "overlayed text" pseudo-labels, `experiments/object_detection/labeled_dataset/coco/train.json` |
| colour palette / layout | computed from the pixels |
| success | Collin's `lift` (views vs. the channel's neighbouring uploads), `experiments/thumbnail_entropy/data/analysis_table.csv`, as a within-creator tercile |
| topic | video title |
| split | Nathan's time-based split (oldest 70% / next 15% / newest 15% per creator), `labeled_dataset/manifest.csv` |

`data.py` joins all of these on `video_id` into one table. At inference, `champion.creator_profile()` sets the
condition from what works for that creator: its highest-lift train thumbnails become the style references,
and the median face and text boxes of its top-tercile thumbnails become the layout.

Cross-genre generation (Option 2 from 10/29) uses the same pipeline: `Champion.restyle()` keeps a source
thumbnail's layout through ControlNet edges and takes the look from another genre's top thumbnails. The
creator-to-genre mapping in `data.py` is a draft for the team to confirm.

## Running it

```bash
PY="../.venv-comviz/bin/python"   # the class venv: torch, diffusers, transformers, scikit-image, opencv
$PY generation/fetch_thumbnails.py          # all 18,768 thumbnails from YouTube's image server (~2.5 GB, ~15 min)
$PY generation/generate.py list             # creators by genre
$PY generation/generate.py creator --creator colinfurze --topic "building a jet-powered go kart" --text "IT FLIES"
$PY generation/generate.py restyle --source "images/Thumbnail Images/A.M. Hoops/<id>.jpg" --genre gaming --prompt "basketball player dunking"

$PY generation/cgan.py train                # challenger, checkpoints in generation/cache/cgan/
$PY generation/evaluate.py select           # 2 held-out test videos per creator
$PY generation/evaluate.py gen-cgan
$PY generation/evaluate.py gen-sdxl
$PY generation/evaluate.py metrics          # generation/outputs/eval/metrics.md, comparison.jpg
```

The first SDXL run downloads ~12 GB of weights into the Hugging Face cache.

## Files

| File | Purpose |
|---|---|
| `data.py` | one table per video joining the team's outputs; draft genre mapping |
| `conditions.py` | condition dataclass, OpenPose map from a face box, palette, prompt |
| `text_overlay.py` | auto-fitted title text (diffusion models can't spell) |
| `champion.py` | SDXL pipeline, creator profiles, cross-genre restyle |
| `cgan.py` | challenger GAN: data loading, model, training, sampling |
| `generate.py` | command-line generation (creator style or cross-genre) |
| `evaluate.py` | head-to-head evaluation on held-out videos |
| `fetch_thumbnails.py` | downloads the thumbnails without Drive |

## Results

Held-out evaluation: 94 test-split videos (2 per creator, 47 creators; 60 conditions ask for a face). Both
models get the same condition built from each held-out video (title, creator, real face box, real colour
layout, the creator's typical text box, success = high). Realism is measured against 5,500 real val/test
thumbnails. All files are in [`results/`](results/).

| | KID ×1000 @128x72 ↓ | KID ×1000 full ↓ | CLIPScore ↑ | Face found ↑ | Face IoU ↑ | Palette ΔE ↓ | Diversity | Near-copies | Too plain ↓ |
|---|---|---|---|---|---|---|---|---|---|
| real held-out thumbnails (reference) | 3.5 | 5.1 | 26.8 | 0.90 | 0.80 | 0 | 0.59 | 0% | 11% |
| **SDXL champion** | **21.8** | 22.6 | **31.3** | **0.77** | 0.23 | 20.0 | **0.61** | 0% | **1%** |
| cGAN challenger | 186.6 | — | 21.5 | 0.08 | **0.35** | **4.9** | 0.09 | 0% | **1%** |

![Held-out comparison](results/comparison.jpg)

**What the numbers say**

- **The champion wins on realism by a wide margin** (KID 21.8 vs 186.6; real thumbnails score 3.5, which is
  the floor at this sample size). It also matches the title better, draws faces when asked, and is as diverse
  as real thumbnails.
- **The challenger wins on colour adherence** (ΔE 4.9 vs 20.0) because it receives the colour layout as a
  spatial input, while SDXL only gets colour words in the prompt. Adding a colour control to SDXL (for
  example a T2I-Adapter colour map) is the obvious next step.
- **Face placement is coarse in the champion.** SDXL puts a face in 77% of the images that ask for one, but the
  box overlap with the target is only 0.23: the pose skeleton fixes where the face goes, not how big it is. The
  real-thumbnail row (0.80) shows how well two face detectors agree, so that is the ceiling.
- **The challenger shows partial mode collapse** (diversity 0.09) and is blurry, which is expected for a GAN
  trained from scratch on 13k images at 128x72 in ~1.5 hours on a laptop.
- **Neither model copies its training data** (no output within 0.95 CLIP similarity of any training
  thumbnail from the same creator).
- **Neither model produces "too plain" thumbnails** (1% below the creator's 10th percentile of grayscale
  entropy, vs. 11% of real thumbnails). Collin found that the plainest tenth of a channel's thumbnails gets
  about 12% fewer views, so this is our proxy for predicted success until a performance model exists.

**Caveats**

- FID is in `metrics.md` but not used: with 94 images it is dominated by small-sample bias (even the real
  thumbnails score 163). KID is unbiased at this size.
- The champion's CLIPScore is above the real thumbnails' partly because its overlay text repeats words from
  the title and CLIP can read text.
- The overlay text is taken from the start of the title with a simple rule (`evaluate.overlay_words`), and SDXL
  still adds garbled lettering in the background despite the negative prompt.
- One seed per condition and 94 conditions; the scraped thumbnail may not be the one the video launched with.
- YuNet detects real faces only, so stylised faces count as "not found".

**Challenger training notes.** The first run (nearest-neighbour upsampling) produced checkerboard artifacts;
bilinear upsampling removed them but left rainbow "worm" textures by step 2,000
([`results/cgan_samples_step2000_before_r1.png`](results/cgan_samples_step2000_before_r1.png)). Adding a lazy
R1 gradient penalty and resuming cleared most of them by step 6,000
([`results/cgan_samples_step6000.png`](results/cgan_samples_step6000.png)). Sampling from the moving-average
generator needs its BatchNorm statistics re-estimated; copying the live generator's statistics washes the
colours out.

**Cross-genre generation** (source top-left, a target-genre reference top-right, two outputs below):

| Sports → gaming | Maker → comedy/cartoon |
|---|---|
| ![](results/crossgenre_sports_to_gaming.jpg) | ![](results/crossgenre_maker_to_comedy.jpg) |
