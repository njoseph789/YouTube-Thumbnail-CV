# Plain thumbnails cost views. Busier ones don’t earn more.

*A computer-vision study of thumbnail entropy and YouTube views: 15,729 videos from 47 channels.*

Across 15,729 videos, thumbnails in the plainest tenth of their own channel drew about 12% fewer views than that channel’s norm. Above that floor, extra entropy made no measurable difference, and PCA of the pixels found no layout pattern that reliably predicts performance.

**Outcome measure:** views relative to the median of the 10 uploads before and the 10 after on the same channel. View counts were read from YouTube’s public channel listings on 3 December 2026.

## Key figures

| | |
|---|---|
| **−21.4%** | views for each channel’s plainest 2% of thumbnails (95% CI −29.8% to −12.1%) |
| **−12.3%** | plainest 10% vs. the rest of the channel (95% CI −16.3% to −8.1%) |
| **33 of 47** | channels where the plainest tenth underperforms |
| **0.3%** | of video-to-video variation predicted by entropy (out-of-sample R²) |

![Views vs. channel baseline by complexity band](figures/fig01_complexity_bands.png)

*Bars: mean views relative to baseline; whiskers: 95% CI. Bands are percentiles of a complexity index (the first principal component of seven entropy measures), ranked within each channel. Red: CI entirely below zero; blue: entirely above.*

## Contents

- [1. Outcome: views over baseline](#1-outcome-views-over-baseline)
- [2. What low and high entropy look like](#2-what-low-and-high-entropy-look-like)
- [3. The seven entropy measures](#3-the-seven-entropy-measures)
- [4. Measure by measure, decile by decile](#4-measure-by-measure-decile-by-decile)
- [5. Robustness](#5-robustness)
- [6. Channel by channel](#6-channel-by-channel)
- [7. Over time](#7-over-time)
- [8. Pixel PCA (eigen-thumbnails)](#8-pixel-pca-eigen-thumbnails)
- [9. Predictive power](#9-predictive-power)
- [10. Caveats and next steps](#10-caveats-and-next-steps)
- [11. Methods and files](#11-methods-and-files)
- [Appendix: every channel](#appendix-every-channel)

## 1. Outcome: views over baseline

Each video is compared with its neighbours in upload order on the same channel (median of the 10 uploads before and the 10 after), on a log scale. This handles channel size, growth over time and video age together: a video uploaded three years ago is judged against other videos uploaded around then.

The median video sits right at its baseline. The middle 80% runs from **÷2.6** to **×3.1**; 18% of videos doubled their baseline and 16% fell below half of it. Any thumbnail effect has to show up against that much noise.

![Distribution of views vs. baseline](figures/fig02_lift_distribution.png)

*Values beyond ×32 or ÷32 are piled into the end bars.*

| What went in | Count |
|---|---:|
| Thumbnails in the Drive zip | 15,815 |
| Matched to a public YouTube video | 15,793 |
| With a usable baseline (analysis set) | 15,729 |
| Channels | 47 |
| Shorts among them | 0 |

The 22 unmatched videos are private, deleted, or show no public count. 64 more lacked enough eligible neighbours for a baseline.

## 2. What low and high entropy look like

For each measure below: eight randomly drawn thumbnails from its lowest 1%, from around its median, and from its highest 1% across the whole dataset. Under each thumbnail: the measure’s value, how the video did against its channel’s baseline (**×** above, **÷** below; blue = above, red = below), and the channel.

### Complexity index

All seven measures combined, on the whole-dataset scale. 1st percentile −3.4 SD, median +0.2 SD, 99th percentile +1.6 SD.

![Complexity index: lowest, middle and highest examples](figures/fig03_gallery_cx_abs.jpg)

### Grayscale entropy

How spread out the tones are, from 0 to 8 bits. Low: a few flat shades. 1st percentile 2.45 bits, median 7.35 bits, 99th percentile 7.90 bits.

![Grayscale entropy: lowest, middle and highest examples](figures/fig03_gallery_H_gray.jpg)

### Joint colour entropy

How many distinct colours appear, from 0 to 9 bits. 1st percentile 1.39 bits, median 4.83 bits, 99th percentile 6.89 bits.

![Joint colour entropy: lowest, middle and highest examples](figures/fig03_gallery_H_color.jpg)

### Local (spatial) entropy

How busy small patches are: texture, detail and text. 1st percentile 0.87 bits, median 3.86 bits, 99th percentile 4.79 bits.

![Local (spatial) entropy: lowest, middle and highest examples](figures/fig03_gallery_H_local.jpg)

### Edge density

Share of pixels that sit on an outline. 1st percentile 3.1% edges, median 11.1% edges, 99th percentile 19.8% edges.

![Edge density: lowest, middle and highest examples](figures/fig03_gallery_edge_density.jpg)

### Hue entropy

Variety of hues among coloured pixels. Low: one dominant hue or nearly grayscale. 1st percentile 0.09 bits, median 2.83 bits, 99th percentile 4.51 bits.

![Hue entropy: lowest, middle and highest examples](figures/fig03_gallery_H_hue.jpg)

### Compression complexity

How hard the image is to compress losslessly. 1st percentile 3.0 bits/px, median 13.1 bits/px, 99th percentile 18.8 bits/px.

![Compression complexity: lowest, middle and highest examples](figures/fig03_gallery_png_bpp.jpg)

Across the whole dataset, the busiest thumbnails come mostly from gaming channels (card-game and anime collages) and the plainest from a few minimalist channels. Comparing across channels would mostly compare channels, which is why every model here ranks thumbnails **within** their own channel.

### How each measure sees an image

![A plain and a busy thumbnail with tone histogram, local entropy map and edge map](figures/fig04_how_entropy.png)

*Left to right: the thumbnail; its tone histogram (grayscale entropy is high when tones spread across the whole range); local entropy, where darker blue marks busier 9-pixel neighbourhoods; and the Canny edge map behind edge density.*

### The average thumbnail, plainest to busiest

![Average thumbnail per complexity decile](figures/fig05_mean_thumbnail_by_decile.png)

*Pixel-wise average of every thumbnail in each within-channel complexity decile (about 1,570 each). The plainest decile averages darker and keeps more large-scale structure, because big flat blocks survive averaging; busier deciles blur to an even mid-tone.*

## 3. The seven entropy measures

Each thumbnail was cropped to 16:9, resized to 320×180, and scored seven ways (definitions in [Methods](#11-methods-and-files)). Within a channel these measures rise and fall together: a PCA of the seven gives a first component that explains **70%** of their variance, loading almost equally on every measure except hue. That first component is the **complexity index** used throughout.

So “which entropy?” barely matters. Local (spatial) entropy and PNG compression complexity load highest and give the sharpest estimates, but they are near-interchangeable with grayscale and colour entropy. Hue entropy, which counts how many distinct hues appear, is the odd one out and has no link to views.

![Loadings on the complexity index](figures/fig06_complexity_index_loadings.png)

*PC2 (13% of variance) contrasts hue variety and edges against tonal range; it is not related to views (p = 0.12).*

### How each measure is distributed

![Distributions of the entropy measures](figures/fig07_measure_distributions.png)

*0.5th to 99.5th percentile; dashed line: median. Grayscale entropy piles up near its 8-bit maximum: most thumbnails use nearly every tone.*

### How the measures correlate

![Correlation heatmap](figures/fig08_correlation_heatmap.png)

*Pearson r after removing each channel’s average. Grayscale, RGB, colour and local entropy and compression correlate at r = 0.67–0.98; edge density at 0.45–0.79; hue entropy at only 0.33–0.52. Entropy is nearly independent of brightness and contrast (|r| ≤ 0.16).*

### Effect of each measure on views

![Effect of each measure on views](figures/fig09_measure_effects.png)

| Measure | Effect per +1 SD | 95% CI | p | Adjusted* | Adjusted p |
|---|---:|---:|---:|---:|---:|
| Grayscale entropy | +2.8% | +0.2% to +5.6% | 0.038 | +3.0% | 0.028 |
| Per-channel RGB entropy | +3.1% | +0.5% to +5.9% | 0.022 | +3.2% | 0.019 |
| Joint colour entropy | +2.9% | +0.6% to +5.3% | 0.013 | +3.8% | 0.002 |
| Hue entropy | −1.0% | −3.9% to +2.0% | 0.511 | −0.8% | 0.554 |
| Local (spatial) entropy | +3.1% | +0.9% to +5.3% | 0.005 | +3.2% | 0.002 |
| Compression complexity | +3.2% | +1.2% to +5.3% | 0.002 | +3.7% | <0.001 |
| Edge density | +1.7% | −0.2% to +3.6% | 0.077 | +1.8% | 0.050 |

*\*Adjusted: brightness, contrast, saturation and colourfulness held fixed. Standard errors clustered by channel. Every measure except hue keeps its effect after adjustment. All seven have a negative squared term: the curve flattens, then dips for the busiest thumbnails.*

## 4. Measure by measure, decile by decile

The straight-line slopes above hide the shape. Split each channel’s thumbnails into tenths on a measure, and for every measure except hue the bottom tenth is the low point, 8–11% below the channel’s norm. The middle is flat to slightly positive and the top tenth slips back.

![Decile curves for every measure](figures/fig10_deciles_all_measures.png)

| Measure | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Complexity index | −11.1% | −4.0% | +0.6% | +0.6% | +7.2% | +4.2% | −0.6% | +8.1% | −0.6% | −2.7% |
| Grayscale entropy | −9.5% | −2.8% | +0.2% | +0.1% | +4.3% | +1.9% | +1.0% | +2.4% | +1.4% | +1.8% |
| Per-channel RGB entropy | −9.5% | −3.5% | −1.7% | +2.0% | +1.5% | +5.6% | +1.6% | +3.8% | +0.3% | +0.7% |
| Joint colour entropy | −9.6% | −3.4% | −0.5% | +0.2% | +3.2% | +4.2% | +4.6% | +5.7% | −1.6% | −1.5% |
| Hue entropy | −1.5% | +2.4% | −1.2% | +4.0% | +1.6% | +2.0% | −0.8% | −3.3% | −0.6% | −2.3% |
| Local (spatial) entropy | −8.4% | −3.3% | −3.7% | −0.5% | +5.9% | +4.4% | +3.3% | +4.3% | −1.0% | +0.1% |
| Compression complexity | −10.8% | −2.2% | −3.6% | +3.3% | +1.8% | +4.6% | +5.2% | +1.9% | +1.9% | −0.8% |
| Edge density | −9.5% | +2.2% | −1.8% | +1.4% | +0.5% | +5.2% | +3.8% | +0.8% | +1.7% | −3.4% |

*Mean views vs. baseline in each within-channel decile (D1 = plainest).*

## 5. Robustness

The overall slope (+3% views per SD of complexity) holds whether the baseline uses 5, 10 or 20 neighbouring uploads. But it is not a steady climb. Drop each channel’s plainest 10% and the slope is zero (−0.7%, p = 0.73). Drop only the plainest 2% and it halves and loses significance.

**The practical reading is a floor, not a dial.** Avoid thumbnails that are much sparser than your channel usually makes. Past that floor, making a thumbnail busier does not buy views; the busiest tenth comes out slightly below average.

| Specification | Videos | Effect per SD of complexity | 95% CI | p |
|---|---:|---:|---:|---:|
| Main model (baseline ±10 uploads) | 15,729 | +3.0% | +0.6% to +5.3% | 0.013 |
| Baseline ±5 uploads | 15,698 | +3.0% | +0.6% to +5.4% | 0.013 |
| Baseline ±20 uploads | 15,730 | +3.1% | +0.6% to +5.6% | 0.014 |
| Drop videos beyond ×10 or ÷10 | 15,256 | +2.0% | +0.3% to +3.6% | 0.021 |
| Drop each channel’s plainest 2% | 15,389 | +1.5% | −1.3% to +4.3% | 0.303 |
| Drop each channel’s plainest 10% | 14,134 | −0.7% | −4.3% to +3.1% | 0.728 |
| Larger channels only | 13,371 | +2.3% | −0.3% to +5.0% | 0.089 |
| Smaller channels only | 2,358 | +5.9% | +0.7% to +11.4% | 0.027 |

## 6. Channel by channel

The ten largest channels, each with its four plainest and four busiest thumbnails (ranked within that channel) and how each video did. The penalty is steep on some channels and reversed on others: the pooled result is an average over real differences in style and audience.

![Plainest and busiest thumbnails for the ten largest channels](figures/fig11_channel_examples.jpg)

| Channel | Videos | Plainest tenth vs. rest of channel |
|---|---:|---:|
| Ironcane | 1,521 | −1.4% |
| Nanogenix | 1,415 | −22.5% |
| AM HOOPS | 1,321 | −5.9% |
| WolfeyVGC | 1,226 | −5.1% |
| TheActionLab | 987 | −11.8% |
| Fireship | 798 | +2.6% |
| hacksmith | 779 | −35.3% |
| jamesbruton | 778 | −12.8% |
| Veritasium | 445 | +18.2% |
| Matt Stonie | 432 | +17.1% |

### Every channel: how busy its thumbnails are, and whether busier helped

![Channel profiles](figures/fig12_channel_profiles.png)

*Left: median and middle half of the complexity index (whole-dataset scale); channels sorted busiest first. Right: % change in views per +1 SD of within-channel complexity, 95% CI; blue/red where the interval excludes zero. 34 of 47 estimates are positive, 10 significantly so and 1 significantly negative. Full numbers in the [appendix](#appendix-every-channel).*

## 7. Over time

Thumbnail complexity by upload year moves around but has no clear trend from 2011 to 2026. Year-to-year swings in the raw average mostly reflect which channels were uploading most that year. Measured against each channel’s own average (dashed), complexity stays within about ±0.2 SD every year.

![Complexity by upload year](figures/fig13_complexity_by_year.png)

*Upload years are approximate: YouTube’s listing gives dates as “3 years ago”, so a video can land a year off. Years with fewer than 100 videos are left out.*

## 8. Pixel PCA (eigen-thumbnails)

Every thumbnail was shrunk to 64×36 pixels (6,912 colour values) and run through PCA to get “eigen-thumbnails”. The top 10 components capture 47% of pixel variance and the top 50 capture 65%.

**Most influential by variance:** PC1, 24% of all pixel variance on its own. It is overall brightness (r = 0.99 with mean luminance): dark backgrounds at one end, white ones at the other.

**Most influential for views:** nothing survives correction for testing 50 components (best FDR q = 0.18). The nominal leader, PC45 (+2.5% per SD, p = 0.004), carries 0.3% of pixel variance and looks like fine texture noise. PC1 brightness comes closest among the large components: brighter thumbnails do about 2% better per SD (p = 0.06).

| Component | % of pixel variance | What it looks like | Views per +1 SD | p | FDR q |
|---|---:|---|---:|---:|---:|
| PC1 | 24.1% | Overall brightness: dark vs. light background | +2.1% | 0.063 | 0.55 |
| PC2 | 4.7% | Top vs. bottom weight (e.g. screenshots with a dark lower band) | −0.1% | 0.878 | 0.96 |
| PC3 | 3.8% | Subject on the left vs. right | −0.5% | 0.579 | 0.86 |
| PC4 | 3.3% | Warm orange vs. cool blue cast | −1.2% | 0.179 | 0.80 |
| PC5 | 3.0% | Cool blue vs. warm orange cast (second colour axis) | +0.1% | 0.887 | 0.96 |
| PC6 | 2.5% | Centre vs. corners | +0.0% | 0.983 | 0.99 |
| PC24 | 0.5% | Fine-grained pattern | +1.6% | 0.039 | 0.55 |
| PC25 | 0.5% | Fine-grained pattern | −1.7% | 0.017 | 0.42 |
| PC45 | 0.3% | Fine-grained texture | +2.5% | 0.004 | 0.18 |
| PC46 | 0.2% | Fine-grained texture | +1.2% | 0.064 | 0.55 |

![Pixel PCA variance and association with views](figures/fig14_pixel_pca.png)

![The six largest eigen-thumbnails](figures/fig15_eigenthumbnails_top_variance.jpg)

*The six largest eigen-thumbnails. Left: the average thumbnail pushed 3 SD each way along the component. Right: real thumbnails with the lowest and highest scores. The faint wordmark in some panels is one channel’s recurring logo.*

![The five components most associated with views](figures/fig16_eigenthumbnails_most_influential.jpg)

*The five components most associated with views; none is significant after correction.*

## 9. Predictive power

Statistically, the plain-thumbnail penalty is solid. As a predictor it is weak. Using ridge regression with 5-fold cross-validation to forecast an unseen video’s lift from its thumbnail, no feature set gets past half a percent of the variance, and the 50 pixel components predict nothing. Topic, title, timing and the algorithm’s first test audience drive most of a video’s spread; a thumbnail’s overall entropy is a crude summary of what it shows.

| Features | Out-of-sample R² |
|---|---:|
| 7 entropy measures | 0.18% |
| Entropy + squared terms | 0.29% |
| Entropy + brightness, contrast, colour | 0.41% |
| 50 pixel PCs | 0.00% |
| All of the above | 0.31% |

## 10. Caveats and next steps

- **Correlation, not causation.** Plain thumbnails cluster in particular kinds of upload: announcements, podcasts, text-only jokes, older videos. Those may underperform for reasons that have nothing to do with the image.
- **Rounded view counts.** YouTube’s listing shows “1.2M”-style figures (2–3 significant digits). That adds roughly ±5% noise to each count but no bias.
- **Thumbnail timing.** The images were scraped on 29 October 2026; creators often swap thumbnails after launch, so some images are not what viewers first saw.
- **Possibly incomplete download.** The Drive zip is 2.0 GB, which is exactly where Google Drive splits a folder download into several files. If a second part exists, the channels in it are missing here.
- **Channel mix.** Mostly science, engineering and maker channels, plus some comedy, sports and gaming. Results may not carry over to other genres.

**Worth trying next:** face and text detection (count, size, emotion); CLIP or CNN embeddings in place of raw-pixel PCA, since what likely matters is semantic rather than linear in pixels; adding title features; and a test on videos whose thumbnail changed after launch.

## 11. Methods and files

| Measure | What it captures |
|---|---|
| Grayscale entropy | Shannon entropy of the 256-bin luminance histogram (bits, max 8): how spread out the tones are. |
| Per-channel RGB entropy | The same, averaged over the R, G and B channels. |
| Joint colour entropy | Entropy of colours quantised to 8×8×8 levels (max 9 bits): how many distinct colours appear. |
| Hue entropy | Entropy over 36 hue bins, counting only saturated, lit pixels: variety of hues. |
| Local (spatial) entropy | Mean entropy in 9-pixel neighbourhoods: how busy small regions are. Unlike histogram entropy, it is sensitive to arrangement. |
| Compression complexity | PNG-compressed bits per pixel: an algorithmic-complexity proxy. |
| Edge density | Share of pixels on a Canny edge (σ = 1.5). |

- **Images:** 4:3 thumbnails (about 7%, letterboxed) were cropped to their central 16:9 band; everything was resized to 320×180 before scoring.
- **Outcome:** log₁₀(views) minus log₁₀ of the median views of the 10 uploads before and after on the same channel. Videos under 30 days old were left out of both the outcome and the baselines.
- **Models:** features standardised within channel, so every effect compares a thumbnail with its own channel’s typical thumbnail. OLS on channel-demeaned lift, standard errors clustered by channel (47 clusters). Effects converted from log₁₀ units to % change in views.
- **Pixel PCA:** thumbnails at 64×36 RGB, centred, top 50 components (randomised SVD). Component scores demeaned within channel before regression; Benjamini–Hochberg FDR across the 50.
- **Prediction:** ridge regression (alpha chosen by internal CV) scored with 5-fold cross-validation.

**Files** (in `experiments/thumbnail_entropy/`; [README](../README.md) has the commands to rerun everything):

| File | What it does |
|---|---|
| `src/extract_features.py` | Entropy features and 64×36 pixel arrays, read from the Drive zip or an unzipped folder |
| `src/thumbsrc.py` | Reads thumbnails from a zip or a folder of `<channel>/<video_id>.jpg` |
| `src/fetch_views.py` | View counts and upload order from YouTube channel listings (yt-dlp) |
| `src/analyze.py` | Baselines, regressions, entropy PCA, pixel PCA, base figures |
| `src/robustness.py` | Robustness checks |
| `src/extras.py` | Example galleries, distributions, channel profiles, year trend |
| `src/build_report.py`, `src/report_template.html` | Interactive HTML version (`report/index.html`) |
| `src/build_markdown.py` | This document and its figures |
| `data/analysis_table.csv` | One row per video: features, views, baseline, lift |
| `data/results.json`, `data/extras.json` | Every number in this report |

## Appendix: every channel

| Channel | Videos | Median complexity (SD) | Effect of +1 SD complexity | 95% CI | p |
|---|---:|---:|---:|---:|---:|
| allenpan | 95 | +0.31 | −18.3% | −41.6% to +14.4% | 0.240 |
| Almost Friday TV | 103 | +0.35 | +0.9% | −10.0% to +13.1% | 0.875 |
| AlphaPhoenixChannel | 115 | +0.13 | +36.2% | +10.1% to +68.5% | 0.004 |
| AM HOOPS | 1,321 | +0.35 | +3.5% | −0.1% to +7.2% | 0.060 |
| AppliedScience | 277 | −0.10 | −6.9% | −20.5% to +9.1% | 0.378 |
| Casually Explained | 106 | −1.29 | −5.3% | −14.9% to +5.5% | 0.326 |
| colinfurze | 328 | +0.29 | +9.6% | −2.0% to +22.6% | 0.109 |
| Degenerocity | 112 | +0.22 | +10.2% | −4.1% to +26.8% | 0.171 |
| DIYPerks | 122 | −0.26 | −2.5% | −15.5% to +12.6% | 0.732 |
| Domics | 204 | −2.67 | −29.6% | −40.3% to −17.0% | <0.001 |
| Drew Gooden | 172 | +0.38 | +11.6% | +1.4% to +22.9% | 0.025 |
| ElectroBOOM | 250 | +0.59 | +14.6% | +4.2% to +26.1% | 0.005 |
| EmpLemon | 98 | −0.26 | −9.5% | −27.6% to +13.2% | 0.384 |
| Engineezy | 40 | +0.12 | +24.3% | −5.9% to +64.0% | 0.125 |
| Fireship | 798 | −1.84 | +2.0% | −3.9% to +8.2% | 0.519 |
| Good Work | 61 | +0.59 | +33.0% | +16.0% to +52.5% | <0.001 |
| Grayson Nekrutman | 120 | +0.27 | +20.1% | +5.1% to +37.4% | 0.007 |
| hacksmith | 779 | +0.15 | +7.5% | −1.6% to +17.4% | 0.109 |
| Ididathing | 105 | +0.23 | −2.3% | −13.4% to +10.2% | 0.703 |
| Incognito Mode | 57 | +0.25 | +3.2% | −13.8% to +23.5% | 0.731 |
| Ironcane | 1,521 | +0.79 | +3.4% | +0.5% to +6.5% | 0.022 |
| jamesbruton | 778 | +0.16 | +5.9% | −2.0% to +14.4% | 0.146 |
| JxmyHighroller | 247 | +0.19 | +10.4% | +0.6% to +21.1% | 0.037 |
| Kyle Tsuchiya | 124 | +0.26 | +30.2% | +11.1% to +52.6% | 0.001 |
| Make With Miles | 67 | −0.11 | −9.8% | −31.3% to +18.4% | 0.456 |
| MarkRober | 128 | +0.35 | +17.5% | +1.7% to +35.7% | 0.029 |
| Matt Stonie | 432 | +0.50 | +0.7% | −15.3% to +19.7% | 0.937 |
| MichaelReeves | 52 | +0.02 | +16.7% | −3.4% to +41.0% | 0.109 |
| Nanogenix | 1,415 | +0.90 | +8.5% | +4.6% to +12.5% | <0.001 |
| NileRed | 254 | −1.19 | +5.6% | −9.8% to +23.6% | 0.500 |
| PeterSripol | 188 | +0.33 | −3.1% | −16.8% to +12.8% | 0.686 |
| PracticalEngineeringChannel | 233 | +0.15 | +7.0% | −9.6% to +26.5% | 0.432 |
| Scamboli Reviews | 106 | +0.06 | +4.6% | −10.4% to +22.1% | 0.568 |
| Sidetalk | 152 | +0.32 | +6.6% | −6.4% to +21.4% | 0.337 |
| simonegiertz | 141 | +0.31 | +0.0% | −9.8% to +10.9% | 0.998 |
| SmarterEveryDay | 398 | +0.10 | +1.1% | −9.9% to +13.4% | 0.853 |
| SteveMould | 240 | −0.38 | −0.3% | −12.0% to +12.9% | 0.961 |
| Stuff Made Here | 41 | +0.11 | +10.0% | −6.7% to +29.6% | 0.255 |
| Summoning Salt | 73 | −1.38 | +12.4% | −5.7% to +33.8% | 0.192 |
| TheActionLab | 987 | −0.40 | −0.1% | −7.8% to +8.2% | 0.972 |
| TheBackyardScientist | 179 | +0.28 | +7.4% | −8.3% to +25.8% | 0.375 |
| Thinking Basketball | 303 | −0.64 | +0.6% | −6.2% to +8.0% | 0.859 |
| Trash Taste | 341 | +0.53 | +3.9% | −1.2% to +9.2% | 0.136 |
| Veritasium | 445 | −0.09 | −3.8% | −12.9% to +6.2% | 0.442 |
| whatslaps | 227 | +0.16 | −2.0% | −12.0% to +9.1% | 0.708 |
| Williamosman | 168 | +0.36 | +2.2% | −11.6% to +18.1% | 0.773 |
| WolfeyVGC | 1,226 | +0.30 | +2.4% | −1.2% to +6.1% | 0.197 |
