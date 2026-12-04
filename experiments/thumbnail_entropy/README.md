# Thumbnail entropy vs. views

Does how busy a thumbnail is (its entropy) relate to how the video does against its own channel's
baseline? And which principal components of the thumbnails matter most?

This covers two parts of [`docs/feature_extraction_plan.md`](../../docs/feature_extraction_plan.md):
the "Color & Visual Noise" features computed straight from the pixels (step 2) and a performance metric
normalised for channel size (step 4).

**Full write-up:** [`markdown/thumbnail_entropy_report.md`](markdown/thumbnail_entropy_report.md)
(renders on GitHub). The same report with interactive charts is `report/index.html`: download the
`report/` folder and open `index.html` in a browser.

## Findings

| | |
|---|---|
| **−21.4%** | views for each channel's plainest 2% of thumbnails (95% CI −29.8% to −12.1%) |
| **−12.3%** | plainest 10% vs. the rest of the channel (95% CI −16.3% to −8.1%); worse on 33 of 47 channels |
| **−0.7%** | per SD of complexity once each channel's plainest 10% are left out (p = 0.73): no effect |
| **0.2–0.4%** | of video-to-video variation predicted out of sample by the entropy features; 0% by pixel PCs |

- **A floor, not a dial.** Thumbnails much plainer than the channel's usual ones do worse. Above that
  floor, busier ones do no better, and the busiest tenth comes out slightly below average.
- **The entropy measures move together.** Their first principal component explains 70% of their variance
  (loadings 0.40–0.42, edges 0.33, hue 0.24). Hue entropy is the odd one out and shows no effect at all.
- **Pixel PCA** (thumbnails at 64×36): PC1 is overall brightness, 24% of pixel variance, and comes
  closest to mattering (+2.1% views per SD, p = 0.06). No component survives FDR correction across the
  50 tested.
- **Channels differ a lot.** The plainest tenth does 35% worse on hacksmith and 18% better on Veritasium.

## The outcome: lift over the channel baseline

```
lift = log10(views) − log10(median views of the 10 uploads before and the 10 after, same channel)
```

View counts and upload order come from YouTube's public channel listings (yt-dlp, fetched 2026-12-03).
Videos under 30 days old are left out, as are channels with fewer than 20 usable videos. That leaves
15,729 videos from 47 channels.

`lift` is a column of `data/analysis_table.csv`, keyed by `channel` and `video_id`. Other experiments
can join their features to it and use it as the target.

## Rerunning

```bash
pip install -r experiments/thumbnail_entropy/requirements.txt
cd experiments/thumbnail_entropy
T="/path/to/thumbnails"                   # the Drive zip, or a folder of <channel>/<video_id>.jpg
python src/extract_features.py "$T" data  # data/features.csv, data/thumbs_64x36.npy
python src/fetch_views.py "$T" data       # data/views.csv (optional, see below)
python src/analyze.py . "$T"              # data/analysis_table.csv, data/results.json, figures/
python src/robustness.py .                # robustness checks and complexity bands, into results.json
python src/extras.py . "$T"               # data/extras.json, report/img/
python src/build_report.py .              # report/index.html
python src/build_markdown.py .            # markdown/
```

- **Thumbnails** (`T`) can be any of these: a zip of the Drive folder (`data/raw`, formerly
  `Thumbnail Images`); the scraper's local `images/Thumbnail Images/`; or one folder that several Drive
  zip parts were unzipped into. Any `.jpg` whose parent folder is named after its channel is picked up
  (`src/thumbsrc.py`).
- **`data/thumbs_64x36.npy` is not committed** because at 109 MB it is over GitHub's 100 MB file limit.
  `extract_features.py` rebuilds it, and `analyze.py` and `extras.py` need it.
- **`views.csv` is a snapshot.** Refetching gives new counts, so the numbers will move. If you refetch,
  set `FETCH_DATE` in `analyze.py` and `FETCH` in `robustness.py` to the new date. `build_report.py` and
  `build_markdown.py` check the numbers quoted in their text and stop if the data no longer match.
- **Reproducible:** rerunning `analyze.py` through `build_markdown.py` on the committed data gives the
  same `results.json`, both reports and every figure, byte for byte.

## Layout

```
experiments/thumbnail_entropy/
  src/
    thumbsrc.py             read thumbnails from a zip or a folder
    extract_features.py     7 entropy measures, brightness, contrast, saturation, colourfulness; 64×36 pixels
    fetch_views.py          view counts and upload order from YouTube channel listings (yt-dlp, no API key)
    analyze.py              baselines and lift, regressions, entropy-feature PCA, pixel PCA, base figures
    robustness.py           robustness checks, complexity bands
    extras.py               example galleries, distributions, channel profiles, year trend
    build_report.py         interactive HTML report, from report_template.html
    build_markdown.py       Markdown report and its figures
  data/
    features.csv            one row per thumbnail (15,815)
    views.csv               one row per video in the channels' listings (23,886), fetched 2026-12-03
    views_match_report.csv  share of each channel folder's thumbnails found in its YouTube listing
    analysis_table.csv      features, views, baseline and lift for the 15,729 analysed videos
    results.json            every model result
    extras.json             data behind the galleries and extra charts
  figures/                  figures written by analyze.py
  report/                   interactive HTML report (index.html, img/)
  markdown/                 Markdown report (thumbnail_entropy_report.md, figures/)
```

## Caveats

- **Correlation, not causation.** Plain thumbnails cluster in certain kinds of upload (announcements,
  text-only posts, older videos), which may underperform for other reasons.
- **Rough inputs.** View counts are YouTube's rounded display figures (2–3 significant digits), and
  upload dates from the listings are approximate.
- **Thumbnails can change.** They were scraped on 29 October 2026; some may have been swapped after launch.
- **Possibly incomplete.** The input was one 2.0 GB Drive zip (15,815 thumbnails, 47 channels) whose name
  ends in `-1-001`, so it may be the first part of a split download. If the dataset has more channels,
  rerun on all of it.
