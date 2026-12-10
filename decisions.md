# Decisions

Note: the earlier log (D-042 to D-075) lived in the old OneDrive working tree and is not in this one; numbering continues from D-076.

## D-076: Evaluate trial 3 against a ground truth filtered with detections as the proxy
- Date: 2026-12-03
- Status: Accepted
- Context: Trial 3 drops inner boxes (D-072 to D-075), so scoring it against labels it deliberately ignores is unfair. The ground truth is image-level with no boxes, so which labels are "inside" another cannot be read from it.
- Options considered: (1) use detections as the proxy, drop a ground-truth label from an image when all its boxes are inner; (2) drop a fixed list of part labels (finger, hand, glasses, beard, hair, head) everywhere.
- Decision: Option 1, using boxes from both models. A label with no boxes at all stays in the ground truth.
- Rationale: Per image and automatic; keeps part labels where they are the outer object.
- Consequences: Depends on model output, so the filtered truth is only for trial 3 and is not comparable with trials 1 and 2. Filtered copy in results/trial_3_no_inner_boxes/ground_truth.csv (660 -> 346 rows); ground_truth.csv untouched. evaluate.py --trial 3 picks it up automatically.
- Files affected: experiments/object_detection/drop_inner_boxes.py, evaluate.py, results/trial_3_no_inner_boxes/

## D-077: Drop `cartoon character` as a label in trial 3
- Date: 2026-12-03
- Status: Accepted
- Context: Base boxes `cartoon character` on real people (false positives, e.g. the Almost Friday thumbnail).
- Options considered: keep it (D-060); drop it from trial 3 only.
- Decision: Drop `cartoon character` from trial 3 detections, keyword scores and ground truth, before the inner-box filter, so its boxes are not outer boxes. `anime character` stays. Trials 1 and 2 are unchanged.
- Rationale: User's call.
- Consequences: Changes the keyword list for trial 3 only (D-060 kept it for trial 2). Removed 4 ground-truth rows, 197 base and 79 OWLv2 boxes.
- Files affected: experiments/object_detection/drop_inner_boxes.py, results/trial_3_no_inner_boxes/

## D-078: Trial 3 results with filtered ground truth
- Date: 2026-12-03
- Status: Accepted
- Context: Rerun of trial 3 after D-076 and D-077.
- Decision: Record results. Base 2003 -> 458 boxes, OWLv2 3930 -> 638. mAP base 0.479, OWLv2 0.615; mAP_common 0.535 vs 0.617; micro F1 0.298 vs 0.426. OWLv2 minus base mAP is within noise (95% interval -0.03 to +0.20). With the unfiltered ground truth it was base 0.411, OWLv2 0.364.
- Consequences: The filtered ground truth removes most of the mAP drop. OWLv2 keeps the lead on recall (0.75 vs 0.37) but the mAP gap is no longer significant, so the combination case rests on recall and on labels each model does better.
- Files affected: experiments/object_detection/README.md

## D-079: Also drop `anime character` in trial 3 (and trial 4)
- Date: 2026-12-03
- Status: Accepted
- Context: Follow-on to D-077 (`cartoon character` dropped).
- Options considered: keep `anime character`; drop it as well.
- Decision: Drop `anime character` the same way, before the inner-box filter. Applies to trials 3 and 4. Trials 1 and 2 are unchanged. Supersedes the "anime character stays" part of D-077.
- Rationale: User's call.
- Consequences: Trial 3 rerun: base 2003 -> 408 boxes, OWLv2 3930 -> 614; 12 ground-truth rows removed (anime + cartoon). Trial 3 mAP base 0.495, OWLv2 0.594 (mAP_common 0.558 vs 0.596, within noise: -0.09 to +0.15). Micro F1 0.343 vs 0.415.
- Files affected: experiments/object_detection/drop_inner_boxes.py, results/trial_3_no_inner_boxes/

## D-080: Trial 4 = drop only boxes inside a `hand` or `head` box
- Date: 2026-12-03
- Status: Accepted
- Context: Dropping every inner box (trial 3) is aggressive. User wants to try dropping only inner labels found within `hand` and `head`; everything else is fine.
- Options considered: all inner boxes (trial 3); only inside hand/head (trial 4).
- Decision: `drop_inner_boxes.py --trial 4`: same containment rule (>=0.9 inside, IoU < 0.8, within each model), but only `hand`/`head` boxes count as outer boxes. `cartoon character` and `anime character` are dropped as in trial 3 (my assumption: user said everything else is fine, so I applied the label drops to this trial too). Ground truth filtered with the same detections proxy (D-076), written to the trial folder.
- Rationale: Keeps part labels like `glasses`/`beard` that sit inside `person`, while removing finger/nail-type duplicates inside hand and face parts inside head.
- Consequences: base 1619 -> 1305 boxes, OWLv2 3804 -> 3322. Ground truth 660 -> 570 rows. mAP base 0.533, OWLv2 0.724; mAP_common 0.582 vs 0.729; OWLv2 minus base +0.07 to +0.20 (significant). Micro F1 0.404 vs 0.398; recall 0.59 vs 0.92. Scores use a different ground truth than trials 1-3, so not directly comparable.
- Files affected: experiments/object_detection/drop_inner_boxes.py, prompts.py (TRIALS), results/trial_4_inner_of_hand_head/

## D-081: Also drop `dragon ball character`, `pixel art`, `dollar sign` in trials 3 and 4
- Date: 2026-12-03
- Status: Accepted
- Context: These three were already removed for OWLv2 in trial 2 (D-062/D-061 area); base still searched them.
- Options considered: drop for base only in trials 3/4; drop for both (no effect on OWLv2, already absent).
- Decision: Add them to the dropped-label set in `drop_inner_boxes.py`, applied to detections, keyword scores and ground truth in trials 3 and 4 (my assumption that both trials should get it). Trials 1 and 2 unchanged.
- Rationale: User's call.
- Consequences: Base 142 keywords in trials 3/4. Trial 3: base 1558 -> 424 boxes, mAP base 0.498 / OWLv2 0.594, within noise (-0.10 to +0.14); micro F1 0.338 vs 0.415. Trial 4: base 1558 -> 1244 boxes, OWLv2 3804 -> 3322; mAP base 0.540 / OWLv2 0.724 (mAP_common 0.582 vs 0.729), OWLv2 ahead by +0.07 to +0.20 (significant); micro F1 0.412 vs 0.398. Ground truth 660 -> 344 (trial 3) and 562 (trial 4).
- Files affected: experiments/object_detection/drop_inner_boxes.py, README.md, results/trial_3_no_inner_boxes/, results/trial_4_inner_of_hand_head/

## D-082: Stop tracking metrics; judge trials by the annotated images
- Date: 2026-12-03
- Status: Accepted
- Context: Trials 3 and 4 use filtered ground truths, so their metrics are not comparable with each other or with trials 1-2.
- Options considered: keep reporting mAP/F1 after each trial; stop and review the annotated images.
- Decision: User will look at the annotated images and decide when a trial is good. Do not report metrics after each change unless asked.
- Rationale: User's call.
- Consequences: Still run evaluate.py as part of a rerun, but only mention it if asked. Images are in results/<trial>/annotated/.
- Files affected: none

## D-083: Trial 5 = trial 4 + `epic games logo` precedence + more dropped labels
- Date: 2026-12-03
- Status: Accepted
- Context: User wants a fifth trial where labels inside an `epic games logo` are dropped and the logo takes precedence, plus more label drops.
- Options considered: build on trial 4 (hand/head outer rule); build on trial 3 (any outer box). Chose trial 4 as the base (my assumption, the user did not say).
- Decision: `drop_inner_boxes.py --trial 5`. Outer boxes are `hand`, `head` and `epic games logo`. A box of a different label that is >=0.9 inside an `epic games logo` box is dropped whatever the IoU (the logo wins even over near-identical boxes). Labels dropped in trial 5 on top of D-077/D-079/D-081: exclamation mark, youtube logo, google logo, border outline, red circle, doordash logo, iron man suit, playstation logo, armor suit, nintendo switch, toy figures, sticker. Ground truth filtered with the detections proxy (D-076), 660 -> 550 rows. Trials 1-4 unchanged.
- Rationale: User's call.
- Consequences: Base 1254 -> 864 boxes, OWLv2 3653 -> 3179 (after label drops, before the inner filter). Several of these labels were already removed for OWLv2 in trial 2, so they only change base. Per D-082 metrics are not reported; images are in results/trial_5_epic_games_logo/annotated/.
- Files affected: experiments/object_detection/drop_inner_boxes.py, prompts.py (TRIALS), results/trial_5_epic_games_logo/

## D-084: Trial 6 = trial 5 + 11 more dropped labels
- Date: 2026-12-03
- Status: Accepted
- Context: From the trial 5 images (e.g. the ice cube thumbnail, where base stacks speech bubble / video game screenshot / petri dish on one box) the user wants more labels dropped.
- Options considered: build on trial 5; build on trial 4. Chose trial 5 (my assumption: the user did not say).
- Decision: `drop_inner_boxes.py --trial 6` keeps all trial 5 rules (hand/head/epic games logo outer boxes, label drops) and also drops video game screenshot, petri dish, paint splatter, 3D printed part, question mark, briefcase of cash (user wrote "breifcase of cash"; the keyword is `briefcase of cash`), speech bubble, postmates logo, team logo, thumbs up icon, thumbs down icon. Ground truth filtered the same way (660 -> 536 rows).
- Rationale: User's call.
- Consequences: Base 1134 -> 785 boxes, OWLv2 3373 -> 2933 (after label drops, then the inner filter). video game screenshot, question mark, postmates logo and team logo were already removed for OWLv2 in trial 2, so they change base only; the others affect both. Metrics not reported (D-082); images in results/trial_6_more_labels_dropped/annotated/.
- Files affected: experiments/object_detection/drop_inner_boxes.py, prompts.py (TRIALS), results/trial_6_more_labels_dropped/

## D-085: `red arrow` is exempt from the epic games logo precedence rule
- Date: 2026-12-03
- Status: Accepted
- Context: In hacksmith__3TDn9a0e6qA.jpg the `epic games logo` box (a false positive covering the arrow and dollar signs) removed a correct `red arrow` 0.57 (IoU 0.94 with the logo box).
- Options considered: keep precedence for every label; exempt `red arrow`.
- Decision: `red arrow` is never dropped because of an `epic games logo` box (`PRECEDENCE_EXEMPT` in `drop_inner_boxes.py`). Trials 5 and 6 rerun. Other labels still lose to the logo; hand/head rules unchanged.
- Rationale: User's call: red arrow should not be replaced by the epic games logo rule.
- Consequences: Base 7 more boxes kept in each of trials 5 and 6 (trial 5 base 864 -> 871, trial 6 785 -> 792); OWLv2 unchanged (it has no epic games logo). Ground truth unchanged (550 / 536 rows). Not committed yet.
- Files affected: experiments/object_detection/drop_inner_boxes.py, results/trial_5_epic_games_logo/, results/trial_6_more_labels_dropped/

## D-086: A red arrow beats an overlapping `ubereats logo` / `epic games logo` (trials 5 and 6)
- Date: 2026-12-03
- Status: Accepted
- Context: Follow-on to D-085. The logos are often false positives on arrows; user wants only the `red arrow` kept when they overlap.
- Options considered: any intersection; IoU >= 0.8 or one box >= 0.9 inside the other (my choice: "overlap" is not defined by the user, this matches the thresholds used elsewhere and avoids deleting logos that merely touch an arrow); only exact IoU.
- Decision: In trials 5 and 6, within each model, an `ubereats logo` or `epic games logo` box that overlaps a `red arrow` box (IoU >= 0.8, or either box >= 0.9 inside the other) is dropped; the red arrow stays. A logo dropped this way no longer acts as an outer box in the epic games logo precedence rule, so boxes it covered (e.g. hair, finger) are only subject to the hand/head rules. Ground truth filtered the same way.
- Rationale: User's call.
- Consequences: In trial 2 detections 9 images have a base logo overlapping a red arrow (AlphaPhoenix, Fireship, MichaelReeves, PracticalEngineering, TheActionLab, colinfurze, hacksmith, simonegiertz, whatslaps). Base trial 5: 871 -> 868 boxes, trial 6: 792 -> 784; ground truth 549 / 535 rows. OWLv2 unchanged. Overlap thresholds can be changed if the user wants a looser or tighter rule.
- Files affected: experiments/object_detection/drop_inner_boxes.py, results/trial_5_epic_games_logo/, results/trial_6_more_labels_dropped/

## D-087: An `epic games logo` beats an overlapping `ubereats logo` (trials 5 and 6)
- Date: 2026-12-03
- Status: Accepted
- Context: Follow-on to D-086. The two logo labels often sit on the same box.
- Options considered: keep both; drop the `ubereats logo` when it overlaps an `epic games logo`.
- Decision: In trials 5 and 6, within each model, an `ubereats logo` that overlaps an `epic games logo` (same overlap definition as D-086: IoU >= 0.8, or either box >= 0.9 inside the other) is dropped; the epic games logo stays. Runs after the red arrow rule (D-086), so an epic games logo already removed for a red arrow no longer removes an ubereats logo.
- Rationale: User's call.
- Consequences: No change in box counts (base trial 5 868, trial 6 784): the epic games logo precedence rule already dropped an ubereats logo that sat >= 0.9 inside an epic games logo, so the new rule only makes the order explicit and also covers an ubereats logo that contains the epic games logo. Ground truth unchanged (549 / 535 rows). Annotated image write for trial 6 stopped at compare/Ididathing__D63FTbswmjw.jpg (file locked by another program); detections are unchanged from before this rule, so the existing images are still correct.
- Files affected: experiments/object_detection/drop_inner_boxes.py

## D-088: Trial 7 = trial 6 + `plate of food` dropped + base relabelled for training
- Date: 2026-12-03
- Status: Accepted
- Context: The user is preparing bounding boxes across the whole dataset so the final model is easier to train.
- Options considered: relabel before or after the filter rules; relabel in detections only or also in keyword scores; relabel both models or base only.
- Decision: `drop_inner_boxes.py --trial 7` keeps every trial 6 rule, also drops `plate of food`, then relabels base boxes after all filtering: woman -> person, boy -> person, epic games logo -> overlayed text, ubereats logo -> overlayed text (new `original_label` column keeps the old name; `overlayed text` boxes get prompt_category `overlays`). Base only, as asked (OWLv2 has none of these labels). Filter rules run on the original labels, so the logo and red arrow rules behave as in trial 6. Only detections.csv is relabelled; keyword_scores.csv and ground_truth.csv keep the original labels, so evaluate.py now skips labels not in the keyword list (metrics for trial 7 are not meaningful, D-082). Annotated images show the new labels.
- Rationale: Relabel last so earlier decisions still apply; keeps scores comparable with trial 6.
- Consequences: Base 1131 -> 781 boxes (156 relabelled: 53 epic games logo, 53 boy, 38 woman, 12 ubereats logo -> 165 `person`, 65 `overlayed text` in total); OWLv2 3369 -> 2929. Open issue, not acted on: after relabelling, 57 same-label box pairs with IoU >= 0.8 exist (36 image/label combos), mainly base `person` next to a former woman/boy, so duplicates remain. Cross-model merging of base and OWLv2 boxes is also not done yet.
- Files affected: experiments/object_detection/drop_inner_boxes.py, evaluate.py, prompts.py (TRIALS), README.md, results/trial_7_relabeled_for_training/

## D-089: Also relabel base `child` as `person` in trial 7
- Date: 2026-12-03
- Status: Accepted
- Context: Follow-on to D-088 (woman and boy -> person).
- Decision: Base `child` boxes are relabelled `person` too (same rule, applied after filtering; `original_label` keeps `child`). Trial 7 rerun.
- Rationale: User's call.
- Consequences: 183 base boxes relabelled now (53 epic games logo, 53 boy, 38 woman, 27 child, 12 ubereats logo). Box counts unchanged (base 781, OWLv2 2929). The duplicate same-label pair count from D-088 (57) was measured before this change and will be higher.
- Files affected: experiments/object_detection/drop_inner_boxes.py, README.md, results/trial_7_relabeled_for_training/

## D-090: Red arrow vs ubereats/epic games logo: only an almost identical arrow wins (replaces D-085 and the arrow part of D-086)
- Date: 2026-12-03
- Status: Accepted
- Context: A red arrow clearly inside a logo box should lose to the logo; the arrow should only win when its box is almost exactly the logo's box.
- Options considered: keep D-085/D-086 (arrow always wins over an overlapping logo); arrow wins only when IoU is high, logo wins when the arrow is clearly inside it.
- Decision: Trials 5, 6 and 7, within each model: (1) a logo (`ubereats logo` or `epic games logo`) with IoU >= 0.8 against a `red arrow` is dropped, the arrow stays; (2) the D-087 rule (epic games logo beats an overlapping ubereats logo) runs; (3) a `red arrow` that is >= 0.9 inside a remaining logo, IoU < 0.8, is dropped, the logo stays. The `red arrow` exemption from the epic games logo precedence rule (D-085) is removed (an almost identical arrow already survives because its logo is dropped first). A logo that is clearly inside a red arrow is no longer dropped: no rule applies, both stay (my reading of "only default to red arrow if almost exactly the same"). Supersedes the arrow rules in D-085 and D-086; D-087 unchanged.
- Rationale: User's call.
- Consequences: On trial 2 base detections: 3 logos dropped for a near-identical arrow (2 images), 11 arrows dropped inside a logo (8 images). Trial 5 base 859 boxes (was 868), trial 6 780 (was 784), trial 7 777 (was 781); OWLv2 unchanged. Ground truth 550 / 536 / 535 rows. Also made draw_boxes.py skip images another program has open and list them (two trial 6 compare images, Ididathing__D63FTbswmjw and Ididathing__Jf4GBKmU8Ww, were open and are stale until redrawn).
- Files affected: experiments/object_detection/drop_inner_boxes.py, draw_boxes.py, results/trial_5_epic_games_logo/, results/trial_6_more_labels_dropped/, results/trial_7_relabeled_for_training/

## D-091: Pseudo-label only the train split of the full dataset (for now)
- Date: 2026-12-03
- Status: Accepted
- Context: The user wants a labelled training dataset built with the trial 7 base Grounding DINO setup across the whole image dataset (18,768 videos, 48 creators, in BigQuery `youtube_thumbnails.videos` and the Drive folder "Thumbnail Images"). The docs (thumbnail_generation_research.md, step 1) propose a time-based split within each creator by `published_at`: oldest 70% train, next 15% val, newest 15% test. Base takes about 3.7 s/image on the Intel Arc B580, so all images would take about 19 hours.
- Options considered: label every image; label train only; label train + val.
- Decision: Label the train split only (about 13,100 images, roughly 13.5 hours) for now. The script still downloads all images and writes the train/val/test split; labelling takes a `--splits` option so val (or test) can be added later. My first plan to label everything was a misreading of "full dataset" and was rejected.
- Rationale: Only training needs labels; val/test labels from the same model cannot measure label accuracy; the 100 hand-labelled images remain the real check.
- Consequences: Val/test have no labels yet. Split ratios 70/15/15 are from the docs' example and still need confirming. Output format (YOLO vs COCO) not yet decided.
- Files affected: none yet

## D-092: Save the pseudo-labelled dataset in COCO format
- Date: 2026-12-03
- Status: Accepted
- Context: Format choice for the train-split pseudo-labels (D-091).
- Options considered: YOLO (one .txt per image, normalized boxes); COCO (one JSON per split, pixel boxes plus metadata).
- Decision: COCO. The per-image detections CSV with scores is kept alongside.
- Rationale: User's call: COCO carries more data that can be filtered later, rather than relabelling for about 13 hours when more is needed.
- Consequences: Split ratios (70/15/15 by `published_at` within each creator) still to be confirmed. Conversion to YOLO later is possible.
- Files affected: none yet

## D-093: Keep fp32 and a single process for the full-dataset labelling
- Date: 2026-12-03
- Status: Accepted
- Context: Benchmark on 10 images, base model, Intel Arc B580: one process fp32 4.44 s/image; two processes fp32 7.1 s/image each (about 1.25x total throughput); one process fp16 3.31 s/image (about 1.34x, but 211 vs 209 detections, so not identical to trial 7).
- Options considered: two processes; fp16; fp32 single process with image download/decoding overlapped on threads.
- Decision: fp32, single GPU process, downloads on threads. Matches the trial 7 setup exactly. Expected about 13 hours for the train split.
- Rationale: User's call: stay identical to trial 7 rather than save about 3 hours.
- Consequences: Long run; the labelling stage must be resumable.
- Files affected: none yet

## D-094: label_dataset.py builds the pseudo-labelled COCO dataset
- Date: 2026-12-03
- Status: Accepted
- Context: D-091 to D-093: label the train split with the trial 7 base Grounding DINO setup, COCO output, fp32.
- Options considered: re-implement the trial 7 steps in the new script; share the code with the trial scripts.
- Decision: `experiments/object_detection/label_dataset.py` with stages manifest, download, label, export (resumable). The detector code was moved out of `run_baseline.run_model` into `load_detector` / `detect_image`, and the trial 7 rules out of `drop_inner_boxes.main` into `apply_trial`, so the dataset run and the trials share the same code. Splits assumed from the docs' example: per creator by `published_at`, oldest 70% train, next 15% val, newest 15% test (13,137 / 2,816 / 2,815 images, 18,768 videos, 48 creators). Read-only Google token `token_readonly.json`; images go to `images/full_dataset/` (git-ignored); outputs to `experiments/object_detection/labeled_dataset/` (not ignored: manifest, raw detections, progress, coco/<split>.json). COCO annotations carry score, original_label and prompt_category; images carry video_id, channel, published_at and split.
- Rationale: Identical code path to the trial 7 results.
- Consequences: Checked: trial 7 results regenerate identically after the refactor; the new detector function gives the same boxes and labels as the saved trial 2 base run (scores differ by up to 2.5e-4 from GPU run-to-run noise). A 12-image end-to-end test passed (3.9 s/image, valid COCO, every creator's train <= val <= test by date). The full train run (13,137 images, about 14 hours) has not been started. The 70/15/15 ratio still needs the user's confirmation.
- Files affected: experiments/object_detection/label_dataset.py, run_baseline.py, drop_inner_boxes.py, .gitignore

## D-095: Share the dataset through the Drive "data" folder, metadata through Cloud Storage
- Date: 2026-12-03
- Status: Accepted (the Cloud Storage part is superseded by D-097)
- Context: Every teammate should not run a 14-hour labelling job. Options discussed: Cloud Storage bucket for everything (uploads are free; storage about $0.02/GB/month, downloads about $0.12/GB egress), or Google Drive folders. User chose Drive for images and GCP for the small COCO metadata.
- Options considered: bucket for everything; Drive for everything; Drive for images + bucket for metadata.
- Decision: Drive layout under the Computer Vision shared drive, `data/`: `raw` (the scraper folder, formerly "Thumbnail Images", same folder id 1ZnJkfHHtUeDsuR80pDtq4AP-ikVhbIlS), `labelled training` (labelled train images), `val` and `test` (images only, not labelled). Only the train split is labelled (D-091 stands, user confirmed). COCO json, manifest and detections go to a Cloud Storage bucket (name not given yet). Images are copied inside Drive (files.copy, server side) into flat folders named `<video_id>.jpg`; COCO `file_name` is `<video_id>.jpg`, relative to the split folder (my choice: flat folders, no per-creator subfolders). New stages in label_dataset.py: `publish` and `metadata`; `download` now defaults to the train split only, because val/test are copied inside Drive. Write access uses a separate token, `token_upload.json` (git-ignored).
- Rationale: Nothing is uploaded from the laptop, so no bandwidth or egress cost; teammates download a single folder.
- Consequences: Needs the user's browser login for write scopes, a bucket name, and `pip install google-cloud-storage` (not installed). `labelled training` receives only images that have been labelled.
- Files affected: experiments/object_detection/label_dataset.py, .gitignore, README.md

## D-096: Scraper unaffected by the Drive restructuring; labels updated
- Date: 2026-12-03
- Status: Accepted
- Context: The Drive folders were reorganised into data/raw, labelled training, val, test. Checked the scraper: `PARENT_FOLDER` is a folder id, and the folder with that id is now named `raw` and sits in the shared drive under `data`; file ids in BigQuery (`drive_file_id`) are unchanged (sampled 3, all found, not trashed). The scraper already sends supportsAllDrives / includeItemsFromAllDrives on every Drive call.
- Decision: No functional change to scraper.py; only the stale "Thumbnail Images" comment and docstring now say `raw`. label_dataset.py's download request now also sends supportsAllDrives. `generation/smoke_test.py` still looks for a local copy at images/Thumbnail Images/<creator> (a local folder name, left as is).
- Consequences: If the folder is ever re-created instead of moved, PARENT_FOLDER and the BigQuery drive_file_id values would need updating.
- Files affected: scraper.py, experiments/object_detection/label_dataset.py

## D-097: Put the labels in a new BigQuery table instead of a Cloud Storage bucket
- Date: 2026-12-03
- Status: Accepted
- Context: The BigQuery console shows the project is in Sandbox (no billing), so a bucket is probably not available; labels are tabular and the scraper already lives in dataset youtube_thumbnails. The user chose BigQuery and asked for a new table, not an existing one, since the data will be used for the model.
- Options considered: bucket with COCO json; add columns or rows to an existing table; new table.
- Decision: New table `youtube-scraper-512714.youtube_thumbnails.pseudo_labels`: one row per labelled image (video_id, image_id, file_name, split, channel, published_at, width, height, drive_folder, model, pipeline, labelled_at) with the boxes as a repeated record (label, category_id, original_label, prompt_category, score, x, y, width, height, area); images with no boxes are kept. New stage `label_dataset.py bigquery` (replaces `metadata`): refuses to run if the table exists unless `--replace`, which only drops and recreates this table; `--dry-run` prints a row. Write token scopes are now Drive + BigQuery (no Cloud Storage), so `google-cloud-storage` is not needed. COCO json stays a local output (`labeled_dataset/coco/`).
- Rationale: Nothing in the existing tables is touched; teammates can query it or export it.
- Consequences: The dataset's tables show an expiration of Dec 25, 2026 in the console (sandbox); if that applies to the new table too, it needs billing enabled on the project or an export before then. Not yet written to BigQuery: needs the labels (labelling not restarted) and the user's browser login for write access.
- Files affected: experiments/object_detection/label_dataset.py, README.md

## D-098: Trial 8 - Grounding DINO base, logos only, on the 100-image subset
- Date: 2026-12-03
- Status: Accepted
- Context: The user wanted a separate experiment that runs only Grounding DINO base over the labeled subset and looks only for the ubereats logo and epic games logo, called trial 8, on a new branch.
- Options considered: branch from local main (stale, lacked trials 4-7 and PR #12); branch from origin/main; new script vs reuse run_baseline.py with a new trial id.
- Decision: Branch `eda/trial-8-logos-only` from origin/main (local main was behind, so the first branch was deleted before any commit and recreated). Reuse run_baseline.py and draw_boxes.py via `--trial 8`; `prompts.LOGOS_ONLY` holds the two keywords in one "logos" prompt; default thresholds; no box filtering. Ran base only on 100 images (labels.csv in the folder is not an image).
- Rationale: Smallest change, same outputs and MLflow layout as other trials, thresholds comparable.
- Consequences: 346 raw boxes (183 epic, 163 ubereats), mean scores about 0.35 to 0.37, so both labels fire on ~90% of images at low confidence; next step is checking the annotated images and probably a higher threshold. Not evaluated against ground truth.
- Files affected: experiments/object_detection/prompts.py, experiments/object_detection/README.md, experiments/object_detection/results/trial_8_logos_only/

## D-099: Publish the train labels as soon as labelling finishes, without a manual spot check
- Date: 2026-12-03
- Status: Accepted
- Context: The labels are not hand-checked. Asked whether to publish to Drive and BigQuery right after labelling or wait for the user to check some annotated images first.
- Options considered: publish as soon as labelling finishes; wait for a spot check.
- Decision: Publish as soon as it finishes: `publish` (labelled train images into Drive "labelled training"), then `bigquery` (new table pseudo_labels). My reading of the user's "No, what you have is fine" (the wording was ambiguous; it is the plan already agreed in D-095 and D-097).
- Rationale: User's call.
- Consequences: Unchecked pseudo-labels go into the shared folder and table. The `pseudo_labels` table records model and pipeline, and the 100 hand-labelled images remain available for a later check.
- Files affected: none

## D-100: Finish the train labelling on a Colab GPU
- Date: 2026-12-03
- Status: Accepted
- Context: The local run labelled 2,660 of 13,137 train images (about 3.8 s/image on the Intel Arc B580), then every remaining image failed with OUT_OF_DEVICE_MEMORY at 17:57 (probably another GPU job running at the same time; not verified) and the script skipped through about 8,950 images in 1 to 2 minutes without recording them. The machine was then restarted.
- Options considered: resume locally; resume on a Colab GPU.
- Decision: Resume on Colab with `experiments/object_detection/label_dataset_colab.ipynb`, same code path, fp32, transformers pinned to 5.20.1 (local version). The saved state (manifest.csv, progress.tsv, raw_base_detections.csv) goes to a Drive folder so a disconnect only loses the last 20 images; the three files are copied back locally afterwards, and `export`, `publish` and `bigquery` run locally where the logins are. Changes: label_dataset.py uses Colab's login when running in Colab; the label stage now stops after 5 errors in a row instead of skipping on; run_baseline.py imports mlflow only in main().
- Rationale: User's call; a T4 should be faster than the Arc GPU (not measured).
- Consequences: Scores from CUDA may differ by tiny amounts from the XPU ones (GPU noise); labels near a threshold could differ. The local errors.txt contains the 8,954 out-of-memory entries and should be cleared. Not run yet.
- Files affected: experiments/object_detection/label_dataset.py, run_baseline.py, label_dataset_colab.ipynb

## D-101: Annotated preview copies in Drive, after the labelling, storing and splitting are done
- Date: 2026-12-03
- Status: Accepted
- Context: `publish` copies the original, unmarked images into `labelled training` (boxes live in the BigQuery `pseudo_labels` table and the COCO json); nothing shows the boxes drawn on images for the team.
- Options considered: preview images only locally; annotated copies in a separate Drive folder as well; annotated images in the training folder (rejected: training needs clean images).
- Decision: Also put annotated copies (boxes, labels and scores drawn) in a separate Drive folder for people to browse, not in `labelled training`. Done only after the initial process (labelling the train split, publishing images, creating the BigQuery table, splitting) is finished. Folder name and which images (all train, or a sample) not decided yet.
- Rationale: User's call.
- Consequences: Needs a drawing step that reads the final trial 7 boxes (a preview script, not written yet) and a Drive write.
- Files affected: none yet

## D-102: Stop raising the BigQuery billing / Dec 25 table expiry
- Date: 2026-12-03
- Status: Accepted
- Context: The BigQuery console shows Sandbox mode and a Dec 25, 2026 expiry on the existing tables; I raised enabling billing or exporting several times.
- Decision: Do not bring up billing or the table expiry again unless the user asks.
- Rationale: User's call; they know about it.
- Consequences: The `pseudo_labels` table may expire with the others (not verified). Not mentioned again by default.
- Files affected: none

## D-103: Pause the train labelling and carry the progress files to another machine through git
- Date: 2026-12-04
- Status: Accepted
- Context: Labelling was at about 10,300 of 13,137 train images when the user had to continue from a different location and machine.
- Options considered: wait for the local run to finish; pause and move the state through git.
- Decision: Stop the local job and commit labeled_dataset/manifest.csv, progress.tsv and raw_base_detections.csv (about 37 MB) to data/colab-labeling. Resume on the other machine with `label_dataset.py all`. Duplicate rows (from two jobs that ran at the same time) are left in for now and removed before `export`.
- Rationale: The label stage resumes from progress.tsv; the files are well under GitHub's 100 MB limit.
- Consequences: The other machine needs its own client_secret*.json and logins (git-ignored) and a Drive download of the train images. Up to 20 images done after the last flush may be redone.
- Files affected: experiments/object_detection/labeled_dataset/{manifest.csv,progress.tsv,raw_base_detections.csv}, decisions.md

## D-104: Thumbnail entropy experiment - outcome metric and what is committed
- Date: 2026-12-03
- Status: Accepted
- Context: New experiment on how thumbnail entropy relates to views relative to a channel baseline, plus PCA of the thumbnails (feature plan steps 2 and 4). Needed view counts and upload order per channel; these came from yt-dlp's public channel listings (no API key), fetched 2026-12-03.
- Options considered: baseline = channel-wide mean (ignores channel growth and video age) vs. a rolling median of neighbouring uploads.
- Decision: lift = log10(views) - log10(median views of the 10 uploads before and 10 after on the same channel). Videos under 30 days old and channels with fewer than 20 usable videos are left out (15,729 videos, 47 channels). Entropy features standardised within channel; standard errors clustered by channel. Commit the code, CSV/JSON outputs and both reports (Markdown and HTML), but not data/thumbs_64x36.npy (109 MB, over GitHub's 100 MB limit; extract_features.py rebuilds it).
- Rationale: Compares each video with its own channel at the time it was uploaded, so channel size, growth and video age drop out together.
- Consequences: lift is in experiments/thumbnail_entropy/data/analysis_table.csv keyed by (channel, video_id), so other features can be tested against the same target. View counts are a snapshot; refetching moves the numbers. The input zip (15,815 thumbnails) may be only the first part of a split Drive download. Main result: the plainest 10% of a channel's thumbnails get 12.3% fewer views than the rest; above that, more entropy adds nothing; no pixel component survives FDR correction.
- Files affected: experiments/thumbnail_entropy/, .gitignore


## D-105: Deduplicate the train labelling outputs, keeping the first block per image
- Date: 2026-12-07
- Status: Accepted
- Context: Train labelling is complete (13,137/13,137 images). Two concurrent jobs left duplicate rows in progress.tsv (16,797 rows) and raw_base_detections.csv (351,817 rows); D-103 deferred removal until before `export`.
- Options considered: drop exact duplicate rows (would also drop legitimately identical boxes within one image); keep only the first contiguous block of rows per image.
- Decision: Keep the first block per image in raw_base_detections.csv (-> 268,889 rows) and the first line per image in progress.tsv (-> 13,137 rows).
- Rationale: Duplicates were whole repeated blocks per image (3,689 images appeared in more than one block); progress lines for the same image were identical.
- Consequences: Original duplicated versions remain in git history (commit 678a943). No images lost; 3 train images have no detections.
- Files affected: experiments/object_detection/labeled_dataset/{progress.tsv,raw_base_detections.csv}, decisions.md

## D-106: Labelling pipeline finished; transfer learning on Grounding DINO base planned
- Date: 2026-12-07
- Status: Accepted
- Context: Train labelling is complete. Export, publish and BigQuery load were run, and the next phase is transfer learning.
- Options considered: keep all 100 label names vs drop or merge rare ones; YOLO-World vs Grounding DINO base as the model; run training locally vs a Colab notebook.
- Decision: Export wrote coco/train.json (13,137 images, 100,566 boxes); 13,137 train images were copied to the Drive "labelled training" folder; 13,137 rows were loaded into youtube_thumbnails.pseudo_labels. Fine-tune Grounding DINO base, keep all 100 label names as they are, run it on Colab through a notebook that calls a script, and skip scoring for now. The freezing scheme is not yet chosen (Option 1, frozen backbone and text encoder, was proposed).
- Rationale: The user chose to keep the label set and the Grounding DINO base model; the local PyTorch is the XPU build, so training needs a Colab GPU.
- Consequences: Rare labels (some under 5 boxes) and near-duplicate names (arrow/red arrow, jersey/basketball jersey) stay in. No val/test labels, so no scoring yet. Claude cannot run Colab, so the user runs the notebook. coco/train.json was committed and pushed (f34040f).
- Files affected: experiments/object_detection/labeled_dataset/coco/train.json, decisions.md

## D-107: Grounding DINO base fine-tuning script and Colab notebook
- Date: 2026-12-07
- Status: Accepted
- Context: The user bought Colab Premium credits (T4 GPU, personal Gmail, which can open the "Computer Vision" shared drive) and approved writing the training script and notebook. Two problems showed up in testing: the label names do not fit one prompt, and HF's loss is dominated by one term.
- Options considered: one 100-plus-name prompt vs per-image prompts; keep HF's total loss vs drop `loss_ce_enc`; batch 2 vs batch 1 with accumulation; freeze backbone and text encoder vs train more.
- Decision: Per-image prompts (labels in the image plus random negatives up to 240 tokens), because all label names are about 300 tokens and the model reads 256. Total loss without `loss_ce_enc` (about 400,000 on real thumbnails vs 0.01 to 0.3 for the other terms). Batch size 1 with accumulation 16 (T4 memory could not be tested locally), lr 1e-5, 3 epochs, fp32, backbone and text encoder frozen (36.5M of 232.3M parameters train). 500 images are held out and only their loss is reported; there is no other scoring. At inference the names must be split over two prompts (`label_chunks`).
- Rationale: Found by running the script on 12 real thumbnails locally. The settings are starting values for a hyperparameter search.
- Consequences: The notebook clones the branch, so the script and notebook must be committed and pushed before running it. The encoder-proposal classification head is not trained. Claude cannot run Colab; the user runs the notebook.
- Files affected: experiments/object_detection/train_grounding_dino.py, experiments/object_detection/train_grounding_dino_colab.ipynb, decisions.md

## D-108: No Optuna hyperparameter search
- Date: 2026-12-07
- Status: Accepted
- Context: The user asked whether Optuna could be used for the Grounding DINO fine-tuning hyperparameters.
- Options considered: Optuna search with short pruned trials; a single baseline run with the current settings.
- Decision: Drop Optuna; do not bring it up again unless the user asks.
- Rationale: User's call.
- Consequences: The current defaults (lr 1e-5, 3 epochs, accum 16, frozen backbone and text encoder) are used as they are; the held-out loss stays in the script but only for monitoring.
- Files affected: none

## D-109: Check the fine-tuned detector with agents on every val and test image
- Date: 2026-12-08
- Status: Accepted
- Context: Val and test (about 5,600 images) are too many to check by hand, and the 100 hand-labelled images are the only other check.
- Options considered: agent review of a random sample (300 to 500 images); agent review of every image; 15 to 20 images per agent vs 10.
- Decision: Every val and test image is judged by an agent, 10 images per agent (about 560 agents). The user is fine with the token usage (school enterprise account; billing not verified).
- Rationale: The user wants full coverage. 10 per agent keeps each judgement careful and the boxes legible.
- Consequences: Needs the fine-tuned model to finish training and a detector run on val and test first. Running that many agents needs the user's explicit go-ahead to use a workflow. The agent verdicts are an estimate, not ground truth.
- Files affected: none yet

## D-110: Inference script for the fine-tuned detector
- Date: 2026-12-08
- Status: Accepted
- Context: D-109 needs the fine-tuned model run over val and test before the agent check.
- Options considered: one script reusing the labelling code (run_baseline.detect_image) vs a separate script for the fine-tuned model.
- Decision: New run_finetuned.py. It splits the 114 label names over two prompts (`label_chunks`), runs each image once per prompt, merges the detections, and applies per-label NMS at IoU 0.5 (`--nms`). It uses the labelling thresholds (prompts.BOX_THRESHOLD and TEXT_THRESHOLD) and the raw_base_detections.csv columns without `model` and `prompt_category`. It is resumable through a progress file.
- Rationale: The fine-tuned model has no per-image keyword prompts; the labelling code is built around them. NMS is my addition because the labelling run's drop_inner_boxes step is not applied here.
- Consequences: Smoke-tested locally on 3 images with a tiny test model only; not run on val or test. Needs the val and test images on the Colab machine (`label_dataset.py download --download-splits val test`).
- Files affected: experiments/object_detection/run_finetuned.py

## D-111: Separate Colab notebook for the val and test detection run
- Date: 2026-12-08
- Status: Accepted
- Context: Asked whether to add the val and test cells to the training notebook.
- Options considered: add cells to train_grounding_dino_colab.ipynb; a separate run_finetuned_colab.ipynb.
- Decision: Separate notebook; the training notebook is left untouched.
- Rationale: The user's training run uses that notebook and any edit still needs a manual rerun to take effect, so there is no benefit in changing it.
- Consequences: Both notebooks use the same OUT_DIR; the new one reads OUT_DIR/final and writes OUT_DIR/detections/finetuned_detections.csv. Not run yet.
- Files affected: experiments/object_detection/run_finetuned_colab.ipynb

## D-112: How the agents judge the fine-tuned detector's boxes
- Date: 2026-12-08
- Status: Accepted
- Context: D-109 decided that agents check every val and test image, 10 images per agent, but not what they judge.
- Options considered: precision only vs precision and recall; a separate "loose box" category vs ignoring box quality; counting duplicate boxes as correct, as false positives, or ignoring the extra one; annotated image only vs also the original; re-applying the trial rules (`drop_inner_boxes.apply_trial`) to the fine-tuned detections vs judging them as they are; counting every visible object in the label list as missed (label list only) vs leaving out objects the training rules dropped (rule-aware).
- Decision: The reference is the final label list (the 114 names in coco/train.json, the same list run_finetuned.py prompts with). Each drawn box is one of three cases: (1) right object, right label; (2) right object, wrong label; (3) wrong object (background or nothing there). A visible object whose label is in the list and that has no box is a missed object, so recall is tracked: precision = case 1 / all boxes, recall = case 1 / (case 1 + missed). Rule-aware: an object the training rules would have dropped is not missed, e.g. a finger inside a `hand` box, hair or glasses inside a `head` box, or anything inside an `overlayed text` box (the training rules dropped objects inside an `epic games logo` box, which became `overlayed text`; the agent only sees the final labels, so the exemption is by `overlayed text`, which also exempts overlay text that was never that logo); an object inside any other box still counts as missed when the rules would have kept it (e.g. `person`, `headphones`). The agent prompt states these rules. Box quality is not tracked; a box counts as the right object as long as it is on that object. For duplicates (two boxes on one object, with the same or different labels) the agent looks at the image, keeps the box or label it thinks is more accurate and ignores the other, which counts as neither correct nor wrong. Each agent gets the original thumbnail first, only as a reference for what is in the image, and judges the boxes on the annotated copy. No post-filter: the fine-tuned detections are not run through `apply_trial`, because the model was trained on data that already went through it and the label list is already final. Output: each agent writes one JSON file per batch (per image: a verdict for every box, and the list of missed objects); a script flattens it into CSV tables joined on the image id, for the later regression on objects and their locations. Missed objects are recorded as the label only, one entry per missing object (labels repeated), with no location.
- Rationale: The user wants to see how often the model finds the right object with the right label, the right object with the wrong label, and the wrong object, plus what it misses, measured against what it was trained to find. Rule-aware recall keeps misses from being inflated by parts the model was told not to box.
- Consequences: Recall is an estimate: it only counts objects the agent noticed, so it reads high. Case 2 shows which labels get confused. The agent has to apply the drop rules consistently across about 560 agents, so the prompt must spell them out and the pilot should check this. Checked in the data: no dropped label is in the list; `green slime` was never dropped (46 training boxes); `circuit board`, `goku`, `lightning` and `toolbox` have no training boxes, so expect no correct detections for them. The relabel and logo-precedence rules key on original label names the fine-tuned model no longer outputs, so they would do nothing anyway. A 20-image pilot checks how consistently the agents see the images before the full run. The agent prompt is drafted in agent_check_prompt.md; the exact JSON schema, annotated-image script, flattening script and aggregation are not written yet.
- Files affected: none yet

## D-113: Keep the agent check; no mAP against hand labels or teacher-model comparison
- Date: 2026-12-08
- Status: Accepted
- Context: The user asked whether there are standard alternatives to the agent check of val and test (D-109, D-112).
- Options considered: agent review of every image; COCO mAP and per-label scores against hand-labelled ground truth (only a sample, needs labelling time, also measures box tightness); agreement with a stronger teacher model such as a bigger Grounding DINO or OWLv2 (automatic, but measures agreement with another model, and the labels already came from Grounding DINO).
- Decision: Keep the agent check as planned.
- Rationale: The user finds the agent method interesting; it covers every image and judges the right object and label, not just agreement with a model.
- Consequences: No box-tightness metric (D-112 already leaves box quality out); the 100 hand-labelled images and evaluate.py stay available if a mAP number is wanted later.
- Files affected: none

## D-114: Fine-tuned detections: CSV on Colab, then loaded into BigQuery from the user's computer
- Date: 2026-12-08
- Status: Accepted
- Context: The user asked to store the fine-tuned detections in a BigQuery table instead of only a CSV.
- Options considered: write to BigQuery directly from Colab (the Colab login may be a personal Gmail without write access to youtube-scraper-512714, and resuming would need table queries); keep the CSV on Colab and load it locally with the account that already has access.
- Decision: run_finetuned_colab.ipynb keeps writing finetuned_detections.csv; a loader run on the user's computer will create the BigQuery table afterwards (not written yet).
- Rationale: Keeps the Colab run simple and resumable, keeps draw_numbered_boxes.py working from the CSV, and uses the login that already has BigQuery access.
- Consequences: A small loader script (modelled on the `bigquery` stage of label_dataset.py) and a table name still need to be decided once the CSV exists.
- Files affected: none yet

## D-115: Fine-tuned detections loaded into BigQuery
- Date: 2026-12-09
- Status: Accepted
- Context: D-114 chose to load finetuned_detections.csv into BigQuery from the user's computer. The run on Colab (L4) covered all 5,631 val and test images in 43 minutes.
- Options considered: one row per image with a repeated `boxes` record (same layout as `pseudo_labels`); one row per box.
- Decision: Table youtube_thumbnails.finetuned_detections, one row per val and test image with `boxes` as a repeated record (label, category_id, score, x, y, width, height, area), loaded with load_finetuned_detections.py. 5,631 rows, 52,027 boxes. 6 images with no detections have an empty `boxes` list and null width and height. Label names and category ids come from coco/train.json.
- Rationale: Same layout as pseudo_labels so the two tables join on video_id.
- Consequences: finetuned_detections.csv stays in labeled_dataset/ (the agent-check scripts read it). The table refuses to be overwritten unless --replace is passed. Mean 9.2 boxes per image vs about 7.7 in train; not yet judged for quality (agent check pending).
- Files affected: experiments/object_detection/load_finetuned_detections.py, experiments/object_detection/labeled_dataset/finetuned_detections.csv, decisions.md

## D-116: Number tags in the annotated images no longer overlap
- Date: 2026-12-09
- Status: Accepted
- Context: The 20-image pilot (D-112) showed that in crowded images the number tags covered each other (up to 31 boxes in one image), so the agents could not find some boxes and guessed their verdicts, which would inflate precision on exactly the busiest images.
- Options considered: leave the tags at the box's top-left corner and tell the agents to expect hidden ones; place each tag in a free spot.
- Decision: draw_numbered_boxes.py now places every tag ("n label score") in a free spot at a box corner or along its edges, highest score first; if none is free, the tag is shortened to just the number (the batch file lists each box's label and score as text), and as a last resort the least overlapping spot is used. All 5,631 images were redrawn; 19 still have overlapping tags. The batches were remade with the same seed, so batch contents and box numbers are unchanged.
- Rationale: Every box should be findable so the verdicts are not guesses.
- Consequences: The two pilot verdict files (batches 1 and 2) were judged on the old, overlapping images and should be redone. The other rule gaps the pilot agents reported (duplicates, crowd members as missed, cartoon characters, oversized boxes) are not fixed yet.
- Files affected: experiments/object_detection/draw_numbered_boxes.py (agent_check/ is generated)

## D-117: Rules for the four gaps the pilot agents found
- Date: 2026-12-09
- Status: Accepted
- Context: The 20-image pilot (D-112) left four rules unclear, and the agents guessed differently.
- Options considered: duplicates with both labels wrong (one right_object_wrong_label and the other ignored, vs both wrong); people inside a `crowd of people` box (each a missed `person` vs covered by the crowd box); cartoon characters and creatures (accept a specific or a generic label vs only the specific one); boxes much larger than their object (right if it contains the object vs wrong object when the object is under about a fifth of the box).
- Decision: (1) Two boxes on one object with both labels wrong: one counts as right_object_wrong_label, the other is ignored. (2) People inside a `crowd of people` box are not counted as missed; the crowd box covers them like `hand`, `head` and `overlayed text` cover their parts. (3) Cartoon characters, creatures and animals: a box is right if its label is a specific label that fits or a generic one that reasonably fits (`person` or `head` on a humanoid character); wrong only if neither fits. (4) A box that contains the object is right however loose it is.
- Rationale: The user's calls. They keep the rules consistent across about 560 agents and follow D-112's choice not to judge box tightness.
- Consequences: agent_check_prompt.md is updated. Recall can read higher because crowd members are not counted. Oversized boxes count as correct, so precision does not reflect box quality. Still unwritten: whether a missed `head` also covers its hair (the prompt exempts hair inside a head box but not a person with no head box). The pilot verdicts from batches 1 and 2 predate these rules and the new tags (D-116) and should be redone.
- Files affected: experiments/object_detection/agent_check_prompt.md, decisions.md

## D-118: Load the agent-check verdicts into BigQuery after the full run
- Date: 2026-12-09
- Status: Accepted
- Context: D-112 planned CSV tables only (verdict_boxes.csv, verdict_missed.csv) for the later regression. The user asked whether the verdicts go to BigQuery.
- Options considered: CSV only; also load the flattened verdicts into BigQuery next to finetuned_detections.
- Decision: After the full agent check (workflow wf_04495ab2-cbb, batches 3 to 564; batches 1 and 2 from the pilot) is done and any bad batches are rerun, flatten the verdicts and load them into BigQuery from the user's computer, as in D-114/D-115. Table layout and names are not decided yet.
- Rationale: The user's call; keeps the verdicts joinable with finetuned_detections.
- Consequences: A loader script and table names are still to be written, once the run is finished. The CSVs stay the source for the aggregation.
- Files affected: none yet

## D-119: Layout of the verdict tables and the automated finish of the agent check
- Date: 2026-12-09
- Status: Accepted
- Context: D-118 left the table layout open, and the user will be asleep when the full agent check (workflow wf_04495ab2-cbb) finishes, so the steps after it must run without them.
- Options considered: two flat tables (one row per box, one per missed object); one nested table per image; adding `box_id` to finetuned_detections so verdicts join to it exactly (rejected: it means redoing a filled table).
- Decision: Two flat tables, `youtube_thumbnails.finetuned_verdict_boxes` (video_id, file_name, split, batch, box_id, label, score, x1, y1, x2, y2, verdict, correct_label) and `youtube_thumbnails.finetuned_verdict_missed` (video_id, file_name, split, batch, label), loaded by load_verdicts.py. They repeat the box's label, score and position because finetuned_detections has no box_id to join on. Automated finish, approved by the user: when the workflow ends, run flatten_verdicts.py; rerun the bad batches through the workflow (args.batches), at most 2 rounds; if more than 2% of the 562 batches are still bad, stop without loading and leave a note; otherwise run aggregate_verdicts.py and load_verdicts.py. The loader refuses to overwrite existing tables. Nothing is committed or pushed automatically.
- Rationale: Flat tables mirror the CSVs and are simpler to query; the user will not be available to approve each step.
- Consequences: Verdicts and detections join on video_id plus label and box position. A failed load can be retried with --replace, which touches only these two tables.
- Files affected: experiments/object_detection/load_verdicts.py

## D-120: Regression of views on objects, faces, emotion and overlay text
- Date: 2026-12-09
- Status: Accepted
- Context: D-112 planned a regression on the fine-tuned detections. Nathan's val/test detections (D-115) are in; the agent-check verdicts are not yet.
- Options considered: val/test fine-tuned detections only vs adding the train pseudo-labels; wait for the verdicts vs run now; per-feature OLS vs joint or predictive models.
- Decision: Val/test only (3,804 images with an eligible D-104 lift, 47 channels). Run now on raw detections at score cutoffs 0.25, 0.35 and 0.5, and rerun on verified boxes when the verdicts land. One feature at a time, lift and feature demeaned within channel, SEs clustered by channel, BH FDR across features (D-104 setup). Features: presence of each label in at least 50 images, box counts, area of main labels, Nick's faces (is_real == 1) and emotion of the largest face, and OCR text features.
- Rationale: The user's calls; the D-104 setup keeps results comparable to the entropy experiment.
- Consequences: Only `car` survives FDR (−24% views, q = 0.04 at score ≥ 0.25; not FDR-significant at 0.35 or 0.5). Faces, emotion and text show nothing. See experiments/object_regression/REPORT.md. The branch merges main to get Nick's emotion files.
- Files affected: experiments/object_regression/, .gitignore

## D-121: Overlay text read with DINO boxes + Florence-2 OCR on the val/test images
- Date: 2026-12-09
- Status: Accepted
- Context: The user wanted text features: use DINO to find the overlay text, then OCR it.
- Options considered: rerun DINO for text vs reuse the fine-tuned detector's `overlayed text` boxes.
- Decision: Reuse the 6,701 `overlayed text` boxes from finetuned_detections.csv and read them with read_overlay_text.py (Florence-2 base, 3 beams) on the local GPU. Images are found by video id because local channel folder names differ from the manifest (e.g. TheActionLab vs The Action Lab); 26 boxes had no local image. Boxes with OCR confidence < 0.5 and number-run hallucinations on rulers ("1/2/3/.../130") are dropped.
- Rationale: The fine-tuned detector already finds the text boxes; no second detection run needed.
- Consequences: 6,675 boxes read in 9 minutes on an RTX 5070 Ti; 3,425 of 4,628 images have readable text. Outputs in experiments/object_regression/data/ocr/.
- Files affected: experiments/object_regression/prep_ocr_input.py, experiments/text_reading/

## D-122: Component-level check by out-of-sample prediction, and Eric's slides 10-12
- Date: 2026-12-09
- Status: Accepted
- Context: The per-feature tests (D-120) leave open whether the components as a whole predict views. A within-channel permutation test answered it, but on the slides "beats 66% of scrambles" did not explain itself to the user.
- Options considered: permutation test (lift shuffled within channel, share of shuffled R² beaten); out-of-sample prediction against a channel-only baseline.
- Decision: regress.py runs both for score ≥ 0.25 and writes results/components_s25.csv. The slides lead with prediction: 5-fold cross-validation over videos; the baseline guesses a video's channel mean lift, the model adds the component's within-channel OLS prediction; reported as the typical miss (10 ** mean absolute error, a factor on views) and the share of videos put on the right side of the channel baseline. The permutation result stays in REPORT.md and the speaker notes.
- Rationale: "Off by ×1.70 without the thumbnail, ×1.72 with it" and "right 48% of the time, a coin flip gets 50%" need no statistics to read.
- Consequences: Baseline ×1.70; objects, faces, text ×1.71; all 64 features ×1.72; right side 47-50%. Permutation: real fit beats 66% (objects), 11% (faces), <1% (text), 22% (all) of 2,000 shuffles. Deck slides 10-12 (method, components, car) are in "What makes a YouTube thumbnail work_.pptx".
- Files affected: experiments/object_regression/regress.py, experiments/object_regression/results/components_s25.csv, experiments/object_regression/REPORT.md, experiments/object_regression/results_plots.ipynb, What makes a YouTube thumbnail work_.pptx

## D-123: Stop the full agent check at 533 of 564 batches and load what exists
- Date: 2026-12-09
- Status: Accepted
- Context: The user hit their usage limit while the full agent-check workflow (wf_04495ab2-cbb) ran and then told it to stop. 533 of 564 batches had verdict files; 31 (all unjudged, none malformed) were missing.
- Options considered: resume and finish the 31 batches; stop and use the current results.
- Decision: Stop. Flatten and aggregate the 533 batches and load them into BigQuery as `youtube_thumbnails.finetuned_verdict_boxes` (49,177 rows, including 2,579 duplicates marked `ignored`) and `finetuned_verdict_missed` (5,011 rows). Commit the verdict JSON files and the summary CSVs, not agent_check/annotated/ (1.3 GB, regenerable with draw_numbered_boxes.py) or agent_check/batches/ (regenerable, local absolute paths).
- Rationale: The user's call; the results cover 5,324 of 5,631 images (94.5%).
- Consequences: Precision 0.809 and recall 0.883 on 46,598 boxes (non-ignored) over 5,324 images (test 0.803/0.881, val 0.816/0.885). Recall is an upper bound (only objects the agents noticed). The two tables lack the 307 images of the missing batches; to finish, rerun the workflow (it resumes from cache) and load again with `load_verdicts.py --replace`.
- Files affected: experiments/object_detection/agent_check/ (verdicts, CSVs), decisions.md

## D-124: Do not commit the agents' per-batch verdict JSON files
- Date: 2026-12-09
- Status: Accepted
- Context: Commit 5452672 (PR 24) included agent_check/verdicts/ (533 batch JSON files, 5.5 MB) next to the flattened CSVs.
- Options considered: keep committing the JSON files; commit only the flattened CSVs and summaries.
- Decision: The per-batch verdict JSON files are not committed. verdict_boxes.csv, verdict_missed.csv, the summary CSVs and the BigQuery tables hold the same information.
- Rationale: The user's call; the JSON files add 564 files to the repo and nothing the CSVs lack.
- Consequences: Future commits of the agent-check results leave agent_check/verdicts/ out. The 533 files already merged to main with PR 24 stay tracked there (removing them would be a 541-file commit the user did not want, so it was not done); changes to them, and the 31 newer files, are not committed. The folder stays on disk, so flatten_verdicts.py keeps working.
- Files affected: none yet

## D-125: Agent check finished; verdict tables reloaded with all 564 batches
- Date: 2026-12-09
- Status: Accepted
- Context: After D-123 (stopped at 533 of 564 batches) the user asked to finish the last batches. The workflow was resumed from cache and judged the remaining 31; all 564 verdict files flattened with 0 bad batches.
- Options considered: keep the 533-batch tables; reload with the final results.
- Decision: Reload finetuned_verdict_boxes (52,027 rows: every detected box, including 2,716 duplicates marked `ignored`) and finetuned_verdict_missed (5,270 rows) with `load_verdicts.py --replace`. Final result over 5,625 images and 49,311 non-ignored boxes: precision 0.810, recall 0.883 (test 0.803/0.882, val 0.816/0.885). Following D-124, no verdict JSON files are committed any more (those already on main stay); the flattened and summary CSVs are committed.
- Rationale: The tables should hold the complete check; the user approved the reload and the removal.
- Consequences: Supersedes the partial numbers in D-123 (0.809/0.883 on 533 batches). Recall is an upper bound (only objects the agents noticed). The 6 images with no detections have no box rows.
- Files affected: experiments/object_detection/agent_check/ CSVs, decisions.md
