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
