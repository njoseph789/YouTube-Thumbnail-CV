"""Grounding DINO text prompts for the labeled thumbnail subset.

Keywords were compiled by reviewing all images in images/labeled_subset.
Grounding DINO truncates prompts at ~256 tokens, so keywords are split into
category prompts that should be run separately and the detections merged.

Objects only: faces and overlaid text are handled elsewhere by teammates, so
face/text keywords are intentionally excluded.

Each prompt is a lowercase string of noun phrases separated by " . ".
"""

# Suggested starting thresholds (overlay graphics may need lower values).
BOX_THRESHOLD = 0.30
TEXT_THRESHOLD = 0.25

KEYWORDS = {
    "people": [
        "person", "man", "woman", "boy", "child", "head", "hand",
        "finger", "hair", "beard",
        "crowd of people", "basketball player", "astronaut",
    ],
    "accessories": [
        "headphones", "glasses", "baseball cap", "helmet", "face mask",
        "microphone", "hard hat", "welding mask", "ear protection", "headband",
    ],
    "cartoon_characters": [
        "cartoon character", "anime character", "emoji",
    ],
    "sports": [
        "basketball", "basketball jersey", "basketball court", "scoreboard",
        "team logo", "jersey",
    ],
    "food": [
        "pizza", "chicken nuggets", "oreo cookies", "sandwich", "burger",
        "plate of food", "bowl", "cotton candy", "candy", "powder",
        "petri dish",
    ],
    "tools_electronics": [
        "knife", "pencil", "ruler", "chain", "padlock", "metal box",
        "circuit board", "wires", "magnet", "speaker", "camera", "lens",
        "phone", "smartphone", "video game console", "game case", "clamp",
        "bead chain", "CNC machine", "robot", "exoskeleton",
        "3D printed part", "power tool", "machine arm", "heater",
        "light bulb", "alarm clock", "kettle", "milk bottle", "jars", "shelf",
        "glass display cabinet", "workbench", "pegboard", "toolbox",
    ],
    "vehicles_structures": [
        "car", "truck", "pickup truck", "motorcycle", "jet engine",
        "race track", "bridge", "reservoir", "river", "mountain", "ruins",
        "tree", "building", "tower", "lake", "fence",
    ],
    "weapons_effects": [
        "gun", "rifle", "sword", "boxing gloves", "armor suit",
        "iron man suit", "mandalorian helmet", "lightning", "fire", "flames",
        "smoke", "explosion", "sparks", "steam", "ice cube",
        "magnifying glass", "green slime", "paint splatter", "confetti",
        "money", "dollar bills", "briefcase of cash",
    ],
    "games_characters": [
        "pokemon", "squirtle", "gyarados", "dragon ball character", "goku",
        "action figure", "toy figures", "video game screenshot", "pixel art",
        "drawn monster", "demon", "crown", "trash can", "garbage bag",
        "umbrella", "stool",
    ],
    "logos": [
        "google logo", "epic games logo", "youtube logo", "postmates logo",
        "doordash logo", "ubereats logo", "channel logo", "nintendo switch",
        "playstation logo",
    ],
    "overlays": [
        "arrow", "red arrow", "circle", "red circle", "question mark",
        "exclamation mark", "thumbs up icon", "thumbs down icon",
        "speech bubble", "dollar sign", "sticker", "border outline",
    ],
}


def make_prompt(keywords):
    """Join keywords into a Grounding DINO prompt: 'a . b . c .'"""
    return " . ".join(k.lower() for k in keywords) + " ."


PROMPTS = {name: make_prompt(kws) for name, kws in KEYWORDS.items()}

# ---------------------------------------------------------------------------
# Trials
# ---------------------------------------------------------------------------
# Trial 1 = every keyword above, for every model (results/trial_1_all_labels).
# Trial 2 = the same keywords minus the labels the EDA (eda_base_owlv2.ipynb and
# eda_overlap_examples.ipynb) found redundant or unreliable (results/trial_2_pruned_labels).
# KEYWORDS / PROMPTS above stay the trial 1 lists; use keywords_for / prompts_for to
# get the list a given model searches for in a given trial.
# Trial 3 = trial 2 detections with contained (inner) boxes dropped, see drop_inner_boxes.py
# (results/trial_3_no_inner_boxes). Same keywords as trial 2; no model rerun.
# Trial 4 = same, but only boxes inside a `hand` or `head` box are dropped (results/trial_4_inner_of_hand_head).
# Trial 5 = trial 4 plus: boxes inside an `epic games logo` box are dropped too, and the logo takes
# precedence even when the inner box is almost the same size (results/trial_5_epic_games_logo).
# Trial 6 = trial 5 plus more labels dropped (results/trial_6_more_labels_dropped).
# Trial 7 = trial 6 plus `plate of food` dropped, and base boxes relabelled for training: woman/boy ->
# person, epic games logo/ubereats logo -> overlayed text (results/trial_7_relabeled_for_training).
# Trial 8 = Grounding DINO base searching only for `epic games logo` and `ubereats logo` (one prompt),
# raw detections, no box filtering (results/trial_8_logos_only).
LOGOS_ONLY = {"logos": ["epic games logo", "ubereats logo"]}
TRIALS = {1: "trial_1_all_labels", 2: "trial_2_pruned_labels", 3: "trial_3_no_inner_boxes",
          4: "trial_4_inner_of_hand_head",
          5: "trial_5_epic_games_logo",
          6: "trial_6_more_labels_dropped",
          7: "trial_7_relabeled_for_training",
          8: "trial_8_logos_only"}

_REMOVED_BOTH = ["basketball player", "emoji", "action figure", "astronaut"]
REMOVED_TRIAL2 = {
    "tiny": [],  # not rerun in trial 2
    "base": _REMOVED_BOTH + ["gyarados", "man"],
    "owlv2": _REMOVED_BOTH + [
        "channel logo", "youtube logo", "google logo", "postmates logo", "sticker",
        "ubereats logo",
        "man", "woman", "boy", "child",
        "epic games logo", "team logo", "doordash logo", "pixel art", "dollar sign", "demon",
        "drawn monster", "goku", "dragon ball character", "pokemon",
        "ear protection", "headphones", "phone", "smartphone", "camera", "lens",
        "jersey", "question mark",
        "video game screenshot", "money", "armor suit", "iron man suit",
    ],
}


def keywords_for(model, trial=2):
    """Category -> keyword list that `model` searches for in `trial` (empty categories dropped)."""
    if trial == 1:
        return {c: list(k) for c, k in KEYWORDS.items()}
    if trial == 8:
        return {c: list(k) for c, k in LOGOS_ONLY.items()}
    removed = set(REMOVED_TRIAL2[model])
    kept = {c: [k for k in kws if k not in removed] for c, kws in KEYWORDS.items()}
    return {c: k for c, k in kept.items() if k}


def prompts_for(model, trial=2):
    return {c: make_prompt(k) for c, k in keywords_for(model, trial).items()}

if __name__ == "__main__":
    for name, prompt in PROMPTS.items():
        print(f"[{name}] ({len(KEYWORDS[name])} keywords)\n{prompt}\n")
