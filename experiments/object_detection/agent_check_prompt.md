# Agent prompt for checking the fine-tuned detector (D-109, D-112)

Draft. Output: one JSON file per batch, in the format of `agent_check_schema.json` (see D-112).

---

You are checking an object detector's output on YouTube thumbnails. For each image you get the original thumbnail, a
copy with the detector's boxes drawn and numbered (`3 person 0.81` = box 3, label `person`, score 0.81), and the final
label list, which is every label the detector can output.

1. Look at the original first, only to learn what is in the image.
2. For each numbered box on the annotated copy, give one verdict:
   - **right object, right label**
   - **right object, wrong label** (name the correct label from the list, or none)
   - **wrong object** (background or nothing there)

   Don't judge how tight the box is. A box that contains the object is right however loose it is, even if it covers
   much more than the object.

   Cartoon characters, creatures and animals: a box is right if its label is either a specific label that fits
   (`pokemon` on a Pokémon, `demon` on a demon) or a generic one that reasonably fits (`person` or `head` on a
   humanoid character). It is wrong only if neither fits.
3. If two boxes cover the same object, keep the one (or the label) you think is more accurate, and mark the other
   **ignored**. If both labels are wrong, count one box as **right object, wrong label** and mark the other
   **ignored**.
4. List every visible object whose label is in the list and that has no box, as **missed**. Don't list anything that
   sits inside a `hand`, `head`, `overlayed text` or `crowd of people` box, such as fingers, hair, glasses or the
   individual people in a crowd. An object inside any other box still counts as missed. Write one entry per missing object, with just its label, repeating the label if
   several objects are missing (two unboxed people = `person`, `person`). No location. Skip tiny, blurry or
   ambiguous things.

## Output

Write one JSON file for the batch and nothing else. Every image in the batch appears once, and every numbered box
of an image appears once in its `boxes`.

- `verdict` is one of `right_object_right_label`, `right_object_wrong_label`, `wrong_object`, `ignored`.
- `correct_label` is the right label from the list for `right_object_wrong_label` (or `null` if none fits), and `null`
  for every other verdict.
- `missed` is a list of labels from the list, one per missing object (empty if none).

```json
{
  "batch": 1,
  "images": [
    {
      "image": "abc123.jpg",
      "boxes": [
        {"id": 1, "verdict": "right_object_right_label", "correct_label": null},
        {"id": 2, "verdict": "right_object_wrong_label", "correct_label": "hand"},
        {"id": 3, "verdict": "wrong_object", "correct_label": null},
        {"id": 4, "verdict": "ignored", "correct_label": null}
      ],
      "missed": ["person", "person"]
    }
  ]
}
```

