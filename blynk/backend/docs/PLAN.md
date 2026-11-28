SAM MO OR HIS AI AGENT MUST READ ME
read main readme.md

---



---


---


# Blink-swap burst photo pipeline

## Goal

Given a burst of group photos, produce one image where each person's face is
replaced by a hard-edged rectangular patch from a frame where they are
blinking. Comedy project: visible rectangle seams are fine and will get an
arty rotation treatment later.

## Decisions

- Blink only. "Looking away" is not used. If no blinking frame exists for a
  person, leave their face untouched (no-op).
- Paste the full face rectangle, not just the eye region. No feathering, no
  color correction, no Poisson blending.
- Base frame = the frame with the most blink-flagged faces.
- Same person matched across frames via face embeddings, not just position.
- When several blinking frames exist for a person, pick the one whose aligned
  face rectangle differs most from the base image underneath, to maximise
  visual contrast.
- Backend only. No client changes.

## API and code layout

- Add `POST /fixFaces` in `backend/main.py`. Multipart field `images`, same as
  `/processImages`; returns PNG. Leave `/processImages` (pixel averaging)
  untouched.
- Split logic into modules: `detection.py`, `identity.py`, `blending.py`, plus
  one orchestration function. Keep the FastAPI route thin.
- Dependencies to add: `mediapipe`, `opencv-python-headless`, `pytest` (dev).
- Load `FaceLandmarker` and `FaceRecognizer` once at app startup (lifespan).
  Bundle the `.task` model files at build time; no runtime download. Guard
  inference objects with a lock or create per-request instances.

## Pipeline

1. Decode uploads with Pillow `ImageOps.exif_transpose`, convert to RGB
   `uint8`, normalise all frames to a common canvas from the first image.
   Run detection on downscaled copies (~1280-1920px) and scale landmarks back
   to full resolution. Do not make float32 copies of whole images.
2. `FaceLandmarker` with blendshapes and facial transformation matrix enabled
   gives boxes, landmarks and `eyeBlinkLeft` / `eyeBlinkRight`. Blink flag:
   `max(eyeBlinkLeft, eyeBlinkRight) > 0.5`. `FaceRecognizer` gives one
   embedding per face; associate embeddings with landmarks by box IoU.
3. Cluster identities across all frames: assign each detection to the nearest
   cluster centroid when cosine similarity >= 0.4, at most one detection per
   person per frame, position as tie-break. Update centroids with a running
   mean so blinking or turned heads do not break identity.
4. Choose the base frame: argmax count of blink-flagged faces; tie-break by
   sum of blink scores, then face count.
5. For each person in the base frame, collect same-cluster detections in the
   other frames that have the blink flag set. Empty list -> no-op. Otherwise
   compute the alignment for each candidate (step 6) and pick the candidate
   maximising mean per-pixel RGB difference between the aligned donor
   rectangle and the base pixels it will cover.
6. Rectangle = landmark-derived face bounding box padded ~15%. Align donor to
   base with `cv2.estimateAffinePartial2D` on stable landmarks (eye corners
   and nose tip; exclude eyelids, iris and mouth), then `cv2.warpAffine` the
   donor patch into the base canvas using a hard polygon mask. No feather and
   no colour matching. A later art-style rotation is simply another angle
   composed into this transform. Where pasted rectangles overlap, the later
   paste wins.
7. Encode the result as PNG and return it.

## Defaults

No sample bursts were provided, so thresholds are provisional: blink 0.5,
embedding cosine 0.4, detection confidence 0.5, rectangle padding 15%,
detection scale 1280-1920px. Tune by eye once real bursts exist.

## Tests and verification

- Unit tests: blink flag, identity clustering, contrast metric, affine warp
  and hard mask.
- Smoke test script in the style of `try_average.py`: POST real burst images
  to `/fixFaces` and write the PNG for visual inspection.
- Final check is visual: each blink patch should land on the right person and
  rectangles should be visibly hard-edged.

## Out of scope

Client UI, CORS/proxy, look-away selection, eye-only patches, soft blending,
art-style rotation, threshold calibration against real photos.
