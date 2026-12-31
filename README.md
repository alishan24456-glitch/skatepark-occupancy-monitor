# Skatepark Occupancy Monitor

Skatepark usage analytics from one fixed camera: people tracked
in bowl wall and flat-bottom zones, per-zone count and busy
time, and ZONE CROWDED / PARK NEAR-CAPACITY flags. This is
park-usage analytics — visible riders only; tricks and falls
are not judged. Built by Abdul Hanan.

## What it does

- **Detection:** YOLOv8n via OpenCV DNN (`yolov8n.onnx` shipped in
  this package, no torch/ultralytics at run time), every 3rd frame,
  COCO person class, confidence threshold `--conf` (default 0.25).
  Detection runs tiled 2×2 (four overlapping 768×432 tiles upscaled
  to 1280×720) so riders further across the park are still found.
  Tile duplicates are de-duplicated by IoU/centre distance, plus
  partial-box rules (a torso or legs/shadow box whose centre sits
  inside the full-body box, or split boxes sharing most of their
  x-range, are dropped).
- **Zones:** LEFT WALL, CENTRE FLAT and RIGHT WALL of the bowl, as
  polygons in the 1280×720 working frame, fitted to the demo
  footage. Redraw `ZONES` for your own park/camera. A tracked
  person belongs to the zone containing the centre of their box;
  people outside all zones (e.g. above the coping) are shown but
  do not count as riders in a zone.
- **Per-zone count, peak, busy time** (seconds with at least one
  rider in the zone), utilisation and person-seconds; total
  riders = sum of zones.
- **ZONE CROWDED** when any one zone holds ≥ `--crowded-count`
  riders (default 3) sustained for `--flag-seconds` (default 3 s).
  **PARK NEAR-CAPACITY** when the total holds ≥ `--capacity`
  riders (default 8) for the same period. A brief detection
  flicker (≤ 1.5 s below threshold) does not reset a flag streak.
- **Re-identification (stable Person IDs):** each person gets an
  appearance signature — HSV colour histograms plus brightness and
  mean colour of the head/hair, torso/clothes and legs bands of
  their box — kept in a gallery for the whole run. A rider who
  leaves the frame or whose track fragments is matched back to
  their original Person ID on re-entry instead of being counted
  again as a new person. The board shows **UNIQUE PEOPLE**
  (confirmed distinct identities) separately from track segments.
  A brand-new identity must be seen repeatedly within a short
  window before it counts, so a brief false box (e.g. a rider's
  shadow) never becomes a "person".
- Live board, timestamped event log, end-of-run summary.

## Honest limits

- **Visible riders only:** a rider behind the coping, occluded by
  another rider, or outside the frame is not counted, and a
  person standing in a zone without a board counts the same as a
  rider. Tricks, falls and skill are not judged at all.
- **Unique people are counted by appearance re-identification,**
  not by track segments. This is clothes/hair colour matching,
  not face recognition: two people in very similar clothes can
  be merged into one identity, and a big lighting change can
  split one person into two. Track segments are still reported
  separately for honesty.
- Zone assignment is by box centre in image space; a rider near
  a zone border can flip zones on paper, and if the camera moves
  the fixed zones no longer sit on the bowl. When a rider is up
  on the coping their box can shrink to legs/shadow; such brief
  false boxes stay tentative and are not counted or shown.
- The de-duplication that removes partial boxes can also merge
  two real riders standing directly in line with each other.

## Demo (real footage, honest note)

Real-mode run on fresh free-licence Mixkit footage ("Boy and
girl practicing skateboarding together", Mixkit 1372,
https://mixkit.co/free-stock-video/boy-and-girl-practicing-skateboarding-together-1372/
— fixed camera inside a graffiti bowl, two riders carving in
and out of frame, slow motion; the 10 s clip is looped twice to
30 s, tracks reset at each wrap and logged). Honest framing:
the clip shows one bowl only — no separate street/ramp section
is in frame — so the zones are the bowl's left wall, centre
flat and right wall, named for what is actually visible.

Results: 900 frames, 300 detection rounds, 276 person
detections, 9 track segments, **unique people 2** by
re-identification (Person 1 and Person 2 keep their IDs across
re-entries and across both loop wraps; 4 re-entries recognised),
**peak riders 2** (the true number visible). LEFT WALL: peak 1,
busy 7.3 s, utilisation 24.4%, 7.3 person-seconds. CENTRE FLAT:
peak 2, busy 6.3 s, utilisation 21.1%, 9.9 person-seconds.
RIGHT WALL: peak 1, busy 8.5 s, utilisation 28.4%, 8.5
person-seconds. Busy time is low because the bowl sits empty
for the first ~2 s and last ~1 s of each 10 s loop. **No flags
fired on the real footage**
— with only 2 riders, neither ZONE CROWDED (≥ 3 in one zone)
nor PARK NEAR-CAPACITY (≥ 8 total) is honestly reachable.

Simulation (`--simulate`, rendered bowl with the same zones,
same pipeline, judged from rendered pixels only — internal
logic check, never the demo): 930 frames, 310 rounds, 8 figures
(3 left wall + 3 centre flat + 2 right wall) read exactly,
8 track segments, unique people 8, all zones busy 30.8 s /
99.7% utilisation,
**ZONE CROWDED fired for LEFT WALL and CENTRE FLAT and
PARK NEAR-CAPACITY fired**, each once at 3.0 s.

## Run it (Windows CMD)

```
pip install -r requirements.txt
python skatepark_occupancy_monitor.py --source pick
python skatepark_occupancy_monitor.py
python skatepark_occupancy_monitor.py --source 0
python skatepark_occupancy_monitor.py --source park.mp4 --loop --out demo.mp4
python skatepark_occupancy_monitor.py --simulate --duration 31 --out sim.mp4
```

No arguments (or `--source pick`) opens a file picker. Press Q to quit.
Outputs: the video plus `<name>_events.log` and `<name>_summary.txt`.
