#!/usr/bin/env python3
"""
Skatepark Occupancy Monitor -- skatepark usage analytics

Person tracking in bowl/ramp/flat zones at a skatepark:
per-zone rider count and busy time, total riders in view,
ZONE CROWDED and PARK NEAR-CAPACITY flags, a live board
and a timestamped event log, from one fixed camera. This
is park-usage analytics -- visible riders only; tricks
and falls are not judged.

What it does:
    * Detection -- YOLOv8n via OpenCV DNN (yolov8n.onnx
      shipped in this package, no torch/ultralytics at
      run time), every 3rd frame, COCO person class,
      confidence threshold --conf (default 0.25).
      Detection runs tiled 2x2 (four overlapping
      768x432 tiles upscaled to 1280x720) so riders
      further across the park are still found.
    * Zones -- LEFT WALL, CENTRE FLAT and RIGHT WALL
      of the bowl, as polygons in the 1280x720 working
      frame, fitted to the demo footage (a graffiti
      bowl shot from inside; no separate street/ramp
      section is in frame). Redraw ZONES for your own
      park/camera. A tracked person belongs to the
      zone containing the centre of their box; people
      outside all zones (e.g. above the coping) are
      shown but do not count as riders in a zone.
    * Per-zone count, peak, busy time (seconds with at
      least one rider in the zone), utilisation and
      person-seconds; total riders = sum of zones.
    * ZONE CROWDED flag when any one zone holds
      >= --crowded-count riders (default 3) sustained
      for --flag-seconds (default 3 s).
      PARK NEAR-CAPACITY when the total holds
      >= --capacity riders (default 8) for the same
      period. A brief detection flicker (<= 1.5 s
      below threshold) does not reset a flag streak.
    * Re-identification -- every person gets an
      appearance signature (HSV colour histograms of
      the head/hair, torso/clothes and legs bands of
      their box). Signatures are kept in a gallery for
      the whole run, so a rider who leaves the frame
      or whose track fragments and then re-enters is
      matched back to their original Person ID instead
      of being counted again as a new person. The
      board shows UNIQUE PEOPLE (confirmed distinct
      identities) separately from track segments.
    * Live board in the bottom strip, a timestamped
      event log and an end-of-run summary next to the
      output video.

Honest limits -- read before trusting a number:
    * Visible riders only: a rider behind the coping,
      occluded by another rider, or outside the frame
      is not counted, and a person standing in a zone
      without a board counts the same as a rider.
      Tricks, falls and skill are not judged at all.
    * Unique people are counted by appearance
      re-identification, not by track segments: a
      rider who leaves and re-enters keeps their
      original Person ID when their clothes/hair
      colours still match the gallery. This is colour
      matching, not face recognition -- two people in
      very similar clothes can be merged into one
      identity, and a big lighting change can split
      one person into two. A brand-new identity must
      be seen in several detection rounds before it
      counts as a confirmed unique person, so a brief
      false box does not inflate the unique count.
      Zone assignment is by box
      centre in image space, so a rider near a zone
      border can flip zones on paper, and if the
      camera moves the fixed zones no longer sit on
      the bowl. Small, distant or occluded people
      are missed.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (rendered skatepark with the
                same zones, fed through the SAME
                tracking / zone logic via a colour-blob
                detection source on the rendered pixels;
                it never reads ground truth. Internal
                logic check only, never a demo.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python skatepark_occupancy_monitor.py --source pick
    python skatepark_occupancy_monitor.py
    python skatepark_occupancy_monitor.py --source 0
    python skatepark_occupancy_monitor.py --source clip.mp4 --loop --out demo.mp4
    python skatepark_occupancy_monitor.py --simulate --duration 31 --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_W, CANVAS_H = VIDEO_W, VIDEO_H + STRIP_H
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "yolov8n.onnx")
PERSON = 0
# (name, polygon, label position, kind)
# Fitted to the demo footage: fixed camera inside a
# graffiti bowl; left wall, flat bottom centre, right
# wall. Tops follow the coping line (sky excluded).
ZONES = [
    ("LEFT WALL", [(0, 210), (430, 250), (430, 720),
                   (0, 720)], (30, 300), "wall"),
    ("CENTRE FLAT", [(430, 250), (850, 250), (850, 720),
                     (430, 720)], (470, 300), "flat"),
    ("RIGHT WALL", [(850, 250), (1280, 200), (1280, 720),
                    (850, 720)], (890, 300), "wall"),
]
ZONE_COLOURS = [(0, 220, 120), (0, 200, 255), (255, 160, 0)]
TRACK_COLOURS = [(255, 0, 255), (0, 255, 255), (0, 255, 0),
                 (255, 128, 0), (128, 0, 255), (0, 128, 255),
                 (255, 255, 0), (255, 0, 128)]


def zone_of(point):
    for i, (_n, poly, _p, _k) in enumerate(ZONES):
        if cv2.pointPolygonTest(
                np.array(poly, np.float32),
                (float(point[0]), float(point[1])),
                False) >= 0:
            return i
    return None


# --- Appearance re-identification ---------------------
# A person's signature is the HSV colour histogram of
# three horizontal bands of their box -- head/hair,
# torso/clothes, legs -- taken from the inner part of
# the box so background graffiti does not dominate.
# Signatures live in a gallery for the whole run: when
# a detection cannot be matched to a live track, it is
# compared with every remembered identity and revives
# the original Person ID if the colours match well
# enough. Person 1 stays Person 1 on re-entry.
REID_THRESHOLD = 0.42      # min histogram similarity
CONFIRM_ROUNDS = 3         # sightings before a new
                           # identity counts as unique


def appearance(frame, box):
    """HSV band histograms for one person box, or
    None if the crop is too small to judge."""
    if frame is None:
        return None
    x, y, w, h = box
    x0 = int(max(0, x + 0.30 * w))
    x1 = int(min(WORK_W, x + 0.70 * w))
    y0 = int(max(0, y))
    y1 = int(min(WORK_H, y + h))
    if x1 - x0 < 8 or y1 - y0 < 24:
        return None
    crop = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    bands = [(0.00, 0.25, 1.0),    # head / hair
             (0.25, 0.62, 1.6),    # torso / clothes
             (0.62, 1.00, 1.2)]    # legs
    parts = []
    for lo, hi, weight in bands:
        a = int(lo * hsv.shape[0])
        b = max(a + 1, int(hi * hsv.shape[0]))
        band = hsv[a:b]
        # Hue/saturation histogram, saturation-weighted
        # so pale background wall counts for less than
        # coloured clothes; plus a brightness histogram
        # so light clothes vs dark clothes separate.
        sat_w = (band[:, :, 1].astype(np.float32) / 255.0
                 + 0.25)
        hist = cv2.calcHist([band], [0, 1], None,
                            [12, 6], [0, 180, 0, 256])
        # calcHist has no per-pixel weights in this
        # build path, so approximate by scaling bins
        # with mean saturation of the band.
        hist = hist.flatten().astype(np.float32)
        hist *= float(sat_w.mean())
        vhist = cv2.calcHist([band], [2], None, [8],
                             [0, 256])
        vhist = vhist.flatten().astype(np.float32)
        for hst in (hist, vhist):
            total = hst.sum()
            if total > 0:
                hst /= total
        parts.append(hist * weight)
        parts.append(vhist * weight * 0.9)
        # Mean colour of the band (clothes colour).
        mean = crop[a:b].reshape(-1, 3).mean(axis=0)
        parts.append((mean / 255.0).astype(np.float32)
                     * weight * 0.6)
    emb = np.concatenate(parts)
    norm = np.linalg.norm(emb)
    return emb / norm if norm > 0 else None


def appearance_similarity(a, b):
    """Cosine similarity of two signatures (0..1)."""
    if a is None or b is None:
        return 0.0
    return float(np.dot(a, b))


class YoloPeople:
    """YOLOv8n person detection through OpenCV DNN,
    tiled 2x2 so riders across the park are found."""

    def __init__(self, model=MODEL, conf=0.25):
        self.net = cv2.dnn.readNetFromONNX(model)
        self.conf = conf

    def _detect_frame(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     (0, 0, 0), swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()[0]
        scores = out[4 + PERSON]
        idx = np.where(scores > self.conf)[0]
        boxes, confs = [], []
        for j in idx:
            cx = out[0, j] / 640 * WORK_W
            cy = out[1, j] / 640 * WORK_H
            w = out[2, j] / 640 * WORK_W
            h = out[3, j] / 640 * WORK_H
            boxes.append([cx - w / 2, cy - h / 2, w, h])
            confs.append(float(scores[j]))
        dets = []
        if boxes:
            keep = cv2.dnn.NMSBoxes(boxes, confs,
                                    self.conf, 0.45)
            for k in np.array(keep).flatten():
                dets.append((tuple(boxes[k]), confs[k],
                             "person"))
        return dets

    def detect(self, frame):
        # Overlapping 768x432 tiles (not exact halves, so
        # a rider crossing a tile boundary is still whole
        # in at least one tile and partial boxes
        # de-duplicate against the full box by IoU).
        dets = []
        tw, th = 768, 432
        scale = tw / WORK_W
        for ty in (0, WORK_H - th):
            for tx in (0, WORK_W - tw):
                tile = cv2.resize(
                    frame[ty:ty + th, tx:tx + tw],
                    (WORK_W, WORK_H))
                for (x, y, w, h), conf, label in \
                        self._detect_frame(tile):
                    dets.append(((tx + x * scale,
                                  ty + y * scale,
                                  w * scale, h * scale),
                                 conf, label))
        # De-duplicate tile overlaps by centre distance,
        # keeping the most confident box.
        dets.sort(key=lambda d: -d[1])
        uniq = []
        for det in dets:
            x, y, w, h = det[0]
            cx, cy = x + w / 2, y + h / 2
            dup = False
            for u in uniq:
                ux, uy, uw, uh = u[0]
                ix = max(0.0, min(x + w, ux + uw) -
                         max(x, ux))
                iy = max(0.0, min(y + h, uy + uh) -
                         max(y, uy))
                inter = ix * iy
                union = w * h + uw * uh - inter
                ucx, ucy = ux + uw / 2, uy + uh / 2
                # Partial boxes (upper body, legs/shadow)
                # from a tile have their centre inside the
                # full-body box; drop those too.
                centre_inside = (
                    ux - 0.1 * uw <= cx <= ux + 1.1 * uw and
                    uy - 0.1 * uh <= cy <= uy + 1.1 * uh)
                # Split boxes on one rider (torso + legs)
                # share most of their x-range.
                x_overlap = ix / max(1.0, min(w, uw))
                y_gap = max(0.0, max(y, uy) -
                            min(y + h, uy + uh))
                split_box = x_overlap > 0.5 and \
                    y_gap < 0.5 * min(h, uh)
                if (union > 0 and inter / union > 0.30) or \
                        centre_inside or split_box or \
                        (cx - ucx) ** 2 + (cy - ucy) ** 2 <= 625:
                    dup = True
                    break
            if not dup:
                uniq.append(det)
        return uniq


def blob_detections(frame):
    """Simulation colour-blob source: magenta figures,
    judged from rendered pixels only."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (140, 120, 80), (160, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    dets = []
    for c in cnts:
        if cv2.contourArea(c) > 500:
            x, y, w, h = cv2.boundingRect(c)
            dets.append(((float(x), float(y), float(w),
                          float(h)), 1.0, "person"))
    return dets


class Track:
    def __init__(self, box, t, pid, emb=None):
        self.id = pid          # stable Person ID
        self.box = box
        self.centre = self._centre(box)
        self.vel = (0.0, 0.0)
        self.first = self.last = t
        self.missed = 0
        self.zone = zone_of(self.centre)
        self.emb = emb

    @staticmethod
    def _centre(box):
        x, y, w, h = box
        return (x + w / 2, y + h / 2)

    def update(self, box, t, dt, emb=None):
        if emb is not None:
            if self.emb is None:
                self.emb = emb
            else:
                merged = 0.85 * self.emb + 0.15 * emb
                norm = np.linalg.norm(merged)
                if norm > 0:
                    self.emb = merged / norm
        c = self._centre(box)
        if dt > 0:
            vx = (c[0] - self.centre[0]) / dt
            vy = (c[1] - self.centre[1]) / dt
            self.vel = (0.7 * self.vel[0] + 0.3 * vx,
                        0.7 * self.vel[1] + 0.3 * vy)
        self.box, self.centre = box, c
        self.last, self.missed = t, 0
        self.zone = zone_of(c)


class ZoneState:
    def __init__(self, name, kind):
        self.name, self.kind = name, kind
        self.now = self.peak = 0
        self.busy_seconds = 0.0
        self.person_seconds = 0.0


class Monitor:
    """Tracking + per-zone occupancy + flags."""

    def __init__(self, args):
        self.args = args
        self.zones = [ZoneState(n, k)
                      for n, _p, _pos, k in ZONES]
        self.tracks = []
        self.events = []
        self.rounds = self.detections = 0
        self.tracks_total = self.peak_people = 0
        self.people_now = 0
        self.riders = self.peak_riders = 0
        self.elapsed = 0.0
        self._last_t = None
        # Re-ID gallery: pid -> {"emb", "sightings",
        # "confirmed", "last_seen"}. Kept for the whole
        # run (including across loop wraps) so a person
        # who re-enters revives their original ID.
        self.gallery = {}
        self._next_pid = 1
        self.reid_revivals = 0
        self.reid_log = []
        # flag name -> [since, fired, count, active, last_true]
        self.flags = {}

    def reset_inflight(self, t):
        # Live tracks clear at a loop wrap, but the
        # re-ID gallery is KEPT: the same riders coming
        # round again must revive their original Person
        # IDs, not be counted as new people.
        self.events.append(
            (t, "tracks reset at loop wrap (zone totals "
                "and re-ID gallery kept)"))
        self.tracks = []
        for z in self.zones:
            z.now = 0

    @property
    def unique_people(self):
        return sum(1 for g in self.gallery.values()
                   if g["confirmed"])

    def _remember(self, pid, emb, t):
        g = self.gallery.get(pid)
        if g is None:
            self.gallery[pid] = {
                "emb": emb, "sightings": 1,
                "confirmed": False, "last_seen": t}
            return
        # Unconfirmed identities must be seen repeatedly
        # within a short window: a one-off false box
        # (e.g. a rider's shadow) seen once per loop
        # must never accumulate into a "person".
        if not g["confirmed"] and t - g["last_seen"] > 2.0:
            g["sightings"] = 1
            if emb is not None:
                g["emb"] = emb
            g["last_seen"] = t
            return
        g["sightings"] += 1
        g["last_seen"] = t
        if emb is not None:
            if g["emb"] is None:
                g["emb"] = emb
            else:
                merged = 0.9 * g["emb"] + 0.1 * emb
                norm = np.linalg.norm(merged)
                if norm > 0:
                    g["emb"] = merged / norm
        if g["sightings"] >= CONFIRM_ROUNDS:
            g["confirmed"] = True

    def _flag(self, name, condition, sustain, t, detail):
        # A brief detection flicker (<= 1.5 s below the
        # threshold) does not reset the sustain streak;
        # fast-moving riders drop in and out of detection
        # round to round.
        st = self.flags.setdefault(
            name, [None, False, 0, False, None])
        if condition:
            if st[0] is None:
                st[0], st[1] = t, False
            st[4] = t
            held = t - st[0]
            st[3] = held >= sustain
            if st[3] and not st[1]:
                st[1] = True
                st[2] += 1
                self.events.append(
                    (t, f"{name}: {detail} "
                        f"(sustained {held:.1f} s)"))
        elif st[0] is not None and st[4] is not None \
                and t - st[4] <= 1.5:
            st[3] = False
        else:
            st[0], st[1], st[3], st[4] = None, False, False, None

    def update(self, dets, t, frame=None):
        self.rounds += 1
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        self.elapsed = max(self.elapsed, t)
        self.detections += len(dets)
        embs = {id(det): appearance(frame, det[0])
                for det in dets}
        # 1) Match to live tracks: distance + appearance
        #    cost, so two riders crossing do not swap IDs
        #    just because they pass close to each other.
        pairs = []
        for tr in self.tracks:
            gap = min(t - tr.last, 1.0)
            px = tr.centre[0] + tr.vel[0] * gap
            py = tr.centre[1] + tr.vel[1] * gap
            for det in dets:
                c = Track._centre(det[0])
                d = math.hypot(c[0] - px, c[1] - py)
                sim = appearance_similarity(
                    tr.emb, embs[id(det)])
                # A long-dormant track may only resume
                # on a good appearance match (or right
                # where it vanished), so it cannot steal
                # the other rider's detection.
                if tr.missed > 5 and d >= 60.0 and \
                        sim < REID_THRESHOLD:
                    continue
                if d < 220.0 or (d < 420.0 and
                                 sim >= REID_THRESHOLD):
                    cost = d / 220.0 + 0.8 * (1.0 - sim)
                    pairs.append((cost, tr, det))
        pairs.sort(key=lambda p: p[0])
        matched_t, matched_d = set(), set()
        for _c, tr, det in pairs:
            if id(tr) in matched_t or id(det) in matched_d:
                continue
            matched_t.add(id(tr)); matched_d.add(id(det))
            tr.update(det[0], t, dt, embs[id(det)])
            self._remember(tr.id, embs[id(det)], t)
        for tr in self.tracks:
            if id(tr) not in matched_t:
                tr.missed += 1
        # 2) Unmatched detections: re-identify against
        #    the gallery BEFORE creating a new person.
        #    A returning rider revives their original ID;
        #    only a genuinely new appearance gets a new
        #    Person number.
        live_pids = {tr.id for tr in self.tracks
                     if tr.missed == 0}
        claimed = set()
        for det in dets:
            if id(det) in matched_d:
                continue
            emb = embs[id(det)]
            best_pid, best_sim = None, 0.0
            for pid, g in self.gallery.items():
                if pid in live_pids or pid in claimed:
                    continue
                sim = appearance_similarity(g["emb"], emb)
                if sim > best_sim:
                    best_pid, best_sim = pid, sim
            if best_pid is not None and \
                    best_sim >= REID_THRESHOLD:
                pid = best_pid
                if self.gallery[pid]["confirmed"]:
                    self.reid_revivals += 1
                    self.reid_log.append(
                        (t, pid, round(best_sim, 3)))
                    self.events.append(
                        (t, f"re-ID: Person {pid} "
                            f"recognised on re-entry "
                            f"(appearance match "
                            f"{best_sim:.2f}), not counted "
                            f"as a new person"))
            else:
                pid = self._next_pid
                self._next_pid += 1
            claimed.add(pid)
            # Drop any stale track carrying this ID so a
            # revived person never exists twice at once.
            self.tracks = [tr for tr in self.tracks
                           if tr.id != pid]
            self._remember(pid, emb, t)
            self.tracks.append(Track(det[0], t, pid, emb))
            self.tracks_total += 1
        # Keep dormant tracks for ~15 s of detection
        # rounds: a rider behind the coping or out of
        # frame briefly should resume the same track,
        # and the gallery handles longer absences.
        self.tracks = [tr for tr in self.tracks
                       if tr.missed <= 150]
        counts = [0] * len(self.zones)
        self.people_now = 0
        for tr in self.tracks:
            if tr.missed:
                continue
            if not self.gallery.get(tr.id, {}).get(
                    "confirmed"):
                continue    # tentative: not counted yet
            self.people_now += 1
            if tr.zone is not None:
                counts[tr.zone] += 1
        self.peak_people = max(self.peak_people,
                               self.people_now)
        for zone, count in zip(self.zones, counts):
            zone.now = count
            zone.peak = max(zone.peak, count)
            if count > 0:
                zone.busy_seconds += dt
                zone.person_seconds += count * dt
        self.riders = sum(counts)
        self.peak_riders = max(self.peak_riders, self.riders)
        for zone in self.zones:
            self._flag(
                f"ZONE CROWDED ({zone.name})",
                zone.now >= self.args.crowded_count,
                self.args.flag_seconds, t,
                f"{zone.now} riders in {zone.name}")
        self._flag(
            "PARK NEAR-CAPACITY",
            self.riders >= self.args.capacity,
            self.args.flag_seconds, t,
            f"{self.riders} riders in the park")

    def utilisation(self, zone):
        if self.elapsed <= 0:
            return 0.0
        return 100.0 * zone.busy_seconds / self.elapsed

    def active_flags(self):
        return [n for n, st in self.flags.items() if st[3]]


def _figure(img, x, y, h=150):
    cv2.ellipse(img, (int(x), int(y)), (32, h // 2), 0, 0,
                360, (255, 0, 255), -1)
    cv2.circle(img, (int(x), int(y - h // 2 - 18)), 19,
               (255, 0, 255), -1)


def render_sim(t):
    """Rendered skatepark bowl, same zones, judged from
    pixels only. 3 figures on the left wall, 3 on the
    centre flat and 2 on the right wall (8 total), so
    ZONE CROWDED and PARK NEAR-CAPACITY should both
    fire at the default thresholds."""
    img = np.full((WORK_H, WORK_W, 3), (200, 170, 120),
                  np.uint8)                      # sky
    # Bowl: curved wall + flat bottom.
    cv2.ellipse(img, (640, 190), (900, 560), 0, 0, 180,
                (170, 170, 170), -1)
    cv2.rectangle(img, (0, 560), (1280, 720),
                  (150, 150, 150), -1)           # flat bottom
    cv2.ellipse(img, (640, 190), (900, 560), 0, 0, 180,
                (90, 90, 90), 6)                 # coping line
    for (_n, poly, _pos, _k), col in zip(ZONES, ZONE_COLOURS):
        cv2.polylines(img, [np.array(poly, np.int32)], True,
                      col, 4)
    spots = [(100, 470), (230, 520), (360, 470),
                                                    # left wall
             (520, 480), (640, 540), (760, 480),    # centre flat
             (960, 480), (1120, 520)]               # right wall
    for k, (x, y) in enumerate(spots):
        _figure(img, x + 12 * math.sin(t * 0.9 + k * 1.7),
                y + 5 * math.cos(t * 0.7 + k), h=160)
    cv2.putText(img, "SIMULATION - internal logic check only",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2)
    return img


def draw_canvas(frame, mon, t):
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (28, 28, 28),
                     np.uint8)
    small = cv2.resize(frame, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    overlay = small.copy()
    for (_n, poly, _pos, _k), col in zip(ZONES, ZONE_COLOURS):
        pts = np.array([(int(x * sx), int(y * sy))
                        for x, y in poly], np.int32)
        cv2.fillPoly(overlay, [pts], col)
    small = cv2.addWeighted(overlay, 0.10, small, 0.90, 0)
    for (name, poly, pos, _k), col, zone in zip(
            ZONES, ZONE_COLOURS, mon.zones):
        pts = np.array([(int(x * sx), int(y * sy))
                        for x, y in poly], np.int32)
        cv2.polylines(small, [pts], True, col, 2)
        label = f"{name}: {zone.now}"
        lx, ly = int(pos[0] * sx), int(pos[1] * sy)
        lx = max(4, min(lx, VIDEO_W - 20 - len(label) * 11))
        ly = max(28, min(ly, VIDEO_H - 6))
        cv2.rectangle(small, (lx - 6, ly - 24),
                      (lx + 14 + len(label) * 11, ly + 4),
                      (20, 20, 20), -1)
        cv2.putText(small, label, (lx, ly - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    for tr in mon.tracks:
        if tr.missed > 3:
            continue
        if not mon.gallery.get(tr.id, {}).get(
                "confirmed"):
            continue    # tentative box: not shown
        x, y, w, h = tr.box
        col = TRACK_COLOURS[(tr.id - 1) % len(TRACK_COLOURS)]
        q1 = (int(x * sx), int(y * sy))
        q2 = (int((x + w) * sx), int((y + h) * sy))
        cv2.rectangle(small, q1, q2, col, 2)
        label = f"Person {tr.id}"
        ly = max(24, q1[1])
        cv2.rectangle(small, (q1[0], ly - 24),
                      (q1[0] + 14 + len(label) * 11, ly),
                      (20, 20, 20), -1)
        cv2.putText(small, label, (q1[0] + 6, ly - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    canvas[:VIDEO_H, :VIDEO_W] = small
    by = VIDEO_H
    active = mon.active_flags()
    if active:
        status = "  |  ".join(active)
        head_col = (40, 40, 180)
    else:
        status = (f"RIDERS {mon.riders}   "
                  f"PEAK {mon.peak_riders}   "
                  f"UNIQUE PEOPLE {mon.unique_people}")
        head_col = (70, 110, 60)
    cv2.rectangle(canvas, (0, by), (CANVAS_W, by + 52),
                  head_col, -1)
    cv2.putText(canvas, status[:58], (18, by + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (255, 255, 255), 2)
    cv2.putText(canvas, f"t = {t:5.1f} s",
                (CANVAS_W - 150, by + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (255, 255, 255), 2)
    rows = []
    for zone in mon.zones:
        rows.append(
            f"{zone.name} now {zone.now} peak {zone.peak} "
            f"busy {zone.busy_seconds:.0f}s "
            f"util {mon.utilisation(zone):.0f}%")
    rows.append(
        f"unique people {mon.unique_people} (re-ID)  "
        f"track segments {mon.tracks_total}  "
        f"re-entries recognised {mon.reid_revivals}")
    rows.append(
        f"person detections {mon.detections}  "
        f"rounds {mon.rounds}")
    flag_txt = ", ".join(
        f"{n} x{st[2]}" for n, st in mon.flags.items()
        if st[2]) or "none yet"
    rows.append("flags: " + flag_txt)
    for i, row in enumerate(rows[:6]):
        cv2.putText(canvas, row, (18, by + 76 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (220, 220, 220), 2)
    return canvas


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose a video",
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"),
                   ("All", "*.*")])
    root.destroy()
    return path or None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[1])
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--crowded-count", type=int, default=3)
    ap.add_argument("--capacity", type=int, default=8)
    ap.add_argument("--flag-seconds", type=float, default=3.0)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    mon = Monitor(args)
    cap = detector = None
    if not args.simulate:
        src = args.source
        if src is None or src == "pick":
            src = pick_file()
            if not src:
                print("No file chosen."); return 1
        cap = cv2.VideoCapture(int(src) if str(src).isdigit()
                               else src)
        if not cap.isOpened():
            print(f"Cannot open source: {src}"); return 1
        detector = YoloPeople(conf=args.conf)

    writer = cv2.VideoWriter(args.out,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (CANVAS_W, CANVAS_H))
    total_frames = int(args.duration * FPS)
    loops = 0
    i = -1
    for i in range(total_frames):
        t = i / FPS
        if args.simulate:
            frame = render_sim(t)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    mon.events.append(
                        (t, f"video loop {loops} (source "
                            f"restarted; tracks reset)"))
                    mon.reset_inflight(t)
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (WORK_W, WORK_H))
        if i % 3 == 0:
            dets = blob_detections(frame) if args.simulate \
                else detector.detect(frame)
            mon.update(dets, t, frame)
        canvas = draw_canvas(frame, mon, t)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Skatepark Occupancy Monitor", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    writer.release()
    if cap:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for t, msg in mon.events:
            f.write(f"[{t:7.2f}s] {msg}\n")
    lines = [f"frames written: {i + 1}",
             f"detection rounds: {mon.rounds}",
             f"video loops: {loops}",
             f"person detections: {mon.detections}",
             f"track segments: {mon.tracks_total}",
             f"unique people (re-ID): {mon.unique_people}",
             f"re-entries recognised: {mon.reid_revivals}",
             "confirmed person IDs: " + ", ".join(
                 str(p) for p in sorted(mon.gallery)
                 if mon.gallery[p]["confirmed"]),
             f"peak people: {mon.peak_people}",
             f"people at end: {mon.people_now}",
             f"peak riders: {mon.peak_riders}",
             f"riders at end: {mon.riders}"]
    for zone in mon.zones:
        lines.append(
            f"{zone.name}: now {zone.now}, "
            f"peak {zone.peak}, "
            f"busy {zone.busy_seconds:.1f}s, "
            f"utilisation {mon.utilisation(zone):.1f}%, "
            f"person-seconds {zone.person_seconds:.1f}")
    for name, st in mon.flags.items():
        lines.append(f"flag {name}: {st[2]}")
    summary = "\n".join(lines) + "\n"
    with open(base + "_summary.txt", "w") as f:
        f.write(summary)
    print(summary)
    print(f"events: {len(mon.events)} -> {base}_events.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
