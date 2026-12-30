import io
import json
import logging
import os
import sys
import time
from datetime import date, datetime, timedelta
from pprint import pformat
from timeit import default_timer as timer

import cv2
import humanize
from PIL import Image

import alpr
import autolabel
import confirm
import mdconfirm
import frigate_events
import frigate_faces
import frigate_lpr
import verify
from alpr import ALPR_STATE_KEYS, wants_alpr
from notify import notify
from utils import bb_intersection_over_union, draw_bbox, draw_road

logger = logging.getLogger(__name__)



def publish_vehicles(cam, predictions):
    """Tell lpr-enrich where every vehicle stands, each sweep.

    Frigate is fast on a car that moves and blind to one that does not: it
    detects only where there is motion, so once it drops a parked car nothing
    looks again until something moves. In the garage it dropped and re-found
    the two parked cars 150 times a day (2026-10-06), and lpr-enrich could not
    tell a quiet car from a departed one. This sweep runs on a clock, not on
    motion, so lpr-enrich asks it instead.

    Every vehicle on the property side of the road, excluded spots included:
    a parked car is exactly what is wanted here. Retained, with a timestamp,
    so a stale answer is recognisable as one.
    """
    if not (cam.vehicle_check and getattr(cam, "frigate_name", None)):
        return
    vehicles = []
    for p in predictions:
        if p["tagName"] != "vehicle":
            continue
        b = p["boundingBox"]
        vehicles.append({
            "box": [round(b["left"], 4), round(b["top"], 4),
                    round(b["width"], 4), round(b["height"], 4)],
            "score": round(float(p["probability"]), 3),
        })
    cam.publish("aicam/vehicles/%s" % cam.frigate_name,
                json.dumps({"ts": round(time.time(), 1), "camera": cam.frigate_name,
                            "vehicles": vehicles}),
                retain=True)


def add_centers(predictions):
    for p in predictions:
        bbox = p["boundingBox"]
        p["center"] = {}
        center = p["center"]
        center["x"] = bbox["left"] + bbox["width"] / 2.0
        center["y"] = bbox["top"] + bbox["height"] / 2.0


# Once a class has been accepted on a camera, keep accepting it at a much lower
# confidence for a while. A stationary object's score wobbles: the car parked at
# peach tree ranged 0.58-0.93 against a 0.70 threshold and dropped in and out of
# the published count 156 times in one run. cam.objects already did this, but it
# is rebuilt every frame, so it only ever bridged a single missed frame -- not
# two consecutive dips, and not a capture error.
OBJECT_HOLD_SECONDS = 60

# How long a track may live on hold_only detections alone. The hold above is
# keyed by class, so one parked car keeps the whole class "recently seen", and
# then any scrap of noise over HOLD_PROBABILITY on another spot sustains that
# spot's old track indefinitely. On 2026-11-26 the right bay (the Subaru's,
# empty since it left at 05:40 -- the left of the inside camera's mirrored
# picture) scored "vehicle" 0.71 for one frame at 08:55:26, when the house door
# opened and the garage lights came on. That track then lived on 0.15-0.16 for
# 35 minutes -- drawn on the dog alert at 09:30 as a car that was not there --
# because the Mach-E in the left bay scored 0.90 throughout.
# Ten minutes, not one: a real car can sit under its night threshold for
# minutes in infra-red, and a track lost then comes back as a fresh arrival.
HOLD_ONLY_SECONDS = 600

# Two boxes this close are the same object, in the same place, that has not
# moved. Compared against the box the track *started* on, not the previous
# frame, so a slow drift cannot creep past it one frame at a time.
STATIC_IOU = 0.6

# How much longer a track that has never moved survives without being
# detected. A lululemon package sat on the driveway edge on 2026-09-19 and
# was announced "departed" while it was still plainly there: it cleared the
# 0.80 package threshold exactly once in nine sightings (0.82, with the rest
# 0.18-0.56 carried by the hold below), and when the light changed and the
# detector stopped emitting any box at all, the track expired 2.3 minutes
# later.
#
# The asymmetry is the argument. A package that has not shifted a pixel in
# five minutes is furniture; when it stops being detected, a detection
# failure is far likelier than someone having removed it. Something that was
# *moving* and then vanishes really has usually left. So only stationary
# tracks get the benefit of the doubt, and the ones most likely to be
# genuinely departing are unaffected.
STATIC_EXPIRY_MULTIPLIER = 4
# A parked car the detector loses is still a parked car. On the night of
# 2026-12-29 the car by the shed, under snow, was lost for 6 to 100 minutes at
# a time; the vehicle count Home Assistant reads fell to 0 and rose again nine
# times, and each rise lit the outside lights for an arrival that was not one.
# So a vehicle seen this many times without moving (5 min at a 10 s interval)
# stays in the count until its track expires or it is seen to move off, and in
# the dark its track lasts the night rather than the usual hour.
PARKED_AGE = 30
PARKED_DARK_MINUTES = 12 * 60
# How soon after a parked car was last seen a new track has to begin to be that
# car driving away, and how much two boxes overlap when they are on one car.
MOVED_OFF_SECONDS = 60
SAME_SPOT_IOU = 0.3
# Matched to the detector's conf floor, so a weak frame on an object we are
# already holding actually reaches this check instead of being discarded twice.
HOLD_PROBABILITY = 0.15
# Measurement only, for choosing the expiry rule from evidence instead of
# guesswork. A track records the gaps it has survived -- the stretches it went
# undetected and was then found again in the same place -- and logs them when
# it expires. Nothing reads these to make a decision yet.
#
# Why: on 2026-11-03 a car left garage-l at 06:21:54 and the departure was
# announced at 07:21:51, 59m57s later, because age 494 at a 10s interval puts
# expiry_minutes() far past its own min(..., 60) clamp. But that track had only
# been seen on ~46% of its sweeps, with gaps of 11 and 18 minutes while the car
# was sitting right there, so a short expiry would have invented departures all
# morning. The gap distribution is the missing number.
#
# One sweep's gap is not a miss, so only gaps well above any configured
# interval (10s on every camera) are kept, and the list is bounded because a
# long-lived track would otherwise grow one entry per miss for days.
GAP_NOTABLE_SECONDS = 60
MAX_RECORDED_GAPS = 50
# garage-l looks past the top-right corner of its frame into the neighbour's
# driveway. A vehicle whose box ends above this line and starts right of
# NEIGHBOR_LEFT is over there, not on the apron.
#
# Measured on 21 days of garage_left vehicle events to 2026-11-04, classified
# by lpr-enrich's ground map rather than by eye: of 160 placeable events, 6
# stand off the property and 154 on it. `left > 0.8 and bottom < 0.26` catches
# the neighbour's-driveway cluster and **none** of the 154.
#
# The bottom alone cannot do it, which is why this keeps the left test: real
# cars on the apron reach as high as bottom 0.1954 and 0.1991, and one real
# car and one neighbour car sit at exactly 0.2444. They separate horizontally
# (neighbour left 0.92-0.96; the real ones mid-frame, cx 0.48-0.69) and not
# vertically.
#
# Was 0.24, which missed by four thousandths: the white car at 13:00 on
# 2026-11-04 had bottom 0.1316 + 0.1124 = 0.2440 and was announced as
# "vehicle 71% in front of right garage".
NEIGHBOR_BOTTOM = 0.26
NEIGHBOR_LEFT = 0.8


def on_the_neighbors_drive(box):
    """True for a garage-l box standing in the neighbour's driveway."""
    return (box["top"] + box["height"] < NEIGHBOR_BOTTOM
            and box["left"] > NEIGHBOR_LEFT)


def recently_seen(recent_objects, tag_name, now, hold_seconds=OBJECT_HOLD_SECONDS):
    """Was this class accepted on this camera recently enough to hold it?"""
    seen_at = recent_objects.get(tag_name)
    if seen_at is None:
        return False
    return (now - seen_at).total_seconds() < hold_seconds


# Pets come and go all day; their leaving is not news, and its frame is an
# empty floor. Asked for 2026-10-15. Logged and counted as before.
SILENT_DEPARTURES = {"cat", "dog", "cat_road", "dog_road"}


def counted(p, gate):
    """Whether a prediction goes into the per-camera counts Home Assistant reads.

    Not a borderline person still waiting for its second frame (confirm.py's
    second_frame). The play camera scored the furled patio umbrella "person"
    0.45-0.66 on 2026-10-20; the hold kept aicam quiet, but the count went
    out, binary_sensor.person_outside turned on and the keypad chimed, five
    times in half an hour. A movement-gated animal still counts while held:
    Rufus's location reads the dog counts, and a held dog is usually a dog.
    """
    if not p.get("unconfirmed") or gate is None:
        return True
    return gate.gated(p["tagName"])


def alert_text_predictions(predictions):
    """What the alert's text names: not what an earlier frame already ruled
    out. The parked cars in the garage carry priority -4 from the "vehicle in
    garage" rule, and the cat that walked past them at 04:03 on 2026-10-15
    went out as "cat 97%,vehicle 92% in garage". They stay in the image. If
    that leaves nothing -- a plate read on a parked car -- name everything.
    """
    shown = [p for p in predictions
             if p.get("priority") is None or p["priority"] > -4]
    return shown or predictions


def label_with_confidence(tag_names, predictions):
    """"dog 79% (vs deer 93%),person 87% (confirmed 95%, amazon)" for the alert.

    Carries both opinions, the detector's and verify.py's, because neither is
    reliably right when they disagree. On 2026-09-14 the detector called the
    family dog at 79% on the play camera and the model said "deer 93%, young
    deer in yard"; an hour earlier the detector called the same dog a deer at
    77% on garage-l and the model correctly said dog. Printing one and
    discarding the other loses the only signal that tells those two cases
    apart -- that the two disagreed at all.

    A bare score means the class was never verified: not in the configured
    classes, or the gate could not be reached, in which case unverified_note
    says why.

    Highest score per class, because that is the one that cleared the bar.
    """
    best = {}
    for p in predictions:
        tag = p.get("tagName")
        if tag in tag_names:
            score = p.get("probability") or 0
            if tag not in best or score > (best[tag].get("probability") or 0):
                best[tag] = p

    out = []
    for tag in sorted(tag_names):
        p = best.get(tag)
        if p is None:
            out.append(tag)
            continue
        part = "%s %.0f%%" % (tag, (p.get("probability") or 0) * 100)
        verdict = p.get("verified") or {}
        label, confidence = verdict.get("label"), verdict.get("confidence")
        # Only ever set when the model both agreed the box holds a person and
        # saw a service on them, so it needs no guard of its own here; see
        # COURIERS in verify.py. "amazon" is worth more than "person" on a
        # phone at 7am, which is the whole point of asking.
        courier = verdict.get("courier")
        if label and confidence is not None:
            if label == tag:
                part += " (confirmed %.0f%%%s)" % (
                    confidence * 100, ", " + courier if courier else "")
            else:
                part += " (vs %s %.0f%%)" % (label, confidence * 100)
        out.append(part)
    return ",".join(out)


def _frame_jpeg(image, quality=90):
    """The full frame as JPEG bytes, from whichever form it arrived in.

    The whole frame, not a crop: the detector judges whole frames stretched to
    608x608, so a crop trains the wrong scale.
    """
    if isinstance(image, Image.Image):
        pil = image
    else:
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def threshold_for(tag_name, thresholds, dark_thresholds, default,
                  cam_thresholds=None):
    """New-object threshold for a class, preferring the narrower setting.

    IR floodlight glare reads as a vehicle to the detector: overnight on
    2026-09-03 the driveway and peach tree produced 147 vehicle detections
    topping out at 0.88, none of them real. Raising the bar only while it is
    actually dark keeps daytime recall, where the same class legitimately
    scores 0.85-0.95.

    A camera's own setting is narrower still and wins outright, dark or not.
    One bar per class has to serve fifteen cameras, and what it costs is not
    the same at each: package=0.80 is right where the class has nothing to
    find and every detection is scenery, and on the front entry it is what
    lost the UPS parcel of 2026-09-23 -- boxed correctly at 0.723, left on the
    porch, never announced. A camera that says what it is for is the one place
    that difference can be written down.
    """
    if cam_thresholds:
        override = cam_thresholds.get(tag_name)
        if override is not None:
            return float(override)
    if dark_thresholds is not None:
        override = dark_thresholds.get(tag_name)
        if override is not None:
            return float(override)
    configured = thresholds.get(tag_name)
    return float(configured) if configured is not None else default


def apply_thresholds(
    predictions, thresholds, dark_thresholds, default, recent_objects, now,
    cam_thresholds=None
):
    """Drop predictions under their class threshold, except held-over ones.

    A prediction that only survives on the hysteresis hold is marked
    `hold_only`. Such a detection may sustain an already-tracked object but
    must never create a new one -- see track_predictions(). The hold is keyed
    by class, so two cars parked on the peach tree camera kept `vehicle`
    permanently fresh; without the mark, every scrap of detector noise above
    HOLD_PROBABILITY became an unmatched new object at age=0 and notified.
    """
    kept = []
    for p in predictions:
        if p["probability"] > threshold_for(
            p["tagName"], thresholds, dark_thresholds, default, cam_thresholds
        ):
            kept.append(p)
        elif (
            recently_seen(recent_objects, p["tagName"], now)
            and p["probability"] > HOLD_PROBABILITY
        ):
            p["hold_only"] = True
            kept.append(p)
    return kept


def expiry_minutes(tracked, interval):
    """How long a track survives with no detection at all, in minutes.

    Grows with age so that something long-established is not dropped over a
    brief gap, and is capped so nothing is held for ever. A track that has
    never moved gets STATIC_EXPIRY_MULTIPLIER times as long -- see the
    constant for why the asymmetry is deliberate.
    """
    minutes = 1 + tracked["age"] * interval / 60
    # age >= 2 so the bonus needs the object to have actually been seen in
    # the same place more than once; a single sighting has not yet shown it
    # is stationary, it has only failed to show otherwise.
    if tracked.get("static") and tracked["age"] >= 2:
        minutes *= STATIC_EXPIRY_MULTIPLIER
    return min(minutes, 60)


def is_parked(tracked):
    """A vehicle seen in one place often enough to be called parked."""
    return (tracked["tagName"] == "vehicle"
            and bool(tracked.get("static"))
            and tracked["age"] >= PARKED_AGE)


def mark_moved_off(tracks):
    """Flag parked vehicles that look to have driven away.

    A car driving off leaves its box, so its next sighting starts a track of
    its own, elsewhere, moments after the parked one was last seen. A car the
    detector merely lost leaves nothing. A new track in the same spot is a
    second box on the same car, and one that begins much later is some other
    vehicle, or noise; neither says anything about this one.

    Kept on the track, because the new track expires long before this one and
    the evidence would go with it. track_predictions() clears it if the car is
    seen in its spot again.
    """
    for t in tracks:
        if not is_parked(t):
            continue
        for o in tracks:
            if o is t:
                continue
            lag = (o["start_time"] - t["last_time"]).total_seconds()
            if 0 < lag <= MOVED_OFF_SECONDS and bb_intersection_over_union(
                    t["boundingBox"], o["boundingBox"]) <= SAME_SPOT_IOU:
                t["moved_off"] = True


def track_expiry_minutes(tracked, interval, dark):
    """expiry_minutes(), but a parked car lost in the dark is kept for the night.

    Only in the dark, because that is where the detector goes blind to it, and
    only until something suggests the car moved.
    """
    if dark and is_parked(tracked) and not tracked.get("moved_off"):
        return PARKED_DARK_MINUTES
    return expiry_minutes(tracked, interval)


def parked_unseen(tracks, seen_ids):
    """Parked vehicles missing from this frame that are still taken to be there.

    `seen_ids` are the id()s of the tracks this frame matched or started. A
    track overlapping one of those is the same car under a second track, and
    counting it would make one car two.
    """
    seen = [t for t in tracks if id(t) in seen_ids]
    held = []
    for t in tracks:
        if id(t) in seen_ids or not is_parked(t) or t.get("moved_off"):
            continue
        if any(bb_intersection_over_union(t["boundingBox"], o["boundingBox"]) > SAME_SPOT_IOU
               for o in seen + held):
            continue
        held.append(t)
    return held


def where(cam, seen):
    """ "raccoon 77%" -> "raccoon 77% near peach tree", in each camera's words."""
    if cam.name in ["driveway", "garage"]:
        return "%s in %s" % (seen, cam.name)
    if cam.name == "shed":
        return "%s in front of garage" % seen
    if cam.name == "garage-r":
        return "%s in front of left garage" % seen
    if cam.name == "garage-l":
        return "%s in front of right garage" % seen
    return "%s near %s" % (seen, cam.name)


def hold_new_tracks(cam, new_predictions, im_pil, image, save_dir, now):
    """Keep the frame each newly held track was seen on, in memory and on disk.

    A held sighting is often the best frame of a visit -- the raccoon held at
    0.87 alerted at 0.77 -- and it is needed again if the track is released
    without being seen (confirm.release_absent). On disk it is training
    material like the -prior and -departed frames: a held "person" that turns
    out to be the dog is exactly what the detector should learn from.
    """
    for p in new_predictions:
        if not p.get("unconfirmed") or "held_image" in p:
            continue
        p["held_image"] = im_pil.copy()
        p["held_original"] = image
        p["held_at"] = now
        if cam.is_file:
            continue
        basename = os.path.join(
            save_dir,
            datetime.now().strftime("%H%M%S")
            + "-" + cam.name.replace(" ", "_")
            + "-" + p["tagName"] + "-held",
        )
        try:
            if isinstance(image, Image.Image):
                image.save(basename + ".jpg")
            else:
                cv2.imwrite(basename + ".jpg", image)
        except Exception:
            logger.exception("could not save held frame for %s", cam.name)


def announce_held(cam, track, config, ha, model_name):
    """Alert for a held track released without being seen again.

    Sent with the frame it was held on, before this frame's own alert, so the
    two arrive in the order they were seen. Returns the time spent notifying.
    """
    seen = label_with_confidence({track["tagName"]}, [track])
    ago = (datetime.now() - track["start_time"]).total_seconds()
    message = "%s, %.0fs earlier" % (where(cam, seen), ago)
    logger.info("%s confirmed after it moved on; announcing the held sighting: %s",
                cam.name, message)
    start = timer()
    try:
        priority = notify(cam, message, track.pop("held_image"), [track], config, ha,
                          model_name=model_name,
                          original_image=track.pop("held_original", None))
        # Said either way: on 2026-10-10 a held cat was "announced" here and
        # nothing showed whether notify() then sent it.
        logger.info("%s: held sighting went to notify at p%s (%s)", cam.name,
                    priority, track.get("priority_type"))
        # A clip, as the main alert path makes one: Frigate's own model has no
        # deer, so without this the tree-line deer announced at 00:24 on
        # 2026-10-14 left no event and no clip. Started back at the sighting.
        frigate_events.mark(cam, [track], config, pre_capture=ago + 5)
    except Exception:
        logger.exception("announcing held %s on %s failed", track["tagName"], cam.name)
    return timer() - start


def track_predictions(valid_predictions, prev_predictions, new_predictions):
    """Match this frame's predictions to the tracks carried from earlier ones.

    Returns (tracked_pairs, dropped). A matched prediction inherits the
    track's age and state; an unmatched one starts a new track and is appended
    to `new_predictions`. Two kinds are returned in `dropped` for the caller to
    discard: a `hold_only` prediction that matched nothing (under-threshold
    noise), and a second box on an object whose track this frame already gave
    to a stronger box.

    Each track takes at most one box per frame, strongest box first, and each
    box the unclaimed track it overlaps most. Without that, the detector's
    tight and wide boxes on one car (they overlap too little for NMS to merge)
    both matched the car's track and were counted as two cars, and the track
    aged twice a sweep. A box whose only matches are claimed is not a new
    object either -- it overlaps a tracked one by more than half -- so it does
    not start a track.
    """
    tracked_pairs = []
    dropped = []
    claimed = set()
    order = sorted(valid_predictions,
                   key=lambda q: q.get("probability") or 0, reverse=True)
    for p in order:
        this_box = p["boundingBox"]
        this_name = p["tagName"]
        prev_class = prev_predictions.setdefault(this_name, [])
        best = None
        best_iou = 0.5
        duplicate = False
        for prev in prev_class:
            iou = bb_intersection_over_union(prev["boundingBox"], this_box)
            logger.debug(f"iou {this_name} = prev_box & this_box = {iou}")
            if iou > 0.5 and p.get("hold_only") and (
                    datetime.now() - prev.get("last_strong", prev["last_time"])
            ).total_seconds() > HOLD_ONLY_SECONDS:
                # Held up by noise alone for too long; let it expire.
                continue
            if iou > 0.5 and id(prev) in claimed:
                duplicate = True
                continue
            if iou > best_iou:
                best, best_iou = prev, iou
        if best is None and duplicate:
            logger.debug("dropping a second %s box on a tracked object", this_name)
            dropped.append(p)
            continue
        if best is not None:
            prev, iou = best, best_iou
            claimed.add(id(prev))
            if not p.get("hold_only"):
                prev["last_strong"] = datetime.now()
            p["iou"] = iou
            # Against where the track *began*: comparing with the previous
            # frame would let an object drift across the whole scene while
            # every single step looked stationary.
            if bb_intersection_over_union(
                prev.get("anchor_box", this_box), this_box
            ) <= STATIC_IOU:
                prev["static"] = False
            prev["boundingBox"] = this_box  # move the box to current
            now = datetime.now()
            # Record the gap this track just survived, before last_time is
            # moved. See GAP_NOTABLE_SECONDS -- measurement for the expiry
            # rule, read by nothing.
            gap = (now - prev["last_time"]).total_seconds()
            if gap >= GAP_NOTABLE_SECONDS:
                prev["max_gap"] = max(prev.get("max_gap", 0.0), gap)
                gaps = prev.setdefault("gaps", [])
                if len(gaps) < MAX_RECORDED_GAPS:
                    gaps.append(round(gap))
            prev["last_time"] = now
            prev.pop("moved_off", None)
            prev["age"] = prev["age"] + 1
            for t in ["age", "ignore", "priority", "priority_type", "static"] + list(
                ALPR_STATE_KEYS
            ):
                if t in prev:
                    p[t] = prev[t]
            tracked_pairs.append((p, prev))
        else:
            if p.get("hold_only"):
                dropped.append(p)
                continue
            p["start_time"] = datetime.now()
            p["last_time"] = datetime.now()
            p["last_strong"] = p["start_time"]
            p["age"] = 0
            # Copied: prev["boundingBox"] is reassigned every match, and the
            # anchor has to keep describing where the track began.
            p["anchor_box"] = dict(this_box)
            p["static"] = True
            prev_class.append(p)
            claimed.add(id(p))
            new_predictions.append(p)
    return tracked_pairs, dropped


def detect(cam, color_model, grey_model, vehicle_model, config, ha):
    threshold = config["detector"].getfloat("threshold")
    # Only ask Home Assistant if a dark override is actually configured.
    dark_thresholds = None
    if "thresholds-dark" in config:
        try:
            if ha.is_dark():
                dark_thresholds = config["thresholds-dark"]
        except Exception:
            logger.warning("Could not read is_dark; using daytime thresholds")
    image = cam.image
    if image is None:
        return 0, 0, "{}=[err={}]".format(cam.name, cam.error)
    if cam.resized is None:
        return 0, 0, "{}=[err=resized is None]".format(cam.name)
    prediction_start = timer()
    try:
        if len(cam.resized.shape) == 3:
            predictions = color_model.predict_image(cam.resized)
            model_name = "color"
        elif len(cam.resized.shape) == 2:
            predictions = grey_model.predict_image(cam.resized)
            model_name = "grey"
        else:
            return 0, 0, "Unknown image shape {}".format(cam.resized.shape)
    except OSError:
        return 0, 0, "{}=error:{}".format(cam.name, sys.exc_info()[0])
    cam.age = cam.age + 1
    vehicle_predictions = []
    if cam.vehicle_check and vehicle_model is not None:
        vehicle_predictions = vehicle_model.predict_image(cam.resized2)
        logger.debug(f"{cam.name} vehicles={vehicle_predictions}")
        # include all vehicle predictions for now
        predictions += vehicle_predictions
        model_name += "+vehicle"
    prediction_time = timer() - prediction_start
    notify_time = 0.0
    hold_now = datetime.now()
    predictions = apply_thresholds(
        predictions,
        config["thresholds"],
        dark_thresholds,
        threshold,
        cam.recent_objects,
        hold_now,
        getattr(cam, "thresholds", None),
    )
    for p in predictions:
        p["camName"] = cam.name
    add_centers(predictions)
    # remove road
    if cam.road_line == "all":
        for p in predictions:
            if p["tagName"] == "person":
                p["tagName"] = "person_road"
            elif p["tagName"] == "vehicle":
                p["tagName"] = "vehicle_road"
            elif p["tagName"] == "dog":
                p["tagName"] = "dog_road"
    elif cam.road_line:
        for p in predictions:
            x = p["center"]["x"]
            road_y = cam.road_y_at(x)
            p["road_y"] = road_y
            if p["center"]["y"] < road_y and p["tagName"] in ["vehicle", "person", "package", "dog"]:
                if p["tagName"] == "person":
                    p["tagName"] = "person_road"
                if p["tagName"] == "dog":
                    p["tagName"] = "dog_road"
                if p["tagName"] == "vehicle":
                    p["tagName"] = "vehicle_road"
                    p["ignore"] = "road"
    if cam.name == "garage-l":
        for p in predictions:
            if p["tagName"] in ["vehicle", "person"] and on_the_neighbors_drive(
                p["boundingBox"]
            ):
                p["ignore"] = "neighbor"
            if p["boundingBox"]["top"] + p["boundingBox"]["height"] < 0.24 and (
                p["tagName"] in ["vehicle", "person"]
            ):
                p["ignore"] = "road"
                if p["tagName"] == "person":
                    p["tagName"] = "person_road"
                if p["tagName"] == "vehicle":
                    p["tagName"] = "vehicle_road"
    if getattr(cam, "ignore_zone", None):
        for p in predictions:
            if "ignore" not in p and cam.in_ignore_zone(p["center"]["x"], p["center"]["y"]):
                p["ignore"] = "in ignore zone"
    if cam.name in ["front entry"]:
        for p in filter(lambda p: p["tagName"] == "package", predictions):
            if p["center"]["x"] < 0.178125:
                p["ignore"] = "in grass"
    for p in filter(lambda p: "ignore" not in p, predictions):
        if "*" in cam.excludes:
            for e in cam.excludes["*"]:
                iou = bb_intersection_over_union(e, p["boundingBox"])
                if iou > 0.5:
                    p["ignore"] = e.get("comment", "static")
                    if e.get("provisional"):
                        p["provisional"] = True
                    break
        if p["tagName"] in cam.excludes:
            for i, e in enumerate(cam.excludes[p["tagName"]]):
                iou = bb_intersection_over_union(e, p["boundingBox"])
                if iou > 0.5:
                    p["ignore"] = e.get("comment", "static iou {}".format(iou))
                    if e.get("provisional"):
                        p["provisional"] = True
                    break

    publish_vehicles(cam, predictions)

    # A second opinion on fresh wildlife detections, from a vision model that
    # gets the original pixels rather than the 608x608 stretch the detector
    # judged. Placed with the exclusions, and setting the same "ignore" key, so
    # a suppressed detection is invisible to everything downstream instead of
    # being special-cased at the notify call.
    verify.verify_predictions(cam, image, predictions, config)

    valid_predictions = list(filter(lambda p: not ("ignore" in p), predictions))
    valid_objects = set(p["tagName"] for p in valid_predictions)
    departed_objects = cam.objects - valid_objects

    # A frame where everything was suppressed is a background example, and the
    # only way to retire the hand-written entries in excludes/ is to put those
    # frames in the dataset. Deliberately after valid_predictions, so the
    # "nothing survived" test is on the same list the rest of this function
    # trusts. Rate limited and deduplicated inside; see autolabel.py.
    if autolabel.is_negative(predictions):
        try:
            autolabel.maybe_upload_negative(
                cam.name, _frame_jpeg(image), predictions, config)
        except Exception:
            logger.exception("negative upload failed for %s", cam.name)

    # cam.image is already the full-resolution frame the model ran on, so the
    # ALPR crop and the boxes drawn below describe the same instant.
    vehicles_due = [p for p in valid_predictions if wants_alpr(p)]

    yyyymmdd = date.today().strftime("%Y%m%d")
    save_dir = os.path.join(config["detector"]["save-path"], yyyymmdd)
    os.makedirs(save_dir, exist_ok=True)
    today_dir = os.path.join(config["detector"]["save-path"], "today")
    try:
        os.symlink(yyyymmdd, today_dir)
    except FileExistsError:
        try:
            if os.readlink(today_dir) != yyyymmdd:
                os.unlink(today_dir)
                os.symlink(yyyymmdd, today_dir)
        except OSError as e:
            logger.warning(f"Failed to update today symlink: {e}")

    if len(departed_objects) > 0 and cam.prior_priority > -3:
        logger.info(
            "{} current={}, prior={}, departed={}".format(
                cam.name,
                ",".join(valid_objects),
                ",".join(cam.objects),
                ",".join(departed_objects),
            )
        )
        basename = os.path.join(
            save_dir,
            datetime.now().strftime("%H%M%S")
            + "-"
            + cam.name.replace(" ", "_")
            + "-"
            + "_".join(departed_objects)
            + "-departed",
        )
        if isinstance(image, Image.Image):
            image.save(basename + ".jpg")
        else:
            cv2.imwrite(basename + ".jpg", image)
        cam.objects = valid_objects

    colors = config["colors"]
    new_predictions = []
    # (current frame prediction, tracked prediction) for everything matched to
    # an existing track, so state notify() sets can be written back afterwards.
    tracked_pairs, dropped_predictions = track_predictions(
        valid_predictions, cam.prev_predictions, new_predictions
    )
    if dropped_predictions:
        dropped = set(id(p) for p in dropped_predictions)
        predictions = [p for p in predictions if id(p) not in dropped]
        valid_predictions = [p for p in valid_predictions if id(p) not in dropped]
    # Refresh the hold, now that we know which detections matched a track.
    # Anything that survived here either cleared its threshold on its own or is
    # a held detection still tracking a real object, and both should keep the
    # low bar armed -- a car parked in poor light scored 0.17-0.53 for nine
    # straight sweeps, and refreshing only from above-threshold detections
    # capped the hold at OBJECT_HOLD_SECONDS, dropped the car, expired its
    # track and made the next good frame a fresh arrival. Unmatched holds are
    # already gone by this point, so noise cannot arm its own bar, and nor can
    # a second box on an object already tracked.
    for tag_name in set(p["tagName"] for p in valid_predictions):
        cam.recent_objects[tag_name] = hold_now
    mark_moved_off(cam.prev_predictions.get("vehicle", []))
    expired = []
    for prev_tag, prev_class in cam.prev_predictions.items():
        for x in prev_class:
            if x["last_time"] < datetime.now() - timedelta(
                minutes=track_expiry_minutes(
                    x, cam.interval, dark_thresholds is not None)
            ):
                expired.append(x)
        prev_class[:] = [x for x in prev_class if x not in expired]

    if len(valid_predictions) >= 0:
        if isinstance(image, Image.Image):
            im_pil = image.copy()  # for drawing on
        else:
            im_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        for p in predictions:
            if p.get("hold_only"):
                # Under threshold, only keeping an existing track alive: not a
                # detection anyone should see on the alert picture.
                continue
            if "ignore" in p:
                width = 2
            else:
                width = 4
            color = colors.get(p["tagName"], fallback="red")
            draw_bbox(im_pil, p, color, width=width)
        if cam.road_line and cam.road_line != "all":
            draw_road(im_pil, cam.road_line)
        if cam.name in ["garage-l"]:
            draw_road(im_pil, [(0, 0.24), (1.0, 0.24)])
            # The neighbour's corner has its own, lower threshold, so draw it
            # too: with only the 0.24 line in the picture, the 2026-11-04 car
            # looked like it sat below the rule that should have caught it.
            draw_road(im_pil, [(NEIGHBOR_LEFT, NEIGHBOR_BOTTOM),
                               (1.0, NEIGHBOR_BOTTOM)])
    notify_expired = []
    for e in expired:
        draw_bbox(im_pil, e, "grey", width=4)
        t = (
            humanize.naturaltime(datetime.now() - e["start_time"])
            .replace(" ago", "")
            .replace("a minute", "minute")
        )
        e[
            "msg"
        ] = f"{e['tagName']} departed from {cam.name} after being seen {e['age']} times over the past {t}"
        e["departed"] = True
        logger.info(e["msg"])
        logger.info(
            "%s %s track stats: age=%d span=%.0fs hit_rate=%.0f%% "
            "expiry=%.1fmin late_by=%.0fs max_gap=%.0fs static=%s gaps=%s",
            cam.name,
            e["tagName"],
            e["age"],
            (e["last_time"] - e["start_time"]).total_seconds(),
            # Share of this camera's sweeps over the track's life on which the
            # object was actually found. 46% on the 2026-11-03 garage-l car.
            100.0
            * e["age"]
            / max(1.0, (e["last_time"] - e["start_time"]).total_seconds() / cam.interval),
            track_expiry_minutes(e, cam.interval, dark_thresholds is not None),
            # How stale the departure announcement is: the object was last seen
            # this long before we said it had gone.
            (datetime.now() - e["last_time"]).total_seconds(),
            e.get("max_gap", 0.0),
            e.get("static"),
            e.get("gaps", []),
        )
        if e.get("unconfirmed"):
            # Never announced, so its departure is not news either.
            continue
        if e.get("retracted"):
            # Announced, then found by a verify recheck to be scenery.
            continue
        if e["tagName"] in SILENT_DEPARTURES:
            continue
        if datetime.now() - e["start_time"] > timedelta(minutes=2) and e["age"] > 4:
            notify_expired.append(e)
    if len(notify_expired):
        logger.debug(pformat(notify_expired))
        msg = ", ".join([x["msg"] for x in notify_expired])
        notify_start = timer()
        notify(
            cam,
            msg,
            im_pil,
            notify_expired,
            config,
            ha,
            model_name=model_name,
            original_image=image,
        )
        notify_time += timer() - notify_start

    # Animals alert only once seen to move; see confirm.py. Held tracks stay in
    # valid_predictions for counts and tracking but are kept out of the alert.
    gate = confirm.gate_for(config)
    if gate is not None:
        arrivals = confirm.apply(
            gate, valid_predictions, new_predictions, tracked_pairs, hold_now,
            vouch=mdconfirm.voucher_for(config, cam.name, image,
                                        dark=dark_thresholds is not None))
        alert_predictions = [p for p in valid_predictions if not p.get("unconfirmed")]
        hold_new_tracks(cam, new_predictions, im_pil, image, save_dir, hold_now)
        present = set(id(prev) for _, prev in tracked_pairs)
        present.update(id(p) for p in new_predictions)
        for t in confirm.release_absent(gate, cam.prev_predictions, present, hold_now):
            notify_time += announce_held(cam, t, config, ha, model_name)
    else:
        arrivals = new_predictions
        alert_predictions = valid_predictions
    new_objects = set(p["tagName"] for p in arrivals)
    min_age = 1000000
    for p in valid_predictions:
        if "age" in p:
            min_age = min(p["age"], min_age)

    # Only notify deer if not seen
    if "deer" in new_objects:
        ha.deer_alert(cam.name)
    # mosquitto_pub -h mqtt.home -t "homeassistant/sensor/deck-dog/config" -r -m '{"name": "deck dog count", "state_topic": "deck/dog/count", "state_class": "measurement", "uniq_id": "deck-dog", "availability_topic": "aicam/status"}'
    show_count = 0
    seen_ids = set(id(prev) for _, prev in tracked_pairs)
    seen_ids.update(id(p) for p in new_predictions)
    for o in cam.mqtt:
        count = len(
            list(
                filter(
                    lambda p: p["tagName"] == o and (o != "package" or p["age"] > 0)
                    and counted(p, gate),
                    valid_predictions,
                )
            )
        )
        # What is on screen now, so held cars below do not pin the camera view.
        show_count += count
        if o == "vehicle":
            count += len(parked_unseen(cam.prev_predictions.get(o, []), seen_ids))
        if cam.counts.get(o, -1) != count:
            logger.info(f"Publishing count {cam.ha_name}/{o}/count={count}")
            cam.publish(f"{cam.ha_name}/{o}/count", count, retain=True)
            cam.counts[o] = count
    if show_count != cam.last_show_count:
        cam.publish(f"{cam.ha_name}/show", show_count > 0, retain=False)
        cam.last_show_count = show_count

    # Read plates on their own cadence, before deciding whether to notify. A
    # vehicle that parks holds a stable track and produces no new objects, so
    # gating this on movement meant a parked vehicle -- the case where the
    # plate is most readable -- was never looked at again.
    new_plates = []
    if vehicles_due:
        try:
            if "frigate" in config:
                # Frigate does the recognition itself, on its own crops, so
                # there is no image to send -- see frigate_lpr for why matching
                # is by camera and time rather than by bounding box.
                new_plates = frigate_lpr.read_plates(cam, vehicles_due, config)
            else:
                # Clean pixels, not im_pil: no reason to hand the reader an
                # image with bounding boxes drawn over it.
                if isinstance(image, Image.Image):
                    alpr_image = image
                else:
                    alpr_image = Image.fromarray(
                        cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    )
                new_plates = alpr.read_plates(cam, alpr_image, vehicles_due, config)
        except Exception:
            logger.exception("ALPR pass failed for %s", cam.name)

    # Notify on movement, and also when a plate is read for the first time.
    if len(new_objects) or new_plates:
        shown = alert_text_predictions(alert_predictions)
        seen = label_with_confidence(set(p["tagName"] for p in shown), shown)
        # Say when the second opinion could not be had. A gate that fails open
        # silently reads exactly like a gate that passed the detection.
        unverified = verify.unverified_note(alert_predictions)
        # Who it is, when Frigate's face recognition has named them on this
        # camera -- see frigate_faces. "person 85%" stays as the detail.
        names = []
        people = [p for p in shown if p["tagName"] == "person"]
        if people and new_objects & {"person"} and "frigate" in config:
            try:
                names = frigate_faces.name_people(cam, people, config, ha)
            except Exception:
                logger.exception("face lookup for %s failed", cam.name)
        if names:
            message = "%s (%s)%s" % (where(cam, " and ".join(names)), seen, unverified)
        else:
            message = where(cam, seen) + unverified
        if cam.age > 2 or "once" in config["detector"]:
            notify_start = timer()
            priority = notify(cam, message, im_pil, alert_predictions, config, ha, model_name=model_name, original_image=image)
            notify_time += timer() - notify_start
            # Frigate's COCO model cannot see most of what this alerts on;
            # without an event it keeps no clip. See frigate_events.py.
            try:
                frigate_events.mark(cam, alert_predictions, config)
            except Exception:
                logger.exception("frigate event for %s failed", cam.name)
        else:
            logger.info("Skipping notifications until after warm up")
            priority = -4
    elif len(valid_predictions) > 0:
        priority = cam.prior_priority
    else:
        priority = -4

    # Notify records a successful plate read on the current frame's prediction;
    # persist it onto the track so the retries stop.
    for current, tracked in tracked_pairs:
        for key in ALPR_STATE_KEYS:
            if key in current:
                tracked[key] = current[key]

    # Notify may also mark objects as ignore
    valid_predictions = list(filter(lambda p: not ("ignore" in p), predictions))
    cam.objects = set(p["tagName"] for p in valid_predictions)

    if priority > -3 and not cam.is_file and min_age < 2:
        # don't save file if we're reading from a file
        if cam.prior_image is not None:
            priorname = (
                os.path.join(
                    save_dir,
                    cam.prior_time.strftime("%H%M%S")
                    + "-"
                    + cam.name.replace(" ", "_")
                    + "-"
                    + "_".join(valid_objects)
                    + "-prior",
                )
                + ".jpg"
            )
            if isinstance(cam.prior_image, Image.Image):
                cam.prior_image.save(priorname)
            else:
                cv2.imwrite(priorname, cam.prior_image)
            cam.prior_image = None
            utime = time.mktime(cam.prior_time.timetuple())
            os.utime(priorname, (utime, utime))
        basename = os.path.join(
            save_dir,
            datetime.now().strftime("%H%M%S")
            + "-"
            + cam.name.replace(" ", "_")
            + "-"
            + "_".join(valid_objects),
        )
        if isinstance(image, Image.Image):
            image.save(basename + ".jpg")
        else:
            cv2.imwrite(basename + ".jpg", image)
        with open(basename + ".txt", "w") as file:
            j = {
                "source": str(cam.source),
                "time": str(datetime.now()),
                "predictions": predictions,
            }
            file.write(json.dumps(j, indent=4, default=str))
        im_pil.save(basename + "-annotated.jpg")
    else:
        cam.prior_image = image
    cam.prior_time = datetime.now()
    cam.prior_priority = priority

    def format_prediction(p):
        o = "{}:{:.2f}".format(p["tagName"], p["probability"])
        if "iou" in p:
            o += ":iou={:.2f}".format(p["iou"])
        if "ignore" in p:
            o += ":ignore={}".format(p["ignore"])
        if "priority" in p:
            o += ":p={}".format(p["priority"])
        if "priority_type" in p:
            o += ":pt={}".format(p["priority_type"])
        if "age" in p:
            o += ":age={}".format(p["age"])
        if p.get("unconfirmed"):
            o += ":unconfirmed"
        return o

    return (
        prediction_time,
        notify_time,
        "{}=[".format(cam.name)
        + ",".join(format_prediction(p) for p in predictions)
        + "]",
    )
