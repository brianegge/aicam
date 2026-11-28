"""Name the people in a person alert from Frigate's face recognition.

aicam detects people itself and has never known who they are. Frigate does
face recognition on its own person tracks -- on garage, garage_left,
garage_right, driveway and front_entry always, and on the deck while nobody
is home (its "away" profile) -- and stamps the event's `sub_label` with the
name once a face scores at or above its recognition threshold. On 2026-11-28
Frigate named a family member at the garage at 09:44 (0.92-0.95); twelve
minutes later aicam announced the same person as "person 85% near deck" and
"person 81% near play".

So before a person alert goes out, ask Frigate which named people it has on
the same camera in the last couple of minutes, and say the name: "<name> near
deck (person 85%)". Optionally only while `away-entity` (a Home Assistant
person or group, set in config.txt) is not home -- the enrichment is for
alerts you cannot just look out of the window at, and it costs a Frigate
query per alert. With no away-entity it always runs.

Matching follows frigate_lpr: by camera and time, and by box overlap when
there is more than one person or more than one name to choose between. Where
it is ambiguous no name is given: "person" is a cheaper failure than the
wrong name.
"""
import logging
import time

import requests

import frigate_lpr
from utils import bb_intersection_over_union

logger = logging.getLogger(__name__)

# Frigate names a person over its first few frames, so a name can be a few
# seconds behind aicam's first sighting; two minutes covers a slow approach.
LOOKBACK_SECONDS = 120
REQUEST_TIMEOUT = 5
# Frigate only sets a face sub_label at its own recognition_threshold (0.9
# here); this is a floor in case that is ever lowered.
MIN_FACE_SCORE = 0.85
MIN_IOU = 0.2
IOU_MARGIN = 0.10
# sub_labels that are not names: aicam marks the events it creates itself.
NOT_NAMES = {"aicam"}


def wanted(config, ha):
    """True when [faces] is on and its away-entity is not home."""
    if not config.has_section("faces") or not config["faces"].getboolean("enabled", False):
        return False
    entity = config["faces"].get("away-entity", "").strip()
    if not entity:
        return True
    try:
        return not ha.get_presence(entity)
    except Exception:
        logger.warning("could not read %s; not naming people", entity)
        return False


def fetch_recent_faces(base_url, camera, now_ts, session=None):
    """Named person events on `camera` lately: [(name, score, box-or-None)]."""
    http = session or requests
    try:
        resp = http.get(
            base_url.rstrip("/") + "/api/events",
            params={"cameras": camera, "labels": "person",
                    "after": now_ts - LOOKBACK_SECONDS, "limit": 20,
                    "include_thumbnails": 0},
            timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        events = resp.json()
    except Exception as e:
        logger.warning("could not read faces from Frigate for %s: %s", camera, e)
        return []
    out = []
    for event in events:
        name = event.get("sub_label")
        if not name or name in NOT_NAMES:
            continue
        data = event.get("data") or {}
        score = data.get("sub_label_score") or 0.0
        if score < MIN_FACE_SCORE:
            continue
        box = data.get("box") or []
        region = None
        if len(box) == 4:
            region = {"left": box[0], "top": box[1], "width": box[2], "height": box[3]}
        out.append((name, score, region))
    return out


def match(people, faces):
    """{id(person): (name, score)} for the people a face can be pinned on."""
    if not people or not faces:
        return {}
    names = {}
    for name, score, region in faces:
        if name not in names or score > names[name][0]:
            names[name] = (score, region)
    if len(people) == 1 and len(names) == 1:
        # One person on camera, one name recognised there: they are the same
        # person whatever the two detectors' boxes say.
        (name, (score, _)), = names.items()
        return {id(people[0]): (name, score)}
    out = {}
    for p in people:
        scored = sorted(
            ((bb_intersection_over_union(p["boundingBox"], region), name, score)
             for name, (score, region) in names.items() if region),
            key=lambda x: -x[0])
        if not scored or scored[0][0] < MIN_IOU:
            continue
        if len(scored) > 1 and scored[0][0] - scored[1][0] < IOU_MARGIN:
            continue
        out[id(p)] = (scored[0][1], scored[0][2])
    return out


def name_people(cam, people, config, ha, session=None, now_ts=None):
    """Names for the people about to be alerted on, in a stable order.

    Records `face` and `face_score` on each matched prediction.
    """
    if not people or not wanted(config, ha):
        return []
    base_url = config["frigate"]["url"] if "frigate" in config else None
    camera = frigate_lpr.frigate_camera_name(cam)
    if not base_url or not camera:
        return []
    faces = fetch_recent_faces(base_url, camera, now_ts or time.time(), session)
    matched = match(people, faces)
    names = []
    for p in people:
        got = matched.get(id(p))
        if got:
            p["face"], p["face_score"] = got
            if got[0] not in names:
                names.append(got[0])
    if names:
        logger.info("%s: Frigate recognised %s", cam.name, ", ".join(
            "%s %.2f" % matched[id(p)] for p in people if id(p) in matched))
    return names
