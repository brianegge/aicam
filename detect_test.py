"""Tests for the new-object threshold selection, including the dark override,
and for how long a track survives once the detector stops seeing it."""

import configparser
import json
from datetime import datetime, timedelta

import pytest

pytest.importorskip("cv2")

import detect
from detect import label_with_confidence, threshold_for

DEFAULT = 0.7


def _section(pairs):
    config = configparser.ConfigParser()
    config["s"] = pairs
    return config["s"]


def test_falls_back_to_the_detector_default():
    assert threshold_for("vehicle", _section({}), None, DEFAULT) == DEFAULT


def test_uses_the_configured_class_threshold():
    assert threshold_for("dog", _section({"dog": "0.95"}), None, DEFAULT) == 0.95


def test_dark_override_wins():
    """IR glare read as a vehicle up to 0.88 overnight; daytime stays at 0.70."""
    day = _section({"person": "0.80"})
    dark = _section({"vehicle": "0.90"})
    assert threshold_for("vehicle", day, dark, DEFAULT) == 0.90


def test_dark_override_only_applies_to_listed_classes():
    day = _section({"dog": "0.95"})
    dark = _section({"vehicle": "0.90"})
    # dog is not overridden at night, so it keeps its daytime threshold
    assert threshold_for("dog", day, dark, DEFAULT) == 0.95
    # and an unlisted class still falls through to the default
    assert threshold_for("cat", day, dark, DEFAULT) == DEFAULT


def test_no_dark_section_means_daytime_behaviour():
    day = _section({"vehicle": "0.70"})
    assert threshold_for("vehicle", day, None, DEFAULT) == 0.70


def test_dark_override_can_lower_as_well_as_raise():
    day = _section({"person": "0.80"})
    dark = _section({"person": "0.60"})
    assert threshold_for("person", day, dark, DEFAULT) == 0.60


def test_observed_overnight_false_positives_are_all_suppressed():
    """Every overnight vehicle detection on 2026-09-03 was below 0.90."""
    observed_max = 0.88
    dark = _section({"vehicle": "0.90"})
    assert observed_max < threshold_for("vehicle", _section({}), dark, DEFAULT)


# --- durable low-confidence hold -------------------------------------------

from datetime import datetime, timedelta  # noqa: E402

from detect import OBJECT_HOLD_SECONDS, recently_seen  # noqa: E402

NOW = datetime(2026, 9, 3, 13, 0, 0)


def test_unseen_class_is_not_held():
    assert not recently_seen({}, "vehicle", NOW)


def test_just_seen_class_is_held():
    assert recently_seen({"vehicle": NOW}, "vehicle", NOW)


def test_hold_survives_a_run_of_missed_frames():
    """The old cam.objects hold only bridged one frame; a stationary object
    dipping for several consecutive frames broke it."""
    seen = {"vehicle": NOW - timedelta(seconds=30)}
    assert recently_seen(seen, "vehicle", NOW)


def test_hold_expires():
    seen = {"vehicle": NOW - timedelta(seconds=OBJECT_HOLD_SECONDS + 1)}
    assert not recently_seen(seen, "vehicle", NOW)


def test_hold_is_per_class():
    seen = {"vehicle": NOW}
    assert not recently_seen(seen, "person", NOW)


def test_hold_window_is_configurable():
    seen = {"vehicle": NOW - timedelta(seconds=10)}
    assert not recently_seen(seen, "vehicle", NOW, hold_seconds=5)


from detect import HOLD_PROBABILITY, apply_thresholds, track_predictions  # noqa: E402


def _pred(tag, prob, box=(0.1, 0.1, 0.2, 0.2)):
    return {
        "tagName": tag,
        "probability": prob,
        "boundingBox": {
            "left": box[0],
            "top": box[1],
            "width": box[2],
            "height": box[3],
        },
    }


def _thresholds():
    return _section({"vehicle": "0.70"})


def test_over_threshold_is_kept_and_not_marked_held():
    now = datetime.now()
    kept = apply_thresholds(
        [_pred("vehicle", 0.80)], _thresholds(), None, 0.7, {"vehicle": now}, now
    )
    assert len(kept) == 1
    assert "hold_only" not in kept[0]


def test_under_threshold_without_a_hold_is_dropped():
    now = datetime.now()
    kept = apply_thresholds([_pred("vehicle", 0.40)], _thresholds(), None, 0.7, {}, now)
    assert kept == []


def test_under_threshold_with_a_hold_is_kept_but_marked():
    now = datetime.now()
    kept = apply_thresholds(
        [_pred("vehicle", 0.40)], _thresholds(), None, 0.7, {"vehicle": now}, now
    )
    assert len(kept) == 1
    assert kept[0]["hold_only"] is True


def test_below_the_hold_floor_is_dropped_even_with_a_hold():
    now = datetime.now()
    kept = apply_thresholds(
        [_pred("vehicle", HOLD_PROBABILITY - 0.01)],
        _thresholds(),
        None,
        0.7,
        {"vehicle": now},
        now,
    )
    assert kept == []


def _tracked(box=(0.1, 0.1, 0.2, 0.2), age=5):
    p = _pred("vehicle", 0.9, box)
    p["age"] = age
    p["start_time"] = datetime.now()
    p["last_time"] = datetime.now()
    return p


def test_held_detection_sustains_a_matching_track():
    """A parked car dipping under threshold must keep its age, not re-arrive."""
    prev = {"vehicle": [_tracked(age=5)]}
    held = _pred("vehicle", 0.40)
    held["hold_only"] = True
    new_predictions = []
    tracked, unmatched = track_predictions([held], prev, new_predictions)
    assert len(tracked) == 1
    assert unmatched == []
    assert new_predictions == []  # not an arrival
    assert held["age"] == 6


def test_held_detection_matching_nothing_is_discarded():
    """The peach tree bug: two parked cars kept `vehicle` held forever, so
    every stray low-confidence box became a new object and notified."""
    prev = {"vehicle": [_tracked(box=(0.1, 0.1, 0.2, 0.2))]}
    noise = _pred("vehicle", 0.19, box=(0.8, 0.8, 0.05, 0.05))  # nowhere near
    noise["hold_only"] = True
    new_predictions = []
    tracked, unmatched = track_predictions([noise], prev, new_predictions)
    assert tracked == []
    assert unmatched == [noise]
    assert new_predictions == []  # no notification
    assert len(prev["vehicle"]) == 1  # and no new track was started


def _box(left, top, width, height):
    return {"left": left, "top": top, "width": width, "height": height}


def test_the_neighbours_car_is_not_ours():
    """The white car at 13:00 on 2026-11-04, announced as "vehicle 71% in
    front of right garage". Its box bottom was 0.1316 + 0.1124 = 0.2440 and
    the rule asked for < 0.24, so it missed by four thousandths."""
    assert detect.on_the_neighbors_drive(
        _box(0.92390805, 0.13163833, 0.06638497, 0.1124066))


def test_cars_on_our_own_apron_are_not_the_neighbours():
    """Real boxes from garage_left, placed on the property by lpr-enrich's
    ground map. The two highest in frame sit above the old 0.24 line, which
    is why the bottom alone cannot carry this test -- they separate from the
    neighbour horizontally, not vertically."""
    for left, bottom in [(0.398, 0.1954), (0.491, 0.1991), (0.39, 0.2398),
                         (0.525, 0.2444), (0.521, 0.262), (0.622, 0.2852)]:
        box = _box(left, bottom - 0.1, 0.2, 0.1)
        assert not detect.on_the_neighbors_drive(box), (left, bottom)


def test_a_car_low_on_the_right_of_the_apron_is_still_ours():
    """The left test alone would swallow cars parked at the right-hand edge;
    they are far lower in the frame."""
    assert not detect.on_the_neighbors_drive(_box(0.85, 0.5, 0.14, 0.3))


def test_a_survived_gap_is_recorded():
    """The gap a track went unseen and came back from, for choosing the expiry
    rule. The 2026-11-03 garage-l car survived gaps of 11 and 18 minutes while
    parked in plain sight."""
    track = _tracked(age=5)
    track["last_time"] = datetime.now() - timedelta(minutes=11)
    prev = {"vehicle": [track]}
    track_predictions([_pred("vehicle", 0.9)], prev, [])
    assert track["max_gap"] == pytest.approx(660, abs=5)
    assert track["gaps"] == [pytest.approx(660, abs=5)]


def test_one_sweep_is_not_a_gap():
    """Every ordinary match would otherwise append an entry, burying the
    misses that matter under one row per sweep."""
    track = _tracked(age=5)
    track["last_time"] = datetime.now() - timedelta(seconds=10)
    prev = {"vehicle": [track]}
    track_predictions([_pred("vehicle", 0.9)], prev, [])
    assert "gaps" not in track
    assert "max_gap" not in track


def test_recorded_gaps_are_bounded_but_the_max_is_not():
    """A track parked for days must not grow one list entry per miss; the
    longest gap it survived still has to keep rising."""
    track = _tracked(age=5)
    track["gaps"] = [100] * detect.MAX_RECORDED_GAPS
    track["max_gap"] = 100.0
    track["last_time"] = datetime.now() - timedelta(minutes=30)
    prev = {"vehicle": [track]}
    track_predictions([_pred("vehicle", 0.9)], prev, [])
    assert len(track["gaps"]) == detect.MAX_RECORDED_GAPS
    assert track["max_gap"] == pytest.approx(1800, abs=5)


def test_over_threshold_detection_matching_nothing_is_a_real_arrival():
    """The drop must not suppress genuine arrivals."""
    prev = {"vehicle": [_tracked(box=(0.1, 0.1, 0.2, 0.2))]}
    arrival = _pred("vehicle", 0.85, box=(0.8, 0.8, 0.1, 0.1))
    new_predictions = []
    tracked, unmatched = track_predictions([arrival], prev, new_predictions)
    assert unmatched == []
    assert new_predictions == [arrival]
    assert arrival["age"] == 0
    assert len(prev["vehicle"]) == 2


# --- confidence in the alert text ---------------------------------------

def _p(tag, prob):
    return {"tagName": tag, "probability": prob}


def test_the_alert_carries_the_score_that_triggered_it():
    """The swing false positive acquired at 0.510 against a 0.45 threshold."""
    assert label_with_confidence(
        {"deer"}, [_p("deer", 0.510)]) == "deer 51%"


def test_the_highest_score_per_class_is_the_one_reported():
    """Several boxes of one class; the alert fired on the best of them."""
    out = label_with_confidence(
        {"deer"}, [_p("deer", 0.31), _p("deer", 0.76), _p("deer", 0.52)])
    assert out == "deer 76%"


def test_several_classes_are_listed_in_a_stable_order():
    out = label_with_confidence(
        {"deer", "dog"}, [_p("dog", 0.93), _p("deer", 0.51)])
    assert out == "deer 51%,dog 93%"


def test_predictions_for_other_classes_are_ignored():
    out = label_with_confidence(
        {"deer"}, [_p("deer", 0.51), _p("vehicle", 0.99)])
    assert out == "deer 51%"


def test_a_class_with_no_matching_prediction_still_appears():
    """Never drop an object from the message just because the score is missing."""
    assert label_with_confidence({"deer"}, []) == "deer"
    assert label_with_confidence(
        {"deer"}, [{"tagName": "deer"}]) == "deer 0%"


# --- both opinions in the alert ------------------------------------------

def _pv(tag, prob, label, confidence):
    """A prediction the gate has looked at."""
    return {"tagName": tag, "probability": prob,
            "verified": {"label": label, "confidence": confidence}}


def test_a_disagreement_shows_both_verdicts():
    """play, 2026-09-14: detector dog 0.79, model "deer 0.93, young deer".

    The detector was right. An hour earlier on garage-l it was the other way
    round. Printing one and dropping the other loses what distinguishes them.
    """
    assert label_with_confidence(
        {"dog"}, [_pv("dog", 0.79, "deer", 0.93)]) == "dog 79% (vs deer 93%)"


def test_agreement_is_shown_as_confirmation():
    assert label_with_confidence(
        {"dog"}, [_pv("dog", 0.92, "dog", 0.99)]) == "dog 92% (confirmed 99%)"


def test_an_unverified_class_shows_the_score_alone():
    """Not in the configured classes, or the gate could not be reached."""
    assert label_with_confidence({"deer"}, [_p("deer", 0.51)]) == "deer 51%"


def test_both_are_carried_for_each_class_independently():
    out = label_with_confidence(
        {"dog", "person"},
        [_pv("dog", 0.79, "deer", 0.93), _pv("person", 0.87, "person", 0.95)])
    assert out == "dog 79% (vs deer 93%),person 87% (confirmed 95%)"


def test_a_verdict_without_a_confidence_is_not_printed():
    """Never render "(vs deer None%)"."""
    p = {"tagName": "dog", "probability": 0.79, "verified": {"label": "deer"}}
    assert label_with_confidence({"dog"}, [p]) == "dog 79%"


# --- how long a track survives with no detection -------------------------

def _expiring(age, static=True, last_time=None):
    return {"age": age, "static": static,
            "last_time": last_time or datetime.now()}


def test_expiry_grows_with_age():
    """Something long established is not dropped over a brief gap."""
    assert detect.expiry_minutes(_expiring(0, static=False), 10) == pytest.approx(1.0)
    assert detect.expiry_minutes(_expiring(12, static=False), 10) == pytest.approx(3.0)


def test_expiry_is_capped():
    assert detect.expiry_minutes(_expiring(100000, static=False), 10) == 60


def test_a_track_that_never_moved_survives_longer():
    """The 2026-09-19 lululemon package: age 8, interval 10s, announced
    departed after 2.3 minutes while still plainly sitting there."""
    moving = detect.expiry_minutes(_expiring(8, static=False), 10)
    parked = detect.expiry_minutes(_expiring(8, static=True), 10)
    assert moving == pytest.approx(2.333, abs=0.01)
    assert parked == pytest.approx(9.333, abs=0.01)


def test_a_single_sighting_earns_no_bonus():
    """One sighting has not shown the object is stationary, only that it has
    not yet shown otherwise."""
    assert detect.expiry_minutes(_expiring(1, static=True), 10) == \
        detect.expiry_minutes(_expiring(1, static=False), 10)


def test_the_static_bonus_is_still_capped():
    assert detect.expiry_minutes(_expiring(100000, static=True), 10) == 60


def test_a_track_with_no_static_key_behaves_as_moving():
    """Tracks carried across a restart or built by older code."""
    assert detect.expiry_minutes({"age": 8, "last_time": datetime.now()}, 10) \
        == pytest.approx(2.333, abs=0.01)


# --- deciding that a track has moved -------------------------------------

def _box(left, top, w=0.1, h=0.1):
    return {"left": left, "top": top, "width": w, "height": h}


def test_a_new_track_starts_static_with_an_anchor():
    prev = {}
    new = []
    p = {"tagName": "package", "boundingBox": _box(0.5, 0.5), "probability": 0.9}
    detect.track_predictions([p], prev, new)
    assert p["static"] is True
    assert p["anchor_box"] == _box(0.5, 0.5)


def test_a_stationary_object_stays_static():
    prev = {}
    detect.track_predictions(
        [{"tagName": "package", "boundingBox": _box(0.5, 0.5), "probability": 0.9}],
        prev, [])
    p2 = {"tagName": "package", "boundingBox": _box(0.502, 0.501), "probability": 0.3}
    detect.track_predictions([p2], prev, [])
    assert prev["package"][0]["static"] is True


def test_an_object_that_moves_stops_being_static():
    prev = {}
    detect.track_predictions(
        [{"tagName": "person", "boundingBox": _box(0.5, 0.5, 0.2, 0.2),
          "probability": 0.9}], prev, [])
    moved = {"tagName": "person", "boundingBox": _box(0.558, 0.5, 0.2, 0.2),
             "probability": 0.9}
    detect.track_predictions([moved], prev, [])
    assert prev["person"][0]["static"] is False


def test_a_slow_drift_cannot_creep_past_the_check():
    """Compared against where the track began, not the previous frame --
    otherwise an object crosses the scene while every step looks stationary."""
    prev = {}
    detect.track_predictions(
        [{"tagName": "person", "boundingBox": _box(0.30, 0.5, 0.2, 0.2),
          "probability": 0.9}], prev, [])
    for left in (0.33, 0.36, 0.39, 0.42, 0.45):  # each step matches, the sum does not
        detect.track_predictions(
            [{"tagName": "person", "boundingBox": _box(left, 0.5, 0.2, 0.2),
              "probability": 0.9}], prev, [])
    assert prev["person"][0]["static"] is False


def test_once_moved_it_does_not_become_static_again():
    """A car that parks has still arrived; it must not earn the furniture
    bonus by sitting still afterwards."""
    prev = {}
    detect.track_predictions(
        [{"tagName": "vehicle", "boundingBox": _box(0.100, 0.5, 0.2, 0.2),
          "probability": 0.9}], prev, [])
    detect.track_predictions(
        [{"tagName": "vehicle", "boundingBox": _box(0.158, 0.5, 0.2, 0.2),
          "probability": 0.9}], prev, [])
    for _ in range(5):
        detect.track_predictions(
            [{"tagName": "vehicle", "boundingBox": _box(0.158, 0.5, 0.2, 0.2),
              "probability": 0.9}], prev, [])
    assert prev["vehicle"][0]["static"] is False


def test_a_recognised_courier_is_named_in_the_alert():
    """"person 77%" at 7am is worth much less than "amazon"."""
    p = _pv("person", 0.77, "person", 0.99)
    p["verified"]["courier"] = "amazon"
    assert label_with_confidence({"person"}, [p]) == \
        "person 77% (confirmed 99%, amazon)"


def test_a_person_with_no_service_reads_as_before():
    assert label_with_confidence(
        {"person"}, [_pv("person", 0.9, "person", 0.99)]) == \
        "person 90% (confirmed 99%)"


# --- per-camera thresholds ---------------------------------------------------

def test_a_cameras_own_threshold_wins_over_the_global_one():
    """The UPS parcel of 2026-09-23 was boxed correctly on the front entry at
    0.723 against a global package bar of 0.80, and never announced. The bar
    is right for the lawns, where the class has nothing to find."""
    day = _section({"package": "0.80"})
    mine = _section({"package": "0.60"})
    assert threshold_for("package", day, None, DEFAULT) == 0.80
    assert threshold_for("package", day, None, DEFAULT, mine) == 0.60


def test_a_cameras_own_threshold_wins_over_the_dark_override():
    """It is the narrower statement of the two: this class, on this camera."""
    day = _section({"vehicle": "0.70"})
    dark = _section({"vehicle": "0.90"})
    mine = _section({"vehicle": "0.95"})
    assert threshold_for("vehicle", day, dark, DEFAULT, mine) == 0.95


def test_a_camera_that_says_nothing_about_a_class_changes_nothing():
    day = _section({"package": "0.80"})
    mine = _section({"person": "0.40"})
    assert threshold_for("package", day, None, DEFAULT, mine) == 0.80
    assert threshold_for("package", day, None, DEFAULT, None) == 0.80


def test_the_parcel_survives_on_the_camera_that_lowered_the_bar():
    now = datetime.now()
    package = _pred("package", 0.723)
    globals_ = _section({"package": "0.80"})
    assert apply_thresholds([package], globals_, None, 0.7, {}, now) == []
    kept = apply_thresholds([package], globals_, None, 0.7, {}, now,
                            _section({"package": "0.60"}))
    assert len(kept) == 1 and "hold_only" not in kept[0]


def test_publish_vehicles_sends_every_vehicle_box_under_the_frigate_camera():
    """lpr-enrich asks this, not Frigate, whether a parked car is still there."""
    from unittest import mock as _mock
    import detect as _detect
    cam = _mock.Mock(vehicle_check=True, frigate_name="garage")
    preds = [
        {"tagName": "vehicle", "probability": 0.931,
         "boundingBox": {"left": 0.64, "top": 0.1, "width": 0.36, "height": 0.83},
         "ignore": "static"},
        {"tagName": "person", "probability": 0.9,
         "boundingBox": {"left": 0.1, "top": 0.1, "width": 0.1, "height": 0.3}},
        {"tagName": "vehicle_road", "probability": 0.8,
         "boundingBox": {"left": 0.0, "top": 0.0, "width": 0.1, "height": 0.1}},
    ]
    _detect.publish_vehicles(cam, preds)
    topic, payload = cam.publish.call_args[0]
    assert topic == "aicam/vehicles/garage" and cam.publish.call_args[1] == {"retain": True}
    body = json.loads(payload)
    assert body["camera"] == "garage" and body["ts"] > 0
    assert body["vehicles"] == [{"box": [0.64, 0.1, 0.36, 0.83], "score": 0.931}]


def test_publish_vehicles_is_silent_for_a_camera_without_vehicle_checks():
    from unittest import mock as _mock
    import detect as _detect
    cam = _mock.Mock(vehicle_check=False, frigate_name="play")
    _detect.publish_vehicles(cam, [])
    cam.publish.assert_not_called()


# --- held sightings -------------------------------------------------------------

class _HeldCam:
    name = "peach tree"
    is_file = False


def test_where_keeps_each_cameras_wording():
    cam = _HeldCam()
    assert detect.where(cam, "raccoon 87%") == "raccoon 87% near peach tree"
    cam.name = "shed"
    assert detect.where(cam, "dog 90%") == "dog 90% in front of garage"


def test_a_held_track_keeps_its_frame_and_saves_it(tmp_path):
    from PIL import Image
    frame = Image.new("RGB", (64, 36))
    held = {"tagName": "raccoon", "unconfirmed": True}
    plain = {"tagName": "person"}
    now = datetime(2026, 10, 9, 2, 26, 25)
    detect.hold_new_tracks(_HeldCam(), [held, plain], frame, frame, str(tmp_path), now)
    assert held["held_at"] == now and held["held_image"] is not frame
    assert "held_image" not in plain
    saved = list(tmp_path.glob("*-peach_tree-raccoon-held.jpg"))
    assert len(saved) == 1


def test_announcing_a_held_track_sends_its_own_frame(monkeypatch):
    sent = []
    monkeypatch.setattr(detect, "notify",
                        lambda cam, msg, image, preds, *a, **k: sent.append((msg, image)))
    track = {"tagName": "raccoon", "probability": 0.87,
             "start_time": datetime.now() - timedelta(seconds=11),
             "held_image": "frame-0.87", "held_original": "raw"}
    detect.announce_held(_HeldCam(), track, None, None, "grey")
    assert sent == [("raccoon 87% near peach tree, 11s earlier", "frame-0.87")]
    assert "held_image" not in track


def test_parked_cars_are_not_named_in_an_animal_alert():
    """04:03 on 2026-10-15: "cat 97%,vehicle 92% in garage"."""
    cat = {"tagName": "cat", "probability": 0.97}
    parked = {"tagName": "vehicle", "probability": 0.92, "iou": 1.0, "priority": -4}
    arriving = {"tagName": "vehicle", "probability": 0.9}
    assert detect.alert_text_predictions([cat, parked]) == [cat]
    assert detect.alert_text_predictions([cat, parked, arriving]) == [cat, arriving]
    assert detect.alert_text_predictions([parked]) == [parked]


def test_a_borderline_person_on_hold_is_not_counted():
    """2026-10-20: the play camera's umbrella, "person" 0.66, held and never
    alerted, still turned on binary_sensor.person_outside."""
    from confirm import MovementGate
    gate = MovementGate({"dog"}, second_frame={"person": 0.75})
    assert not detect.counted({"tagName": "person", "unconfirmed": True}, gate)
    assert detect.counted({"tagName": "person"}, gate)
    assert detect.counted({"tagName": "dog", "unconfirmed": True}, gate)
    assert detect.counted({"tagName": "person", "unconfirmed": True}, None)


# --- a track kept alive by holds alone ---------------------------------------

def _held(prob=0.16):
    p = _pred("vehicle", prob)
    p["hold_only"] = True
    return p


def test_a_hold_bridges_a_short_dip():
    track = _tracked(age=5)
    track["last_strong"] = datetime.now() - timedelta(seconds=30)
    prev = {"vehicle": [track]}
    tracked, unmatched = track_predictions([_held()], prev, [])
    assert len(tracked) == 1 and unmatched == []


def test_noise_alone_cannot_keep_a_departed_car_tracked():
    """2026-11-26: a one-frame 0.71 'vehicle' on the empty right garage bay,
    when the house door opened and the lights came on at 08:55, lived on
    0.15-0.16 for 35 minutes because the Mach-E in the left bay kept the
    class 'recently seen'."""
    track = _tracked(age=140)
    track["last_strong"] = datetime.now() - timedelta(seconds=detect.HOLD_ONLY_SECONDS + 60)
    prev = {"vehicle": [track]}
    new = []
    tracked, unmatched = track_predictions([_held()], prev, new)
    assert tracked == []
    assert len(unmatched) == 1 and new == []
    assert track["age"] == 140  # not refreshed, so it expires


def test_a_strong_detection_resets_the_hold_clock():
    track = _tracked(age=5)
    track["last_strong"] = datetime.now() - timedelta(hours=2)
    prev = {"vehicle": [track]}
    track_predictions([_pred("vehicle", 0.9)], prev, [])
    assert (datetime.now() - track["last_strong"]).total_seconds() < 5
    tracked, _ = track_predictions([_held()], prev, [])
    assert len(tracked) == 1


# --- parked vehicles the detector loses -----------------------------------

SPOT = {"left": 0.80, "top": 0.16, "width": 0.10, "height": 0.18}
ELSEWHERE = {"left": 0.30, "top": 0.40, "width": 0.20, "height": 0.25}


def _car(box=SPOT, last_seen_min=0.0, started_min=300.0, age=200, static=True,
         tag="vehicle"):
    now = datetime.now()
    return {"tagName": tag, "boundingBox": dict(box), "age": age, "static": static,
            "start_time": now - timedelta(minutes=started_min),
            "last_time": now - timedelta(minutes=last_seen_min)}


def test_a_parked_car_the_detector_lost_still_counts():
    """2026-12-30: the snow-covered car by the shed, lost for 100 minutes."""
    car = _car(last_seen_min=100)
    detect.mark_moved_off([car])
    assert detect.parked_unseen([car], set()) == [car]
    assert detect.track_expiry_minutes(car, 10, dark=True) > 100


def test_daylight_keeps_the_usual_expiry():
    car = _car(last_seen_min=10)
    assert detect.track_expiry_minutes(car, 10, dark=False) == detect.expiry_minutes(car, 10)


def test_a_parked_car_on_screen_is_not_counted_twice():
    car = _car()
    assert detect.parked_unseen([car], {id(car)}) == []


def test_a_second_box_on_the_same_car_is_not_a_second_car():
    car = _car(last_seen_min=5)
    double = _car(box=dict(SPOT, height=0.10), started_min=0.1, age=0)
    detect.mark_moved_off([car, double])
    assert "moved_off" not in car
    assert detect.parked_unseen([car, double], {id(double)}) == []


@pytest.mark.parametrize("car", [
    _car(age=3), _car(static=False), _car(tag="person")])
def test_only_established_still_vehicles_are_held(car):
    assert detect.parked_unseen([car], set()) == []


def test_a_car_that_drives_off_stops_counting_and_stays_gone():
    car = _car(last_seen_min=0.5)
    leaving = _car(box=ELSEWHERE, last_seen_min=0, started_min=0.3, age=0)
    detect.mark_moved_off([car, leaving])
    assert detect.parked_unseen([car, leaving], {id(leaving)}) == []
    # The leaving track expires first; the parked one must not come back.
    detect.mark_moved_off([car])
    assert detect.parked_unseen([car], set()) == []
    assert detect.track_expiry_minutes(car, 10, dark=True) <= 60


def test_a_later_arrival_does_not_evict_the_parked_car():
    car = _car(last_seen_min=30)
    visitor = _car(box=ELSEWHERE, started_min=0.1, age=0)
    detect.mark_moved_off([car, visitor])
    assert detect.parked_unseen([car, visitor], {id(visitor)}) == [car]


def test_seeing_the_car_in_its_spot_again_clears_moved_off():
    car = _car(last_seen_min=5)
    car["moved_off"] = True
    again = {"tagName": "vehicle", "boundingBox": dict(SPOT), "probability": 0.9}
    pairs, _ = detect.track_predictions([again], {"vehicle": [car]}, [])
    assert pairs[0][1] is car
    assert "moved_off" not in car


# --- one box per track per frame -------------------------------------------
# garage-r, overnight: the detector put a tight box and a wide one on the same
# car at the top edge of the frame. They overlap too little for NMS to merge
# them, both matched the car's track, and the camera counted two cars.

GARAGE_R_TIGHT = (0.23, 0.001, 0.099, 0.125)
GARAGE_R_WIDE = (0.23, 0.001, 0.18, 0.125)


def _held_pred(prob, box):
    p = _pred("vehicle", prob, box)
    p["hold_only"] = True
    return p


def test_a_second_box_on_a_tracked_car_is_dropped_not_counted():
    car = _tracked(box=GARAGE_R_TIGHT, age=495)
    prev = {"vehicle": [car]}
    tight = _pred("vehicle", 0.50, GARAGE_R_TIGHT)
    wide = _held_pred(0.22, GARAGE_R_WIDE)
    new = []
    tracked, dropped = track_predictions([wide, tight], prev, new)  # weaker first
    assert tracked == [(tight, car)]
    assert dropped == [wide]
    assert car["age"] == 496  # aged once, not twice
    assert new == [] and prev["vehicle"] == [car]


def test_a_second_box_over_threshold_does_not_start_a_track_either():
    car = _tracked(box=GARAGE_R_TIGHT)
    prev = {"vehicle": [car]}
    tight = _pred("vehicle", 0.80, GARAGE_R_TIGHT)
    wide = _pred("vehicle", 0.75, GARAGE_R_WIDE)
    new = []
    tracked, dropped = track_predictions([tight, wide], prev, new)
    assert tracked == [(tight, car)]
    assert dropped == [wide]
    assert new == []


def test_two_boxes_on_a_new_car_start_one_track():
    prev = {}
    tight = _pred("vehicle", 0.80, GARAGE_R_TIGHT)
    wide = _pred("vehicle", 0.75, GARAGE_R_WIDE)
    new = []
    tracked, dropped = track_predictions([wide, tight], prev, new)
    assert new == [tight]
    assert dropped == [wide]
    assert prev["vehicle"] == [tight]


def test_two_parked_cars_each_keep_their_own_track():
    a = _tracked(box=(0.1, 0.5, 0.2, 0.2), age=40)
    b = _tracked(box=(0.6, 0.5, 0.2, 0.2), age=40)
    prev = {"vehicle": [a, b]}
    pa = _pred("vehicle", 0.6, (0.1, 0.5, 0.2, 0.2))
    pb = _pred("vehicle", 0.9, (0.6, 0.5, 0.2, 0.2))
    tracked, dropped = track_predictions([pa, pb], prev, [])
    assert sorted(id(t) for _, t in tracked) == sorted([id(a), id(b)])
    assert dropped == []
    assert a["age"] == 41 and b["age"] == 41


def test_a_box_takes_the_unclaimed_track_it_also_overlaps():
    # Two tracks close together; the strong box takes the one it overlaps
    # most, and the weaker box still has the other.
    left = _tracked(box=(0.30, 0.5, 0.20, 0.2))
    right = _tracked(box=(0.34, 0.5, 0.20, 0.2))
    prev = {"vehicle": [left, right]}
    strong = _pred("vehicle", 0.9, (0.34, 0.5, 0.20, 0.2))
    weak = _pred("vehicle", 0.6, (0.31, 0.5, 0.20, 0.2))
    tracked, dropped = track_predictions([weak, strong], prev, [])
    assert (strong, right) in tracked
    assert (weak, left) in tracked
    assert dropped == []
