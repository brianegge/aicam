"""Tests for the Frigate motion trigger in main.py."""

from unittest import mock

import pytest

pytest.importorskip("cv2")

import main


class _Cam:
    def __init__(self, name="peach tree"):
        self.name = name
        self.motion_pending = False


class _Client:
    def __init__(self, cams):
        self._aicam_frigate_cams = cams
        self.subscribed = []

    def subscribe(self, topic):
        self.subscribed.append(topic)

    def publish(self, *a, **kw):
        pass


def test_motion_on_queues_the_camera():
    cam = _Cam()
    main._handle_frigate_motion(_Client({"peach_tree": cam}), "peach_tree", b"ON")
    assert cam.motion_pending is True


def test_motion_off_does_not_queue():
    cam = _Cam()
    main._handle_frigate_motion(_Client({"peach_tree": cam}), "peach_tree", b"OFF")
    assert cam.motion_pending is False


def test_unknown_camera_is_ignored():
    cam = _Cam()
    client = _Client({"peach_tree": cam})
    main._handle_frigate_motion(client, "not_a_camera", b"ON")
    assert cam.motion_pending is False


def test_payload_is_tolerant_of_whitespace_and_case():
    cam = _Cam()
    main._handle_frigate_motion(_Client({"peach_tree": cam}), "peach_tree", b" on\n")
    assert cam.motion_pending is True


def test_undecodable_payload_does_not_raise():
    cam = _Cam()
    main._handle_frigate_motion(_Client({"peach_tree": cam}), "peach_tree", b"\xff\xfe")
    assert cam.motion_pending is False


def test_on_message_routes_motion_without_touching_flag_path():
    """A motion message must not fall through into the flag handler.

    The flag path expects aicam/{cam}/flag_*/set and would otherwise try to
    read parts[1] as an aicam camera name.
    """
    cam = _Cam()
    client = _Client({"peach_tree": cam})
    msg = mock.Mock()
    msg.topic = "frigate/peach_tree/motion"
    msg.payload = b"ON"
    main.on_message(client, None, msg)
    assert cam.motion_pending is True


def test_on_connect_subscribes_only_when_frigate_cameras_exist():
    with mock.patch.object(main, "publish_discovery"):
        client = _Client({"peach_tree": _Cam()})
        client._reconnect_deadline = object()
        main.on_connect(client, None, {}, 0)
        assert "frigate/+/motion" in client.subscribed

        bare = _Client({})
        bare._reconnect_deadline = object()
        main.on_connect(bare, None, {}, 0)
        assert "frigate/+/motion" not in bare.subscribed


def test_repeat_motion_while_pending_is_idempotent():
    """Frigate re-publishes ON during a long episode; that must not stack up."""
    cam = _Cam()
    client = _Client({"peach_tree": cam})
    for _ in range(5):
        main._handle_frigate_motion(client, "peach_tree", b"ON")
    assert cam.motion_pending is True


def test_model_files_names_what_is_actually_running(tmp_path):
    """A provisional exclusion expires against this set, so it has to be right."""
    from configparser import ConfigParser
    config = ConfigParser()
    config.read_dict({
        "color-model": {"onnx": "/Users/claw/aicam-models/ipcams_v32_yolo11m_608.onnx"},
        "vehicle-model": {"onnx": "/Users/claw/aicam-models/packages_vehicles_yolo11s.onnx"},
    })
    assert main.model_files(config) == ["ipcams_v32_yolo11m_608.onnx",
                                        "packages_vehicles_yolo11s.onnx"]


def test_model_files_copes_with_no_grey_model():
    """There has been no [grey-model] since 2026-09-11."""
    from configparser import ConfigParser
    config = ConfigParser()
    config.read_dict({"color-model": {"onnx": "a.onnx"}})
    assert main.model_files(config) == ["a.onnx"]


def test_model_labels_maps_each_model_to_its_classes():
    from configparser import ConfigParser
    config = ConfigParser()
    config.read_dict({"color-model": {"onnx": "/m/ipcams.onnx"},
                      "vehicle-model": {"onnx": "/m/pv.onnx"}})
    assert main.model_labels(config, ["dog", "person"], ["package", "vehicle"]) == {
        "ipcams.onnx": {"dog", "person"}, "pv.onnx": {"package", "vehicle"}}


def test_discovery_publishes_the_count_as_it_stands():
    """It runs on every reconnect; a 0 here is what Home Assistant then read
    back after each of its own restarts, with the car still parked outside."""
    from configparser import ConfigParser
    from types import SimpleNamespace
    published = {}
    cam = SimpleNamespace(name="garage-l", ha_name="garage-l", mqtt=["vehicle", "person"],
                          counts={"vehicle": 1})
    client = mock.Mock()
    client.publish.side_effect = lambda topic, payload, **kw: published.update({topic: payload})
    client._aicam_discovery_ctx = {"cams": [cam], "dev": {}, "lwt": "aicam/status",
                                   "mqtt_icons": {}, "version": "test",
                                   "config": ConfigParser()}
    main.publish_discovery(client)
    assert published["garage-l/vehicle/count"] == 1
    assert published["garage-l/person/count"] == 0
