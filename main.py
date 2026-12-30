#!/usr/bin/env python3
import argparse
import asyncio
import concurrent.futures
import configparser
import faulthandler
import json
import logging
import os
import pathlib
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta
from timeit import default_timer as timer
from typing import Any, Dict

import paho.mqtt.client as paho
import requests
import sdnotify

from camera import Camera, set_model_input_sizes
from excludes import load as load_excludes
from excludes import signature as exclude_signature
from detect import detect
from frigate_lpr import frigate_camera_name
from homeassistant import HomeAssistant
from logsetup import setup_syslog
from utils import cleanup

log: logging.Logger = logging.getLogger("aicam")
mlog: logging.Logger = logging.getLogger("mqtt")
kill_now: bool = False

DEVICE_ID = "aicam"
DEVICE_NAME = "AI Camera Detector"


# How long a false positive keeps firing after the tap that silenced it. One
# sweep is ~3 s, so this is a handful of frames, and the check is a stat of a
# dozen small files.
EXCLUDES_RELOAD_SECONDS = 10


def model_files(config):
    """Basenames of the model files aicam is running right now."""
    found = set()
    for section in ("color-model", "grey-model", "vehicle-model"):
        if config.has_section(section) and config.has_option(section, "onnx"):
            found.add(os.path.basename(config[section]["onnx"]))
    return sorted(found)


def model_labels(config, labels, vehicle_labels):
    """{model basename: set of class names it produces}, for excludes._stale."""
    found = {}
    for section, names in (("color-model", labels), ("grey-model", labels),
                           ("vehicle-model", vehicle_labels)):
        if config.has_section(section) and config.has_option(section, "onnx"):
            found.setdefault(os.path.basename(config[section]["onnx"]), set()).update(names)
    return found


def get_version() -> str:
    try:
        return subprocess.check_output(
            ["git", "describe", "--always", "--dirty"],
            cwd=os.path.dirname(__file__),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def device_info(version: str) -> dict:
    return {
        "identifiers": [DEVICE_ID],
        "name": DEVICE_NAME,
        "manufacturer": "aicam",
        "model": "Jetson Nano Detector",
        "sw_version": version,
    }


def mqtt_publish(client: paho.Client, topic: str, payload: Any, **kwargs: Any) -> None:
    """Publish to MQTT, tolerating short disconnects."""
    try:
        client.publish(topic, payload, **kwargs)
    except Exception:
        mlog.warning("MQTT publish failed (topic=%s), will retry on reconnect", topic)


def on_publish(client: paho.Client, userdata: Any, mid: int) -> None:
    mlog.debug("on_publish({},{})".format(userdata, mid))


def announce_offline(client, lwt):
    """Mark aicam offline before a clean disconnect, which never fires the will.

    The counts are retained, and "online" beside them would make the last ones
    look live for as long as aicam stays down.
    """
    try:
        client.publish(lwt, "offline", qos=0, retain=True).wait_for_publish(timeout=2)
    except Exception:
        log.warning("Could not publish %s offline before disconnecting", lwt)


def publish_discovery(client: paho.Client) -> None:
    """Publish HA MQTT discovery configs and initial retained state.

    Called on every (re)connect so the broker's retained store self-heals
    after a broker restart or retained-message loss. No-op until main()
    has attached the discovery context to the client.
    """
    ctx = getattr(client, "_aicam_discovery_ctx", None)
    if ctx is None:
        return
    cams = ctx["cams"]
    dev = ctx["dev"]
    lwt = ctx["lwt"]
    mqtt_icons = ctx["mqtt_icons"]
    version = ctx["version"]
    config = ctx["config"]

    mqtt_publish(client,
        f"homeassistant/sensor/{DEVICE_ID}-version/config",
        json.dumps(
            {
                "name": "Version",
                "state_topic": f"{DEVICE_ID}/version",
                "uniq_id": f"{DEVICE_ID}-version",
                "availability_topic": lwt,
                "icon": "mdi:tag",
                "entity_category": "diagnostic",
                "device": dev,
            }
        ),
        retain=True,
    )
    mqtt_publish(client, f"{DEVICE_ID}/version", version, retain=True)

    mqtt_publish(client,
        f"homeassistant/sensor/{DEVICE_ID}-status/config",
        json.dumps(
            {
                "name": "Status",
                "state_topic": f"{DEVICE_ID}/device_status",
                "uniq_id": f"{DEVICE_ID}-status",
                "availability_topic": lwt,
                "icon": "mdi:information-outline",
                "entity_category": "diagnostic",
                "device": dev,
            }
        ),
        retain=True,
    )
    mqtt_publish(client, f"{DEVICE_ID}/device_status", "running", retain=True)

    mqtt_publish(client,
        f"homeassistant/sensor/{DEVICE_ID}-cameras/config",
        json.dumps(
            {
                "name": "Camera Count",
                "state_topic": f"{DEVICE_ID}/camera_count",
                "uniq_id": f"{DEVICE_ID}-cameras",
                "availability_topic": lwt,
                "icon": "mdi:camera",
                "entity_category": "diagnostic",
                "device": dev,
            }
        ),
        retain=True,
    )
    mqtt_publish(client, f"{DEVICE_ID}/camera_count", len(cams), retain=True)

    for cam in cams:
        mqtt_publish(client,
            f"homeassistant/binary_sensor/show-{cam.ha_name}/config",
            json.dumps(
                {
                    "name": f"Show {cam.name}".title(),
                    "state_topic": f"{cam.ha_name}/show",
                    "device_class": "occupancy",
                    "uniq_id": f"show-{cam.ha_name}",
                    "availability_topic": lwt,
                    "native_value": "boolean",
                    "payload_off": False,
                    "payload_on": True,
                    "device": dev,
                }
            ),
            retain=True,
        )
        mqtt_publish(client, f"{cam.ha_name}/show", False, retain=True)
        for item in cam.mqtt:
            mqtt_publish(client,
                f"homeassistant/sensor/{cam.ha_name}-{item}/config",
                json.dumps(
                    {
                        "name": f"{cam.name} {item} Count".title(),
                        "state_topic": f"{cam.ha_name}/{item}/count",
                        "state_class": "measurement",
                        "uniq_id": f"{cam.ha_name}-{item}",
                        "availability_topic": lwt,
                        "icon": mqtt_icons.get(item, f"mdi:{item}"),
                        "native_value": "int",
                        "device": dev,
                    }
                ),
                retain=True,
            )
            # The count as it stands, not 0: this also runs on every reconnect,
            # and detect() only publishes a count when it changes, so a 0 here
            # was what Home Assistant read back after each of its restarts.
            # Nothing at all before the first sweep has counted: on a restart
            # this runs first, and a 0 then the real count is a rise from 0 --
            # the false arrival the retained counts are there to prevent. The
            # first sweep always publishes (cam.counts starts empty).
            if item in cam.counts:
                mqtt_publish(client, f"{cam.ha_name}/{item}/count",
                             cam.counts[item], retain=True)
        # Publish flag buttons for Roboflow review
        if "roboflow" in config:
            for flag_type, flag_label, flag_icon in [
                ("flag_vehicle", "Flag Vehicle/Package", "mdi:car-alert"),
                ("flag_detection", "Flag Detection", "mdi:alert-circle-outline"),
            ]:
                mqtt_publish(client,
                    f"homeassistant/button/{DEVICE_ID}-{cam.ha_name}-{flag_type}/config",
                    json.dumps(
                        {
                            "name": f"{cam.name} {flag_label}".title(),
                            "command_topic": f"{DEVICE_ID}/{cam.ha_name}/{flag_type}/set",
                            "uniq_id": f"{DEVICE_ID}-{cam.ha_name}-{flag_type}",
                            "availability_topic": lwt,
                            "icon": flag_icon,
                            "device": dev,
                        }
                    ),
                    retain=True,
                )


def on_connect(client: paho.Client, userdata: Any, flags: Dict, rc: int) -> None:
    mlog.info("mqtt connected")
    client._reconnect_deadline = None
    client.publish("aicam/status", "online", retain=True)
    # Subscribe to flag button command topics
    client.subscribe(f"{DEVICE_ID}/+/flag_vehicle/set")
    client.subscribe(f"{DEVICE_ID}/+/flag_detection/set")
    # Frigate motion, when the snapshot URLs name Frigate streams. Resubscribed
    # on every reconnect, same as the flag topics.
    if getattr(client, "_aicam_frigate_cams", None):
        client.subscribe("frigate/+/motion")
        mlog.info(
            "subscribed to frigate/+/motion for %d cameras",
            len(client._aicam_frigate_cams),
        )
    publish_discovery(client)


def on_disconnect(client: paho.Client, userdata: Any, rc: int) -> None:
    if rc == 0:
        mlog.info("mqtt disconnected cleanly")
        return
    mlog.warning("mqtt disconnected unexpectedly, reason=%s. Will retry for 5 minutes.", rc)
    client._reconnect_deadline = time.monotonic() + 300


def _handle_frigate_motion(
    client: paho.Client, frigate_name: str, payload: bytes
) -> None:
    """Frigate saw motion: look at that camera now, not at its next slot.

    Frigate evaluates motion on every decoded frame (~5 fps), so this lands
    within a fraction of a second against a 10 s polling interval.

    It is only a trigger. The payload is a bare ON/OFF with no boxes, and
    Frigate's own object model tracks COCO classes (person, car, truck, dog,
    cat) which contain no deer, coyote, fox or raccoon -- the animals this
    detector exists to classify. So aicam still fetches the frame and runs its
    own models; Frigate is just telling it when to bother.

    The interval sweep is deliberately left running underneath. Motion goes OFF
    once an animal settles, and the tracking in detect.py needs regular
    re-observation to hold a low-confidence object on one track rather than
    ageing it out and announcing it again as a fresh arrival.
    """
    try:
        state = payload.decode("utf-8", "replace").strip().upper()
    except Exception:
        return
    if state != "ON":
        return
    cam = getattr(client, "_aicam_frigate_cams", {}).get(frigate_name)
    if cam is None:
        return
    if not cam.motion_pending:
        cam.motion_pending = True
        mlog.info("frigate motion on %s, queued for immediate check", cam.name)


def on_message(
    client: paho.Client, userdata: Any, msg: paho.MQTTMessage
) -> None:
    """Handle MQTT button presses for flagging images for Roboflow review."""
    parts = msg.topic.split("/")
    # Checked before the log line below: motion is high-volume next to button
    # presses, and logging every message would bury everything else.
    if len(parts) == 3 and parts[0] == "frigate" and parts[2] == "motion":
        _handle_frigate_motion(client, parts[1], msg.payload)
        return
    mlog.info("on_message: %s = %s", msg.topic, msg.payload)
    # Expected topic: aicam/{cam_ha_name}/flag_{model}/set
    if len(parts) != 4 or parts[0] != DEVICE_ID or parts[3] != "set":
        return
    cam_ha_name = parts[1]
    flag_type = parts[2]  # flag_vehicle or flag_detection

    cams_map = getattr(client, "_aicam_cams", {})
    config = getattr(client, "_aicam_config", None)
    cam = cams_map.get(cam_ha_name)
    if cam is None or config is None:
        mlog.warning("Flag request for unknown camera: %s", cam_ha_name)
        return
    if cam.image is None:
        mlog.warning("No image available for %s", cam.name)
        return
    if "roboflow" not in config:
        mlog.warning("No [roboflow] config, cannot flag image")
        return

    try:
        import cv2
        from PIL import Image
        review_dir = os.path.join(config["detector"]["save-path"], "review")
        os.makedirs(review_dir, exist_ok=True)
        review_id = uuid.uuid4().hex[:8]
        review_file = "%s.jpg" % review_id
        review_path = os.path.join(review_dir, review_file)
        if isinstance(cam.image, Image.Image):
            cam.image.save(review_path)
        else:
            cv2.imwrite(review_path, cam.image)

        if flag_type == "flag_vehicle":
            model = "vehicle"
            tags = "vehicle,package"
        else:
            model = "detection"
            tags = ",".join(sorted(cam.mqtt))

        review_port = config["roboflow"].getint("port", 5050)
        upload_url = "http://localhost:%d/upload" % review_port
        resp = requests.post(upload_url, json={
            "file": review_file,
            "model": model,
            "cam": cam.name.replace(" ", "_"),
            "tags": tags,
        }, timeout=30)
        mlog.info("Flag upload for %s/%s: %s %s", cam.name, flag_type, resp.status_code, resp.text)
    except Exception:
        mlog.exception("Failed to flag image for %s", cam.name)


class GracefulKiller:
    def __init__(self) -> None:
        signal.signal(signal.SIGINT, self.exit_gracefully)
        signal.signal(signal.SIGTERM, self.exit_gracefully)

    def exit_gracefully(self, *args: Any) -> None:
        global kill_now
        kill_now = True


def load_model(model_config, labels, use_trt):
    """Build a detector on the backend named by the model's config section.

    `backend` selects how the model's output is decoded — "yolov4" (default,
    the darknet-lineage models) or "ultralytics" (anything retrained on
    claw-mini, which cannot produce a darknet graph). Models can differ, so the
    ipcams models stay on YOLOv4 while a retrained vehicle model does not have
    to.

    Everything is imported lazily: object_detection_rtv4 initializes CUDA at
    import time, so it can only be touched on the Jetson, and onnxruntime is not
    installed there.
    """
    backend = model_config.get("backend", "yolov4").strip().lower()

    if backend == "ultralytics":
        if use_trt:
            raise ValueError(
                "backend=ultralytics has no TensorRT path; run without --trt"
            )
        from ultralytics_detection import ONNXRuntimeUltralyticsObjectDetection

        return ONNXRuntimeUltralyticsObjectDetection(model_config, labels)

    if backend != "yolov4":
        raise ValueError("Unknown backend %r for model %s" % (backend, labels))

    if use_trt:
        from object_detection_rtv4 import ONNXTensorRTv4ObjectDetection

        return ONNXTensorRTv4ObjectDetection(model_config, labels)

    from yolov4_detection import ONNXRuntimeYolov4ObjectDetection

    return ONNXRuntimeYolov4ObjectDetection(model_config, labels)


async def main(options: argparse.Namespace) -> None:
    config: configparser.ConfigParser = configparser.ConfigParser()
    config.read(options.config_file)
    setup_syslog(config)
    ha: HomeAssistant = HomeAssistant(config["homeassistant"])
    detector_config: Dict[str, str] = config["detector"]
    color_model_config: Dict[str, str] = config["color-model"]
    # Optional since 2026-09-11. One combined model replaced the colour/grey
    # specialists, and camera.py no longer produces a single-channel frame, so
    # the grey branch in detect() is unreachable. A config that still defines
    # [grey-model] keeps working; one that omits it reuses the colour model
    # rather than loading 80 MB of ONNX that can never be called.
    grey_model_config = config["grey-model"] if config.has_section("grey-model") else None
    mqtt_icons: Dict[str, str] = config["mqtt_icons"]
    lwt: str = "aicam/status"
    mqtt_client: paho.Client = paho.Client(client_id="aicam")
    mqtt_client.enable_logger(logger=mlog)
    mqtt_client.on_publish = on_publish
    mqtt_client.on_connect = on_connect
    mqtt_client.on_disconnect = on_disconnect
    mqtt_client.on_message = on_message
    mqtt_client.will_set(lwt, payload="offline", qos=0, retain=True)
    mqtt_client.reconnect_delay_set(min_delay=1, max_delay=30)
    mqtt_client._reconnect_deadline = None
    mqtt_config = config["mqtt"]
    mqtt_client.username_pw_set(mqtt_config["user"], mqtt_config["password"])
    # connect_async queues the connection; loop_start (below, after the
    # discovery ctx is attached) actually performs the connect and processes
    # CONNACK. This guarantees the first on_connect fires with ctx in place
    # so publish_discovery() can do its work, instead of no-op'ing because
    # the network thread raced ahead of the ctx assignment.
    mqtt_client.connect_async(mqtt_config["host"], mqtt_config.getint("port", 1883), keepalive=60)

    # Load labels
    with open(detector_config["labelfile-path"], "r") as f:
        labels = [line.strip() for line in f.readlines()]
    vehicle_labels = []
    if "vehicle-labelfile-path" in detector_config:
        with open(detector_config["vehicle-labelfile-path"], "r") as f:
            vehicle_labels = [line.strip() for line in f.readlines()]
    # open static exclusion
    #
    # Two sources: the legacy excludes.json, and excludes/ where each exclusion
    # is a yaml paired with the frame that caused it. The pair is what makes an
    # exclusion reviewable -- recheck_excludes.py replays those frames through
    # the current model and says which are no longer needed.
    # The models are part of it: a provisional exclusion written from a phone
    # tap names the model set it was created against and stops applying when
    # that changes, so a retrain automatically puts the blind spot back on
    # trial. The auto dir is outside the checkout on purpose -- a deploy's
    # `git stash -u` once swept every untracked file in it.
    models = model_files(config)
    labels_by_model = model_labels(config, labels, vehicle_labels)
    excludes_file = detector_config.get("excludes-file")
    excludes_dir = detector_config.get("excludes-dir", "excludes")
    excludes_auto_dir = detector_config.get(
        "excludes-auto-dir",
        os.path.join(detector_config["save-path"], "excludes-auto"))
    excludes = load_excludes(excludes_file, excludes_dir, excludes_auto_dir, models,
                             labels_by_model)
    excludes_sig = exclude_signature(excludes_dir, excludes_auto_dir)
    excludes_checked = 0.0
    # make dirs
    static_dir = os.path.join(config["detector"]["save-path"], "static")
    pathlib.Path(static_dir).mkdir(parents=True, exist_ok=True)

    sd = sdnotify.SystemdNotifier()
    sd.notify("STATUS=Loading color model")
    color_model = load_model(color_model_config, labels, options.trt)
    if grey_model_config is None:
        grey_model = color_model
    else:
        sd.notify("STATUS=Loading grey model")
        grey_model = load_model(grey_model_config, labels, options.trt)
    sd.notify("STATUS=Loading vehicle/packages model")
    vehicle_model = load_model(config["vehicle-model"], vehicle_labels, options.trt)
    set_model_input_sizes(color_model, vehicle_model)
    sd.notify("STATUS=Loaded models")

    blueiris_url = config.get("blueiris", "url", fallback=None)
    blueiris_only = detector_config.getboolean("blueiris-only", False)
    cams = []
    i = 0
    while "cam%d" % i in config.sections():
        cams.append(
            Camera(config["cam%d" % i], excludes.get(config["cam%d" % i]["name"], {}), mqtt_client, blueiris_url, blueiris_only)
        )
        i += 1
    log.info("Configured %i cams" % i)
    async_cameras = len(list(filter(lambda cam: cam.capture_async, cams)))
    # async_cameras = 4
    log.info("%i async workers" % async_cameras)
    if async_cameras > 0 and not options.sync:
        async_pool = concurrent.futures.ThreadPoolExecutor(max_workers=async_cameras)
    else:
        async_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    version = get_version()
    dev = device_info(version)

    # Store references for on_message handler
    mqtt_client._aicam_cams = {cam.ha_name: cam for cam in cams}
    mqtt_client._aicam_config = config
    # Frigate stream name -> camera, for the motion trigger. Empty when the
    # snapshot URLs are not Frigate/go2rtc ones (frigate_camera_name reads the
    # ?src= parameter), which is how this degrades to plain polling on a
    # Blue Iris host without a config switch.
    mqtt_client._aicam_frigate_cams = {}
    for cam in cams:
        frigate_name = frigate_camera_name(cam)
        if frigate_name:
            mqtt_client._aicam_frigate_cams[frigate_name] = cam
    # Attach discovery context so publish_discovery() (called from on_connect
    # on every reconnect) can re-assert the retained store.
    mqtt_client._aicam_discovery_ctx = {
        "cams": cams,
        "dev": dev,
        "lwt": lwt,
        "mqtt_icons": mqtt_icons,
        "version": version,
        "config": config,
    }
    # Start the network loop only now that the ctx is attached, so the
    # first on_connect (and every reconnect) can publish discovery.
    mqtt_client.loop_start()

    sd.notify("READY=1")
    sd.notify("STATUS=Running")
    cleanup_time = datetime(1970, 1, 1, 0, 0, 0)
    GracefulKiller()
    global kill_now
    while not kill_now:
        sd.notify("WATCHDOG=1")
        # A tap on a phone can write an exclusion while this is running, and
        # "silence it" has to mean now rather than at the next restart.
        if time.monotonic() - excludes_checked > EXCLUDES_RELOAD_SECONDS:
            excludes_checked = time.monotonic()
            current = exclude_signature(excludes_dir, excludes_auto_dir)
            if current != excludes_sig:
                excludes_sig = current
                excludes = load_excludes(excludes_file, excludes_dir,
                                         excludes_auto_dir, models, labels_by_model)
                for cam in cams:
                    cam.excludes = excludes.get(cam.name, {})
                log.info("reloaded exclusions: %d now in force",
                         sum(len(b) for l in excludes.values() for b in l.values()))
        if mqtt_client._reconnect_deadline is not None:
            if time.monotonic() > mqtt_client._reconnect_deadline:
                log.error("MQTT reconnect failed after 5 minutes, shutting down")
                break
        start_time = timer()
        prediction_time = 0.0
        notify_time = 0.0
        capture_futures = []
        messages = []
        log_line = ""
        for cam in filter(lambda cam: cam.ftp_path, cams):
            try:
                capture_futures.append(async_pool.submit(cam.poll))
            except KeyboardInterrupt:
                return
            except requests.exceptions.ConnectionError:
                log.warning("cam:%s poll: %s", cam.name, sys.exc_info()[1])

        count = 0
        try:
            for f in concurrent.futures.as_completed(capture_futures, timeout=180):
                try:
                    cam = f.result()
                    if cam:
                        p, n, m = detect(
                            cam,
                            color_model,
                            grey_model,
                            vehicle_model,
                            config,
                            ha,
                        )
                        prediction_time += p
                        notify_time += n
                        messages.append(m)
                        count += 1
                except KeyboardInterrupt:
                    return
                except Exception:
                    log.exception("Error in detection pipeline")
        except concurrent.futures.TimeoutError:
            log.warning("Camera poll timed out after 180s, continuing")

        if count == 0:
            # scan each camera
            for cam in filter(
                lambda cam: cam.motion_pending
                or (datetime.now() - cam.prior_time).total_seconds() > cam.interval,
                cams,
            ):
                try:
                    capture_futures.append(async_pool.submit(cam.capture))
                    count += 1
                except KeyboardInterrupt:
                    return
                except requests.exceptions.ConnectionError:
                    log.warning(
                        "cam:%s ConnectionError: %s", cam.name, sys.exc_info()[1]
                    )
            if count > 0:
                log_line = "Snapshotting "

            try:
                for f in concurrent.futures.as_completed(capture_futures, timeout=180):
                    try:
                        cam = f.result()
                        if cam:
                            p, n, m = detect(
                                cam,
                                color_model,
                                grey_model,
                                vehicle_model,
                                config,
                                ha,
                            )
                            prediction_time += p
                            notify_time += n
                            messages.append(m)
                    except KeyboardInterrupt:
                        return
                    except Exception:
                        log.exception("Error in detection pipeline")
            except concurrent.futures.TimeoutError:
                log.warning("Camera capture timed out after 180s, continuing")
        else:
            log_line = "Reading "

        end_time = timer()
        if count > 0:
            log_line += ",".join(sorted(messages))
            log_line += ".. completed in %.2fs, spent %.2fs predicting" % (
                (end_time - start_time),
                prediction_time,
            )
            if notify_time > 0:
                log_line += ", %.2fs notifying" % (notify_time)
        if len(log_line) > 0:
            log.info(log_line)
        if prediction_time < 0.1:
            if datetime.now() - cleanup_time > timedelta(minutes=15):
                log.debug("Cleaning up")
                for cam in filter(lambda cam: cam.ftp_path, cams):
                    cleanup(cam.ftp_path)
                    cam.globber = None
                cleanup_time = datetime.now()
            else:
                time.sleep(1.0)
        if "once" in detector_config:
            break

    # set item counts to unavailable
    for cam in cams:
        for item in cam.mqtt:
            mqtt_publish(mqtt_client,f"{cam.name}/{item}/count", None, retain=False)
            mqtt_publish(mqtt_client,f"{cam.ha_name}/{item}/count", None, retain=False)
        del cam
    # graceful shutdown
    log.info("Graceful shutdown initiated")
    announce_offline(mqtt_client, lwt)
    mqtt_client.disconnect()  # disconnect gracefully
    mqtt_client.loop_stop()  # stops network loop
    # Models are cleaned up automatically at exit via atexit handler


if __name__ == "__main__":
    faulthandler.register(signal.SIGUSR1)
    # python 3.7 is asyncio.run()
    parser = argparse.ArgumentParser(description="Process cameras")
    parser.add_argument("--trt", action="store_true")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--config_file", nargs="?", default="config.txt")

    handlers = [
        logging.StreamHandler(),
        # logging.FileHandler("/var/log/aicam.log"),
    ]
    logging.basicConfig(
        level=logging.DEBUG,
        # datefmt was set here from the start but %(asctime)s was never in the
        # format, so every line in aicam.log went out untimed -- 444 MB of it,
        # useless for working out when anything happened. Seconds matter: the
        # sweep interval is 10s, so %H:%M alone cannot resolve one sweep from
        # the next.
        format="%(asctime)s %(name)-5s %(levelname)-4s %(message)s",
        datefmt="%b-%d %H:%M:%S",
        handlers=handlers,
    )
    logging.getLogger("urllib3.connectionpool").setLevel(logging.INFO)
    logging.getLogger("detect").setLevel(logging.INFO)
    mlog.setLevel(logging.INFO)
    log.info("Starting")
    args = parser.parse_args()
    asyncio.get_event_loop().run_until_complete(main(args))
    log.info("Graceful shutdown complete")
