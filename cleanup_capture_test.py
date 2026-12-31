"""Tests for cleanup-capture.sh: a day is only aged out once it is archived."""

import os
import subprocess
import time

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cleanup-capture.sh")
DAY = 86400


def make_day(root, name, age_days):
    d = root / name
    d.mkdir()
    (d / "a.jpg").write_bytes(b"x")
    stamp = time.time() - age_days * DAY
    os.utime(d, (stamp, stamp))
    return d


def mark(root, name, age_days):
    marker = root / ".archived" / name
    marker.parent.mkdir(exist_ok=True)
    marker.touch()
    stamp = time.time() - age_days * DAY
    os.utime(marker, (stamp, stamp))
    return marker


def cleanup(root):
    env = dict(os.environ, AICAM_CAPTURE_DIR=str(root), AICAM_KEEP_DAYS="14", AICAM_FULL_PCT="101")
    return subprocess.run(["/bin/sh", SCRIPT], env=env, check=True, capture_output=True, text=True).stdout


def test_without_archive_old_days_are_removed(tmp_path):
    old, new = make_day(tmp_path, "20260101", 20), make_day(tmp_path, "20260115", 5)
    cleanup(tmp_path)
    assert not old.exists()
    assert new.exists()


def test_archived_day_is_removed_with_its_marker(tmp_path):
    old = make_day(tmp_path, "20260101", 20)
    marker = mark(tmp_path, "20260101", 19)
    cleanup(tmp_path)
    assert not old.exists()
    assert not marker.exists()


def test_unarchived_day_is_kept(tmp_path):
    old = make_day(tmp_path, "20260101", 20)
    (tmp_path / ".archived").mkdir()
    assert "not archived" in cleanup(tmp_path)
    assert old.exists()


def test_day_changed_after_archiving_is_kept(tmp_path):
    old = make_day(tmp_path, "20260101", 16)
    mark(tmp_path, "20260101", 19)
    cleanup(tmp_path)
    assert old.exists()


def test_recent_archived_day_is_kept(tmp_path):
    new = make_day(tmp_path, "20260115", 5)
    mark(tmp_path, "20260115", 4)
    cleanup(tmp_path)
    assert new.exists()
