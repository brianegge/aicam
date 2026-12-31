# aicam

## Deployment

Runs on **claw-mini** (`openclaw.home`, Apple M4, macOS). Moved off egge-nano
2026-09-02: the Jetson spent ~80% of each frame decoding 4K JPEGs on its CPU
(471 ms/frame end to end), against 24 ms on the M4.

- SSH: `ssh openclaw.home` (user `claw`)
- Code deployed at: `/Users/claw/aicam/` (clone of this repo)
- Python venv: `/Users/claw/aicam/.venv` (3.12, built with `uv`)
- Capture/log data: `/Users/claw/aicam-data/`
- Config file: `/Users/claw/aicam/config.txt` (mode 0600 — holds tokens)
- Service: launchd agent `com.brianegge.aicam`, installed from
  `com.brianegge.aicam.plist` in this repo to `~/Library/LaunchAgents/`

No `--trt` on this host: it runs the ONNX Runtime backend with the CoreML
execution provider. CoreML computes in fp16, so confidences differ from
TensorRT in the third decimal — watch class thresholds that sit on a boundary
(`dog=0.95`).

## Models

**Model files live in `/Users/claw/aicam-models/`, not in the checkout.**
`config.txt` names them by absolute path, and `WorkingDirectory` is the repo,
so a relative name would resolve back into it. They were moved out on
2026-09-13 after a `git stash -u` during a deploy swept every untracked file
in `~/aicam` and the `git stash drop` after it discarded them -- recoverable
only because no `git gc` had run. Both label files moved with them, since a
model and its labels have to travel together.

    ipcams-v33-labels.txt  ipcams_v33_yolo11m_608.onnx
    ipcams-labels.txt  ipcams_v32_yolo11m_608.onnx  ipcams_color_yolov4.onnx
    vehicle-labels.txt packages_vehicles_yolo11s.onnx  ipcams_grey_yolov4.onnx
    vehicles_yolov4.onnx  packages_vehicles_yolo11s_1088x608.onnx

Nothing backs this directory up. The current ipcams model also exists as
`~/train/ipcams_v33_yolo11m_608.onnx` (sha256 `3df6bac4...`); v32 (`ebd7ea63...`)
is the rollback, with its own `ipcams-labels.txt`, which is what
made the 2026-09-13 recovery verifiable.

**v33 (live 2026-10-08) added bobcat and squirrel, which moved every class
id.** A model and its labels file must be swapped together: v33 uses
`ipcams-v33-labels.txt`, v32 `ipcams-labels.txt`. Rolling back is `onnx=` and
`labelfile-path=` in one edit (`config.txt.bak-20261008-v33`), then a restart.
`project.ipcams2` and `[confirm] classes` list the new classes too.

Each model section picks its decoder with `backend=`, so they do not all have
to be the same architecture:

| section | file | backend |
|---------|------|---------|
| `[color-model]` | `ipcams_v33_yolo11m_608.onnx` | `ultralytics` |
| `[vehicle-model]` | `packages_vehicles_yolo11s.onnx` | `ultralytics` |

There is no `[grey-model]` any more. The hue-sum routing between a colour and
a grey specialist was removed on 2026-09-11 when one combined model replaced
both; the section is still honoured if present, but omitting it makes the
colour model serve both. `ipcams_color_yolov4.onnx` and
`ipcams_grey_yolov4.onnx` are kept in `~/aicam-models` as the rollback.

- `yolov4` — the darknet-lineage models, output `boxes[1,N,1,4]` +
  `confs[1,N,nc]`, normalised corners.
- `ultralytics` — YOLO11/v8, one output `[1, 4+nc, N]`, boxes as `cx,cy,w,h` in
  input pixels, no objectness.

`vehicles_yolov4.onnx` is still on the host; rolling back is `onnx=` plus
removing `backend=` in `[vehicle-model]`, then a restart.

## Retraining a model on claw-mini

Darknet has **no GPU path on Apple silicon**, so the original YOLOv4 pipeline
cannot be reproduced here — CPU training of the old cfg's 6000 batches would
take days. Retrain with Ultralytics instead and set `backend=ultralytics`.

```bash
ssh openclaw.home
# one-time
/opt/homebrew/bin/uv venv -p 3.12 ~/train/.venv
/opt/homebrew/bin/uv pip install -p ~/train/.venv/bin/python ultralytics roboflow onnx onnxslim

# fetch the dataset (YOLOv8 format; YOLO11 is the same layout)
export RFKEY=$(python3 -c "import configparser;c=configparser.ConfigParser();c.read('/Users/claw/aicam/config.txt');print(c['roboflow']['api-key'])")
~/train/.venv/bin/python -c "
from roboflow import Roboflow
import os
Roboflow(api_key=os.environ['RFKEY']).workspace('egge-public').project('packages-vehicles2') \
    .version(11).download('yolov8', location='/Users/claw/train/packages-vehicles2-v11')"

# train (~70 s/epoch for yolo11s, so ~2 h for 100 epochs)
nohup ~/train/.venv/bin/yolo detect train \
  data=/Users/claw/train/packages-vehicles2-v11/data.yaml \
  model=yolo11s.pt epochs=100 imgsz=608 batch=16 device=mps workers=4 \
  project=/Users/claw/train/runs name=pv11-yolo11s > ~/train/train.log 2>&1 &

# export, then install
~/train/.venv/bin/python -c "
from ultralytics import YOLO
YOLO('/Users/claw/train/runs/pv11-yolo11s/weights/best.pt').export(format='onnx', imgsz=608, opset=12)"
cp /Users/claw/train/runs/pv11-yolo11s/weights/best.onnx ~/aicam/<name>.onnx
```

**Train at `imgsz=608`, not the 640 default.** `camera.py`'s `resize()` hands
every model a 608x608 array, so matching it avoids touching the capture path.

`/Users/claw/train/compare.py` scores an old and a new model against the same
held-out split, using the same preprocessing aicam uses, and reports per-class
precision/recall/F1 at the thresholds actually configured in `[thresholds]`.
Run it before swapping a model in — the validation mAP the trainer prints is
not measured at your operational thresholds.

### Network constraints

claw-mini sits on the isolated OpenClaw subnet (192.168.251.0/24, a dedicated
EdgeRouter eth1 port). It **cannot reach the IPCAMS VLAN** (192.168.253.0/24) —
`OPENCLAW_IN` rule 30 drops it. Reachable hosts are the `OPENCLAW_ALLOW` group
only: Home Assistant (.254.30), Blue Iris (.254.31), LibreNMS (.254.35) and
MQTT (.254.16).

Consequences baked into the config:
- Blue Iris is addressed by its **LAN** IP `192.168.254.31`, not
  `blueiris-3.home` (.253.7, unreachable).
- `blueiris-only=true` in `[detector]`: the direct `snapshot.cgi` fallback has
  no route and would only burn its 20 s connect timeout, stalling the sweep.
- No `ftp-path`: cameras cannot push into this subnet. The interval sweep is
  the only trigger, so cameras run `interval=3` instead of the old 30 s. A full
  15-camera sweep costs ~1.3 s (~0.11 s of that inference), which beats the
  latency the FTP push used to give.

## Services
- `com.brianegge.aicam` (launchd) — main camera detection loop
- `com.brianegge.aicam-review` (launchd) — Roboflow review upload server
  (`roboflow_upload.py --port 5050`)
- `com.brianegge.aicam-cleanup` (launchd) — hourly capture trim
- `com.brianegge.aicam-archive` (launchd) — copies completed capture days to
  the external drive every 6 hours

The review server **must run on the same host as aicam**: the "Flag for Review"
link in a Pushover alert resolves to a file under `save-path/review/`, which
the server reads off local disk. Home Assistant's
`rest_command.aicam_roboflow_upload` has to point at this host — it still
pointed at `egge-nano.home:5050` after the move, so every flag returned
`404 file not found`.

```bash
curl -s http://openclaw.home:5050/health
ssh openclaw.home "tail -n 50 ~/aicam-data/aicam-review.log"
```

### What a tap actually does

The Pushover link does **not** reach this host. It goes to
`https://<nabu-casa>/api/webhook/aicam_roboflow_review`, where automation
`aicam_roboflow_upload_webhook` forwards `trigger.query.{file,model,cam,tags}`
to `rest_command.aicam_roboflow_upload`, which POSTs to claw-mini:5050. That
indirection is why the link works when you are not home — claw-mini is on the
isolated OpenClaw subnet and is not reachable from outside.

Three verdicts, since 2026-09-20:

| tap | dataset |
|-----|---------|
| Flag for Review | uploaded unannotated, to be labelled by hand |
| ✓ All correct | uploaded and annotated with the boxes from the alert |
| ✗ All false | uploaded with a zero-box VOC annotation (background), **and the spot silenced** until the model changes — see below |

**A second tap with the other verdict replaces the first** (2026-10-05). The
tapped frame and sidecar move to `review-done/` (kept 7 days) rather than being
deleted, and `review-handled.json` keeps the Roboflow image ids. So
correct→false re-annotates them as background, swaps the `verdict-*` tag and
silences the spot, and false→correct does the reverse and removes the
exclusions whose `source_review` is that frame. The same verdict twice, or a
flag after a verdict, still answers "Already done".

Pushover allows **one** `url` per message, so "all correct" and "all false" are
`<a href>` links in the message body (`html=1`) and the supplementary link
stays "Flag for Review". The verdict rides on the file name —
`?file=abc123.jpg|correct` — because the rest_command's payload is YAML on the
Home Assistant box and cannot be changed from here; a bare name still means
flag, which is what the MQTT button in `main.py` sends. Everything else the
upload needs (boxes, frame size, camera, model) is in
`review/<id>.json`, written by `notify.write_sidecar` beside the frame: a
Pushover url is capped at 512 chars and the webhook forwards four fixed fields.

### Silencing a false positive from the phone

"All false" also **stops it firing**, which is the point: a rock called a
rabbit is a rabbit again three seconds later. The tap writes a live exclusion
pair into `~/aicam-data/capture/excludes-auto/` (config `excludes-auto-dir`, default `<save-path>/excludes-auto`) — never
into the checkout, because a deploy's `git stash -u` once swept every untracked
file in it. `main.py` re-reads both directories when any `*.yaml` mtime changes
(`EXCLUDES_RELOAD_SECONDS`, 10 s), so the silence takes effect within a sweep
instead of at the next restart.

It is retired by a recheck, not by a retrain. The file carries
`provisional: true` and the `models:` it was written against. When
`config.txt` names a different model set it **stays in force**, and
`excludes.load_dir` logs a warning that it is awaiting a recheck (until
2026-10-20 a model change dropped it unseen). After deploying a new model:

```bash
ssh claw@192.168.251.2 "cd ~/aicam && .venv/bin/python recheck_excludes.py \
    --config config.txt --dir ~/aicam-data/capture/excludes-auto --apply"
```

It replays each saved frame through the running models. RETIRE moves the pair
to `excludes-auto/retired-YYYYMMDD/` (not loaded, evidence kept); STILL NEEDED
re-stamps `models:` with the running set. Without `--apply` it only reports,
and it never moves anything in `excludes/` (version-controlled, audited).

There is **no size guard** (there was one, 2% of the frame, removed
2026-10-20: it held back the play camera's patio furniture, which kept
chiming the keypad as a person after it was tapped false). A tap is live
immediately, whatever the box size. `excludes-auto/pending/` holds only
candidates from before then and is not loaded (`load_dir` does not recurse).

There is **no per-camera count** (there was one, 8, removed 2026-10-01: the
peach tree hit it in three days and taps stopped working there). The
recheck is the limit — after each retrain, `recheck_excludes.py --apply` above
retires every tap-made exclusion the new model has learned.

A second tap on the same spot is recognised (IoU > 0.5, the same threshold
`detect.py` suppresses at) and does not write a second file.

**A webhook automation cannot answer the phone.** Home Assistant returns an
empty body for `/api/webhook/...` whatever the automation does — verified on
2026.9.2 with a throwaway automation whose only action was `stop:` with a
literal response: `Content-Length: 0`. So the `stop` / `response_variable` pair
in `aicam_roboflow_upload_webhook` has never told anyone anything, and tapping
a link has always opened a blank page. Do not spend another evening on it.

The confirmation comes from the review server instead: it reads the same
`config.txt` and sends its own quiet Pushover (priority -1) naming what
happened — which spot was silenced, or which guard held it back, or why the
upload failed. `notify-taps = false` in `[roboflow]` turns it off.

Optional: `review.html` in this repo is the same three verdicts as buttons on a
page. Copy it to Home Assistant's `/config/www/review.html` and set
`review-page-url` in `[roboflow]`; aicam then sends one link to the page
instead of three links. Worth it mainly because opening the page asserts
nothing, where every inline link is a bare GET.

## Face review (Frigate Train tab over Pushover)

`face_review.py` runs inside the review server (`roboflow_upload.py`) when
config.txt has a `[face-review]` section. It polls Frigate's `/api/faces`
every minute and sends one Pushover per new sighting in the Train tab -- the
largest attempt of each Frigate event that is fit to name, scaled up so the
lock screen shows a face -- linking to `face-review.html` on Home Assistant.
Built 2026-10-01 because the Train tab goes white on the iPhone.

**Only faces fit to name are sent** (2026-10-03). Frigate averages each
person's library images, so naming a washed-out or side-on crop makes that
person's average a generic face that other people match: nine such images in
one person's folder drew 14 of 17 wrong names. Each attempt is measured by
`face_quality()` -- blown-out share of the middle half of the crop, Laplacian
sharpness, and yaw from YuNet's eye and nose landmarks -- and an event where no
attempt passes sends nothing (state `unfit`, reasons logged). Picking the
largest attempt alone had sent the worst of three: the garage light at night
whites out the biggest crop most. Replayed on the 62 events in the Train tab
that day: 43 notifications became 29, and each of the 14 dropped was checked
by eye (motion blur, profiles, the back of a head, one non-face, the garage
light). The blown-out share is measured on the middle half because the whole
crop counted a bright wall, white hair and glare on glasses, and dropped two
clear faces.

The yaw check needs `face-detector`, Frigate's own YuNet file copied to
`/Users/claw/aicam-models/facedet.onnx` (sha256 `321aa5a6...`, from
`/opt/frigate/config/model_cache/facedet/` on frigate.home). OpenCV 5 here
reads the same landmarks as Frigate's 4.x to two decimals and logs a harmless
"Targets are not supported by the new graph engine" warning. Without the file
the other two checks still run.

```
[face-review]
page-url = https://<nabu-casa>/local/face-review.html
# frigate-url = http://192.168.254.31:5000   (default)
# min-side = 70        smaller crops cannot be recognised, so are not sent
# max-per-poll = 5     a burst waits for the next poll instead of flooding
# priority = 0 / sound = none
face-detector = /Users/claw/aicam-models/facedet.onnx
# max-blown = 0.25     share of the middle half at 245+ (garage light: 0.76)
# min-sharpness = 80   Laplacian variance; motion blur reads 18-54
# max-yaw = 0.5        nose offset from mid-eyes, in eye widths; profiles 0.7+
```

A tap goes through the **existing** `aicam_roboflow_review` webhook, no new
Home Assistant YAML: `model=face`, `file=<train file>`, `cam=<name>` (the four
forwarded fields are file/model/cam/tags, and `cam` is the only free text
one). The server classifies through Frigate's
`/api/faces/train/<name>/classify` -- a new name creates the person -- or
`/api/faces/train/delete`, and confirms with its own Pushover like any tap.
The page's other three answers are reserved names that **delete the face from
the Train tab without training**: `__cant_tell__` (too blurred to name),
`__visitor__` (a real person who should not be in the library the cameras
compare everyone against -- the UPS driver), `__delete__` (not a face).
`__skip__` still leaves it in the tab, but the page no longer offers it.

**The first run marks everything already in the Train tab as backlog** and
sends nothing; state is `face-review-seen.json` beside the captures, pruned to
the events still in the tab. Delete it to re-baseline. claw-mini reaches
Frigate's port 5000 directly (checked 2026-10-01).

Install the page like review.html: copy `face-review.html` to Home Assistant's
`/config/www/`.

## Remini photo confirmation (`remini_review.py`)

The preschool posts ~100 photos a day to Remini; `remini-chloe` on ubuntu24
(which holds the Remini login) downloads them, runs each face through
Frigate's classifier, and POSTs candidates to `/remini/candidate` here as
JSON `{image: base64 jpeg, box: [x,y,w,h], score, source, date}`.

Frigate is **not trusted to decide**: on the 2026-09 test weeks the large
model still called a classmate "Chloe" at 0.90-0.94 about twice a day, and its
score did not separate those from her (0.90-0.97 both). So each candidate is a
Pushover "Is this Chloe?" with the face boxed, linking to
`remini-review.html`; Yes/No ride the same webhook as `model=remini`,
`file=<id>`, `cam=yes|no`. **Yes also registers the padded face crop with
Frigate** (`train-on-confirm`), so confirmations improve the library. **No
files it under `negative-name` (default `Classmates`)**: with only adults
beside her in the library, every unknown preschooler's nearest class was
Chloe (or Kyle), so other children need a class of their own to land in. A
candidate posted with `share: false` is a training question about an old
photo -- Yes teaches Frigate but never reaches the iMessage batch.

Confirmed photos go out over iMessage grouped by Remini post, each group
headed by `digest-text` (default `{name} {date}: {caption}`, e.g. "Chloe
Sept 15: Hi Families! ...") -- `caption` is the teacher's post text, which
remini-chloe sends with each candidate (taken from the post's group when only
one photo of a batch carries it). The batch goes once nothing is pending and
the last answer is `digest-delay-minutes` (15) old -- through BlueBubbles on
this Mac, whose password is read from its own `config.db` at send time, not
copied into config.txt.

```
[remini-review]
page-url = https://<nabu-casa>/local/remini-review.html
imessage-chats = any;-;brianegge@gmail.com      # comma-separated chat guids
# name = Chloe / digest-delay-minutes = 15 / train-on-confirm = true
```

**No per-tap confirmation** for Remini or face taps (a dozen identical lines
per round, 2026-10-02); failures still announce. Remini instead sends **one
summary** when the last pending candidate is answered -- after every face is
in Frigate -- with the counts, the library sizes, and a mosaic of the answered
faces (Yes framed green, No grey). Answers carry `summarized` once covered.

**Correct-the-mistakes mode.** A candidate may carry `predicted` (yes/no)
and `label` ("Chloe 0.67"); the Pushover leads with "Looks like: ...", and
the page's **Accept the rest** (`file=__rest__`, `cam=accept`) applies each
untouched prediction. Accepted predictions never train Frigate. `train:
false` stores the box as `box_shown` -- drawn for the eye, never registered
-- for "is she anywhere in this photo?" questions where the box may be on a
classmate. **Not a face** (`cam=notface`) drops without filing to
Classmates.

**Training moved out of Frigate (2026-10-02).** remini-chloe on ubuntu24 now
has its own face model (`preschool.py` there: nearest-example ArcFace, Chloe
vs every face from days she was absent) and pulls answers from
`GET /remini/labels` to train it. claw-mini runs with `train-on-confirm =
false` and an empty `negative-name`, so taps no longer register anything with
Frigate, and Frigate's Classmates class was deleted. Frigate keeps Chloe's
library for the home cameras.

**Photos with no detectable face** arrive at `/remini/noface` and are held
(state `held`, never asked about) until that day has a confirmed photo of her
with a face box. Then `process_held()` (every minute, in the digest loop)
builds a contact sheet of her from those confirmed photos -- a generous crop
around each face, so the clothes are in it -- and asks the `[verify]`
OpenRouter model (`outfit-model`, default the verify model) whether she is in
the held photo. A match becomes an ordinary candidate guessed "Chloe (outfit:
<where>)"; a no is dropped quietly. Held photos give up after
`keep-held-days` (3). On the 2026-09-17 test it was 8/8 on answered photos,
~$0.003 a photo, 3-8 s. Only no-face photos and crops of her leave the house.
`outfit-check = false` turns it off.

**Face matches share without asking** (`auto-share-faces = true`, 2026-10-16,
after 29/29 face guesses were right; optional `auto-share-min`). Outfit
matches too with `auto-share-outfits = true` (2026-11-10, after 23/23 Yes
since the subject/clear gate); without it they are still asked. With auto-share on, open questions no longer hold
the batch; a day already in the chat gets "More of Chloe Oct 15" instead of
the note again. After a batch with auto-shared photos, one Pushover "Sent N
photos" carries a numbered grid and links to `remini-sent.html` (install
beside remini-review.html): "Not N" marks an auto-shared photo rejected so the
model learns it -- it cannot unsend.

State is one `<id>.json` + `<id>.jpg` per candidate in `<save-path>/remini/`
(pending -> confirmed|rejected -> sent; `trained` for share=false). Rejected
ones are deleted after `keep-rejected-days` (30); confirmed, trained and sent
ones are kept -- they are the photos of her. ubuntu24's own copy of every
downloaded photo is trimmed after 30 days unless it was a candidate.

## Capture archive (`archive/aicam-archive.swift`)

Live captures stay on the internal disk, so aicam does not depend on the USB
drive. Completed day directories are copied to
`/Volumes/clawdata/aicam-capture/` and read back; a verified day gets a marker
in `capture/.archived/`, and `cleanup-capture.sh` then only ages out marked
days. `review/`, `remini/` and the rest are not archived. `clawdata` shares a
physical disk with Time Machine, so it is not a backup.

macOS refuses launchd jobs access to external drives (`Operation not
permitted`) without Full Disk Access. After `archive/install.sh`, add
`/Users/claw/aicam-bin/aicam-archive` in System Settings > Privacy & Security >
Full Disk Access. Every rebuild needs it removed and added again. A run over ssh
does not test this: ssh sessions have their own access.

```bash
ssh openclaw.home "launchctl kickstart -k gui/\$(id -u)/com.brianegge.aicam-archive"
ssh openclaw.home "tail -n 20 ~/aicam-data/archive.log"
```

## MegaDetector vouching (`mdconfirm.py`, `md_server.py`)

The movement gate (`confirm.py`) holds an animal until it is seen on fresh
ground a second time on the same camera, which also drops every animal that
crosses a camera inside one sweep: 320 held outdoor wildlife visits over
2026-11-15..22, of which MegaDetector found an animal on 39 and by eye 29 were
real (foxes, deer, the 11-15 01:49 coyote on peach tree). So a new track of a
`[megadetector] classes` animal, on a camera not in `exclude-cameras`, at night,
is confirmed on its first frame when MegaDetector scores an animal >=
`min-score` on the same box. It can only confirm, never veto: it is blind to
the cat seen from above in the garage (0.00-0.07) and erratic on Rufus in
daylight, which is also why it is night-only and garage-excluded by default.

`md_server.py` runs under its own venv (`~/md-venv`, megadetector 10.0.28)
as launchd `com.brianegge.md-server`, model loaded, `POST /detect` on
127.0.0.1:5060, log `~/aicam-data/md-server.log`. Down or slow (`timeout`,
5 s) means "no": the sighting waits for the movement gate, as before.

```
[megadetector]
enabled = true
# url = http://127.0.0.1:5060/detect
# classes = deer,fox,coyote,raccoon,rabbit,bobcat
# min-score = 0.6   exclude-cameras = garage   dark-only = true   timeout = 5
```

Grep `confirmed by MegaDetector` for what it let through and `MegaDetector
sees` for what fell short.

## Naming people from Frigate's face recognition (`frigate_faces.py`)

aicam detects people but does not know who they are; Frigate's face
recognition does, on the cameras it is enabled for, and stamps the event's
`sub_label`. Before a person alert goes out, aicam asks Frigate for named
person events on the same camera in the last two minutes and, matching as
`frigate_lpr` does (one person and one name is that person; otherwise by box
overlap, and nothing when it is ambiguous), says "<name> near deck (person
85%)". Names are Frigate's, never guessed here.

```
[faces]
enabled = true
away-entity = person.xxx     # only while this HA entity is not home; empty = always
```

Grep `Frigate recognised` for what it named.

## Logs
```bash
# View aicam logs
ssh openclaw.home "tail -n 100 ~/aicam-data/aicam.log"

# Follow
ssh openclaw.home "tail -f ~/aicam-data/aicam.log"

# Search for errors
ssh openclaw.home "grep -i error ~/aicam-data/aicam.log"

# Service state / restart
ssh openclaw.home "launchctl print gui/\$(id -u)/com.brianegge.aicam | head -20"
ssh openclaw.home "launchctl kickstart -k gui/\$(id -u)/com.brianegge.aicam"
```

Diagnostic lines are also shipped to the LibreNMS syslog sink (see `[syslog]`
in config and `logsetup.py`).

## Deploy Changes
```bash
ssh openclaw.home "cd ~/aicam && git pull && launchctl kickstart -k gui/\$(id -u)/com.brianegge.aicam"
```

## egge-nano (decommissioned for aicam)

The nano still exists and `aicam.service` is left installed but stopped, so the
old path is one `systemctl start aicam` away if the Mac has to be rolled back.
Do not run both at once — they publish to the same MQTT topics and would send
duplicate Pushover notifications.

- SSH: `ssh egge@egge-nano.home`, code at `/home/egge/aicam/`
- Interpreter: `/home/egge/detector/bin/python3` (Python 3.6.9), from the
  separate `brianegge/yolov3` fork at `/home/egge/detector/`
- ExecStart was `/home/egge/detector/bin/python3 -u /home/egge/aicam/main.py --trt`
- `journalctl -u aicam -n 100 --no-pager` for its logs
