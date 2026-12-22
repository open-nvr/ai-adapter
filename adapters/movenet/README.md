# MoveNet pose adapter

Seventeen body points (nose, eyes, ears, shoulders, elbows, wrists,
hips, knees, ankles) for each person you box in a picture, from Google's
MoveNet. The model is Apache-2.0, so an app that is sold can use it; see
[NOTICE.md](NOTICE.md).

- Adapter name: `movenet-pose-estimation`
- Task: `pose_estimation`
- Port: `9015`
- Image: `movenet-adapter` (the model, 12 MB, is inside; no network at run time)
- Runs on the CPU. No GPU or NPU build.

## How it differs from `yolo-pose`

The result has the same shape, so an app can be pointed at either. Two
things differ:

1. **MoveNet finds nobody by itself.** It reads one person in one square
   crop. You send the person boxes; OpenNVR's detection pipeline already
   has one for every person it tracks. With no box, the whole picture is
   read as one person, and the result says `"boxes_given": false`. That
   is only right for a close view of one person.
2. **Licence.** `yolo-pose` runs an Ultralytics model (AGPL-3.0 unless a
   licence is bought). MoveNet is Apache-2.0.

## Request

`POST /infer` with the picture (multipart `frame`, or JSON `frame_b64`)
and these parameters:

| Parameter | Meaning |
|---|---|
| `boxes` | A list of `[x1, y1, x2, y2]`, at most 16. |
| `box_units` | `"pixels"` (default) or `"fraction"` (0 to 1 of the picture, the form OpenNVR's detections use). |

```bash
curl -s http://localhost:9015/infer \
  -H "Authorization: Bearer $OPENNVR_ADAPTER_TOKEN" \
  -F frame=@frame.jpg \
  --form-string 'params={"boxes": [[0.16, 0.04, 0.34, 0.86]], "box_units": "fraction"}'
```

## Result

```json
{
  "persons": [
    {
      "bbox": [210.4, 27.6, 430.1, 618.2],
      "score": 0.7972,
      "points_seen": 17,
      "keypoints": [[318.2, 96.4, 0.83], "... 17 rows of [x, y, confidence] ..."]
    }
  ],
  "keypoint_names": ["nose", "left_eye", "..."],
  "frame": {"w": 1280, "h": 720},
  "boxes_given": true
}
```

- One entry per box, in the order sent. A box that lies wholly outside
  the picture still gets an entry, with every confidence at 0.
- `keypoints` are pixels of the whole picture, in COCO order.
- `score` is the mean confidence of the 17 points; `points_seen` counts
  those at 0.3 or above. MoveNet always returns 17 points, also for a
  crop with nobody in it, so use these two to decide whether to trust an
  entry.
- "Left" and "right" are the person's own left and right.

Each box is cut out as a square a quarter larger than the box, padded
with black where it leaves the picture.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `OPENNVR_MOVENET_MODEL` | `thunder` | `thunder`, `thunder-int8` or `lightning`. |
| `OPENNVR_MOVENET_THREADS` | `4` | CPU threads for the model. |
| `OPENNVR_MOVENET_MODEL_DIR` | `model_weights/movenet` (`/models` in the image) | Where the model file is. |
| `OPENNVR_MOVENET_MODEL_URL` | the publisher's address | A mirror, or empty to turn fetching off. Empty in the image. |

The image holds only `thunder`. To use another model in the container,
mount a folder that holds its file (named as in NOTICE.md), or set
`OPENNVR_MOVENET_MODEL_URL` to the publisher's address so it is fetched
on first boot. Every file is checked against its published SHA-256 and
removed when the sum is wrong.

## What we measured

Speed, in the ARM64 Linux container on an Apple M1 Pro (2026-12-22), one
720p JPEG, time per box after the first:

| Model | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| `thunder` | 192 ms | 134 ms | 80 ms |
| `thunder-int8` | 59 ms | 36 ms | 31 ms |
| `lightning` | 53 ms | 71 ms | 31 ms |

Ten runs each, so treat single figures as rough. Not measured on x86 or
on the boards OpenNVR ships on.

Accuracy has not been measured by us. `thunder` is the model our own
fall and staff-post experiments used. On the single frame we compared,
the other two placed their points a mean of 4 pixels from `thunder`'s on
a person 590 pixels tall; that is one frame, not a test.

## Run it

```bash
docker build -f adapters/movenet/Dockerfile -t movenet-adapter .
docker run --rm -p 9015:9015 -e OPENNVR_ADAPTER_TOKEN=secret movenet-adapter
python -m conformance http://localhost:9015 --token secret
```

Without Docker (needs `ai-edge-litert`, `opencv-python-headless`, `numpy`):

```bash
OPENNVR_ADAPTER_TOKEN=secret \
python -m uvicorn adapters.movenet.main:app --host 0.0.0.0 --port 9015
```
