# SFace face-recognition adapter

Face detection and recognition from models that may be used commercially
without a licence fee: YuNet (MIT) and SFace (Apache-2.0), both from the
OpenCV Zoo. See [NOTICE.md](NOTICE.md).

It answers the same tasks and the same `/faces/*` routes as the
[InsightFace adapter](../insightface), with the same result shapes, so an
app can be pointed at either one.

| | SFace adapter | InsightFace adapter |
|---|---|---|
| Models | YuNet + SFace | `buffalo_l` pack |
| Commercial use of the models | Allowed | Needs a licence from InsightFace |
| Template | 128 numbers | 512 numbers |
| Default match threshold | 0.43 | 0.5 |
| Runs on | CPU (OpenCV) | CPU, Intel, Qualcomm NPU |
| Port | 9014 | 9005 |

The two thresholds are on different scales; 0.43 is not a looser match.
OpenCV publishes 0.363 for comparing two photos. That is too loose when a
face is matched against many enrolled people, so the default here is 0.43.

## Measured against `buffalo_l`

One test, run with `scripts/face_model_compare.py` on the LFW public face
set: 100 people enrolled with 3 photos each, 300 new photos of them and 300
photos of strangers, each face shrunk to a set width on a 1280x720 frame.
The figures are the share named correctly, with each model's threshold set
so that at most 1 stranger in 100 is given a name (about 0.43 for SFace,
about 0.27 for `buffalo_l`).

| Face width | YuNet + SFace | `buffalo_l`, detector 640 | `buffalo_l`, detector 1280 |
|---|---|---|---|
| 112 px | 99.7 % | 100 % | 100 % |
| 64 px | 99.7 % | 100 % | 100 % |
| 48 px | 99.0 % | 100 % | 100 % |
| 32 px | 98.3 % | 75.0 % | 100 % |
| 24 px | 90.7 % | 56.7 % | 100 % |
| 16 px | 42.7 % | 1.0 % | 95.3 % |

At OpenCV's 0.363, SFace gave a name to 16 to 19 % of the strangers at
32 px and above.

LFW is press photos, not camera footage, and a shrunk clean photo is easier
than a real small face. The thresholds were also chosen on the same photos
they were scored on. Expect lower figures on small, turned or dim faces,
and measure on your own cameras before relying on it.

## Tasks

| Task | Result |
|---|---|
| `face_detection` (default) | every face: `bbox` `[x1, y1, x2, y2]`, `confidence`, `landmarks` |
| `face_embedding` | the best face's 128-number template |
| `face_recognition` | the best face, looked up in the face database |
| `face_identify` | every face in the frame, each looked up (`min_face_px`, `max_faces`, `category`, `match`) |

`threshold` (0 to 1) overrides the match threshold for one call.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `OPENNVR_SFACE_DET_SIZE` | `1920` | Long side, in pixels, at which the detector reads a frame (320 to 3840). A 1080p frame is read as it is. Raise it for a 4K camera whose back-row faces are small. |
| `OPENNVR_SFACE_FACE_DB` | `model_weights/sface_faces.json` | The face database file. `""` keeps it in memory only. |
| `OPENNVR_SFACE_MODEL_DIR` | `model_weights/sface` | Folder with the two model files. |
| `OPENNVR_SFACE_YUNET_URL`, `OPENNVR_SFACE_SFACE_URL` | OpenCV Zoo | Where a missing model file is fetched from. `""` turns fetching off. |

## Moving from the InsightFace adapter

Templates from the two models cannot be compared. Use a new database file
and enrol every person again. The adapter refuses to start on a database
that holds 512-number templates, and says so on `/health`.

## How a frame is read

YuNet finds faces of about 10 to 300 pixels at the scale it is given. Each
picture is therefore read twice: once near full size for small faces, and
once shrunk to 640 pixels for a large face, as in an enrolment photo from a
phone. Where both passes find the same face the higher score is kept.

## Run

```bash
OPENNVR_ADAPTER_TOKEN=secret \
python -m uvicorn adapters.sface.main:app --host 0.0.0.0 --port 9014
python -m conformance http://localhost:9014 --token $OPENNVR_ADAPTER_TOKEN
```

Measured on an Apple M-series laptop CPU with the real models: about
26 ms a picture over 128 COCO pictures (124 faces found). Not yet measured
on the Ventuno Q or on a classroom frame.
