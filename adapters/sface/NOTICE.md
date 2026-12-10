# Models used by the SFace adapter

The adapter's code is AGPL-3.0-or-later, like the rest of this
repository. The two model files are third-party. They are fetched from
their publisher, checked against the sums below, and are not kept in
this repository. Both licences allow commercial use.

| File | Model | Publisher | Licence | SHA-256 |
|---|---|---|---|---|
| `face_detection_yunet_2023mar.onnx` | YuNet face detector | OpenCV Zoo | MIT (the model folder's `LICENSE`) | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `face_recognition_sface_2021dec.onnx` | SFace face recognition | OpenCV Zoo | Apache-2.0 (the model folder's README and `LICENSE`) | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |

Sources:

- https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface

Licences read on 2026-11-26 for the face-retail adapter, which uses the
same two files. Read them again before changing a model file.

This adapter does not install the `insightface` package and does not
use its model packs, which are for non-commercial research unless a
licence is bought from InsightFace.
