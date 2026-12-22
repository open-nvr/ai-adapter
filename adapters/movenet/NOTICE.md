# Model used by the MoveNet adapter

The adapter's code is AGPL-3.0-or-later, like the rest of this
repository. The model file is third-party. It is fetched from its
publisher, checked against the sum below, and is not kept in this
repository. Its licence allows commercial use.

| Name | File | Publisher | Licence | SHA-256 |
|---|---|---|---|---|
| `thunder` (default, in the image) | `movenet_singlepose_thunder_float16_4.tflite` | Google, on Kaggle Models | Apache 2.0 | `41641538679ec79b07d4101e591dda47d098c09af29607674b2a40b8a3798dd3` |
| `thunder-int8` | `movenet_singlepose_thunder_int8_4.tflite` | Google, on Kaggle Models | Apache 2.0 | `b72fed22707cd6fb94b5a248b9bddb9c062b9f445471b4fa263407cf6d222011` |
| `lightning` | `movenet_singlepose_lightning_float16_4.tflite` | Google, on Kaggle Models | Apache 2.0 | `0fac2226112d0371903ca86e3853cec24ef603a0b2f96f589b180f0ebdd135ab` |

Source: https://www.kaggle.com/models/google/movenet (variations
`singlepose-thunder-tflite-float16`, `singlepose-thunder-tflite-int8`,
`singlepose-lightning-tflite-float16`, version 1, file `4.tflite`).

Licence read on 2026-12-22 from Kaggle's record of the model, which
lists every variation as "Apache 2.0". Read it again before changing a
model file.

We have not reviewed the data the model was trained on; the licence
above is the publisher's statement for the model file.

The model runs on LiteRT (`ai-edge-litert`, Apache-2.0).

This adapter does not install the `ultralytics` package and uses no
Ultralytics weights. The `yolo-pose` adapter does; its model is AGPL-3.0
unless a licence is bought from Ultralytics.
