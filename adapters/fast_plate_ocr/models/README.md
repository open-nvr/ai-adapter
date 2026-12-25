# Baked custom plate models

One directory per model: `<name>/model.onnx` + `<name>/plate_config.yaml`.
Select with `OPENNVR_LPR_MODEL=<name>`. See the adapter README, "Custom (fine-tuned) models".

## `indian-plates-v1`

Fetched at build time from the
[indian-plates-v1 release](https://github.com/open-nvr/ai-adapter/releases/tag/indian-plates-v1)
and checksum-verified (see the Dockerfile). The release page has its
accuracy, training data and limits.

**Licence.** The weights are licensed AGPL-3.0-or-later, Copyright (c) 2026
OpenNVR, like the rest of OpenNVR. A commercial licence is available for a
product that cannot ship AGPL: contact@opennvr.org. They were fine-tuned
from the `cct-s-v2-global-model` of the MIT-licensed
[fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) project; keep
that credit when you pass the file on.
