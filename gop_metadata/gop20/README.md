# MetaIoT receivedImage unified dataset

This directory contains the locally organized MetaIoT frame pairs.

- `clean/{sequence}/{frame}.png`: clean digital target.
- `noisy/{condition}/{sequence}/{frame}.bmp`: received frame for one channel condition.
- `metadata/{train,val,test}.jsonl`: sequence-level split manifests.
- `metadata/summary.json`: dataset summary.

Each record contains previous and next GOP keyframe paths. The keyframes are
from the same received condition; clean images are used only as restoration
targets.
