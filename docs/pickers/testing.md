# Test SAM3 on Thor

[日本語](testing.ja.md) · [Work plan](README.md)

No robot is needed. The shared fixture is `logs/sam-eval-km70hyqw/` on Thor, **not in Git**. It has three single-product views, six three-product views and one empty basket. The ten views are for development, not proof of real-world accuracy. If missing, ask the team for a copy before comparing runs.

## 1. Connect

Use the [current Thor address](../setup/thor.md) or ask in chat for its venue IP. Only use the hackathon account and project directory. No sudo, package changes or agents on Thor. Deploy production code by `git pull` only.

```sh
ssh user@192.168.179.41
cd /home/user/humanoid-hack-tokyo-3-sorting
source .venv/bin/activate
git rev-parse --short HEAD
git -C external/sam3 rev-parse --short HEAD
ls logs/sam-eval-km70hyqw/baseline
```

Expect SAM3 `e5c4f02` and ten prediction archives. The venue IP can change. Coordinate GPU use before continuing.

## 2. Run the comparison

Paste this whole block in the activated shell. It uses Kakuto's existing `sam3()` function in `logs/make_doc_images.py`, without running OCR, grasping or robot control. Each run writes to a fresh `results/` directory. The original inputs, saved predictions and script stay unchanged. This depends on the Thor-only script layout; if the checks fail, inspect that script with the team before proceeding.

```sh
python -B - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
import numpy as np
from scipy.optimize import linear_sum_assignment

root = Path('logs/sam-eval-km70hyqw')
frames = sorted(root.glob('*-[0-9].npz'))
assert len(frames) == 10
source = Path('logs/make_doc_images.py').read_text().split('def graspgenx():')[0]
assert 'def sam3():' in source and 'run("sam3"' not in source
ns = {}
exec(source, ns)
Path('results').mkdir(exist_ok=True)
run = Path(mkdtemp(prefix='sam3-', dir='results'))
print(run, flush=True)
hits = total = positives = false = 0
for frame in [Path('logs/docimg/head_obs.npz'), *frames]:
    out = run / frame.stem
    out.mkdir()
    ns.update(OUT=out, RGB=np.load(frame)['rgb'], MASKS={})
    ns['sam3']()
    masks = ns['MASKS']
    np.savez_compressed(out / 'masks.npz', **masks)
    if frame not in frames:
        print('Original:', {k:int(m.sum()) for k,m in masks.items()}, flush=True)
        continue
    with np.load(root / (frame.stem + '-gt.npz')) as labels:
        truth = list(labels.values())
    iou = np.zeros((len(truth), len(masks)))
    for i,g in enumerate(truth):
        for j,m in enumerate(masks.values()):
            iou[i,j] = (g & m).sum() / (g | m).sum()
    pairs = linear_sum_assignment((iou >= .5).astype(float) + iou / (1 + min(iou.shape)), maximize=True)
    n = int((iou[pairs] >= .5).sum())
    hits += n
    total += len(truth)
    positives += int(n > 0)
    false += len(masks) - n
    print(frame.stem, n, '/', len(truth), 'false:', len(masks)-n, flush=True)
print('Instances:', hits, '/', total, 'nonempty scenes hit:', positives, '/ 9, false:', false)
PY
```

## 3. Interpret the result

The original frame is a separate check: expect `small box0` at about 7,482 pixels. The ten-scene reference is **4/21 instances, 4/9 nonempty scenes with a hit, 0 unmatched predictions**. Check `sam3.png` in each output folder. Ignore its hardcoded “of 3” label on single and empty scenes. The function reloads SAM3 per frame, so don't use total runtime as inference latency.

Scoring matches predictions to visible instances one-to-one at mask IoU ≥ 0.5, regardless of prompt. Ground truth is for scoring only. Count duplicate or background predictions as false positives. Separately check that the empty frame has no detections. A match says nothing about grasp feasibility.

For a prompt comparison, insert the following before `ns = {}` in the pasted block, **not** in the shared source file. Keep the same scenes and scoring rules. Compare the new output folder against the baseline, especially the can, bag and empty scene.

```python
old = '["can", "chips bag", "small box", "product"]'
assert source.count(old) == 1
source = source.replace(old, '["cylindrical can", "bag of chips", "small box", "product"]')
```
