# drone-synth

A Blender pipeline that generates **labeled synthetic training images of drones**: varied drone
designs, skies, distances, lighting and camera quality, plus birds, airliners, light planes, balloons and
kites as decoys. Every image comes with exact YOLO bounding boxes, for free, with no hand labeling.

It's built to answer one question about my [drone detector](https://github.com/ovbrav/drone-detector):
**does cheap synthetic data make a real detector better?** Especially on the two things it is weakest at:
tiny, far-away drones, and false alarms on birds and planes.

![Sample synthetic images with their drone labels (green)](docs/preview.jpg)

*Synthetic samples. Green boxes are the auto-generated drone labels. Birds and planes are deliberately
left unlabeled so the model learns they are not drones.*

## Results

![Synthetic data halves false alarms when real data is scarce, and changes little when it is plentiful](docs/results.png)

**Synthetic data pays off when real data is scarce.** With only 1,000 real photos, adding 5,000
synthetic images cut false alarms on drone-free bird/plane/kite photos **from 21.2% to 10.9%**
(birds 21.1% to 8.3%, airplanes 28.9% to 14.9%). The price: the model got more cautious and found
6 points fewer real drones (83.9% to 77.6%).

**With plenty of real data it adds nothing measurable.** On top of all ~22,000 real training images,
every score stays within noise of the control (mAP50 95.8% either way).

**The biggest win was a side discovery.** The fair control (keep training v2 for 10 more epochs,
no synthetic data) beat the shipped v2 on everything: recall 90.1% to 92.8%, mAP50-95 63.6% to
67.3%, false alarms 18.8% to 4.5%. v2 had simply stopped training too early. Without the control run
I would have credited that gain to the synthetic data.

| Model | Precision | Recall | Small-drone recall | mAP50-95 | False alarms | Airplanes | Birds | Kites |
|---|---|---|---|---|---|---|---|---|
| v2 (shipped) | 95.1% | 90.1% | 89.9% | 63.6% | 18.8% | 30.6% | 15.4% | 10.3% |
| Synthetic only, 0 real | 64.3% | 37.7% | 72.8% | 22.6% | 45.8% | 40.6% | 31.7% | 65.1% |
| 1,000 real | 89.1% | 83.9% | 86.6% | 53.6% | 21.2% | 28.9% | 21.1% | 13.7% |
| **1,000 real + 5,000 synthetic** | 88.3% | 77.6% | 81.5% | 50.0% | **10.9%** | **14.9%** | **8.3%** | 9.7% |
| v2 + 10 epochs (control) | 95.5% | 92.8% | 91.7% | 67.3% | 4.5% | 4.3% | 7.7% | 1.4% |
| v2 + 10 epochs + synthetic | 94.8% | 92.5% | 90.9% | 67.0% | 4.1% | 4.9% | 5.4% | 2.0% |

Real held-out test set: 8,349 Seraphim test images, plus 1,050 drone-free COCO photos (350 each of
airplanes, birds, kites) for false alarms. Confidence 0.25. With 350 photos per category, one point is
about 4 photos, so small differences are noise. Full table with the first-pass runs:
[results/summary.md](results/summary.md).

### What I learned

- **Synthetic-only training finds 73% of small real drones but few large ones.** Far away, a dark
  blob is a dark blob; up close, drones built from boxes and cylinders don't look like a real DJI.
- **Label quality checks matter.** After blur and noise, ~12% of tiny synthetic drones became
  invisible. Labeling them teaches the model to fire on empty sky, so the compositor now measures how
  much each drone actually changes the final image and erases the ones that vanish. That trimmed false
  alarms further (12.1% to 10.9%) but did not recover the recall cost.
- **Not every decoy works.** Synthetic diamond kites (written by a local Qwen model, then checked)
  did not reduce false alarms on real kites, which have sails, odd shapes and long strings.
- **Always run a control.** It turned a would-be "synthetic data works!" into an honest finding.

## How it works

1. **Build a random scene in Blender** (`synth/render.py`, `synth/assets.py`)
   - Drones are assembled from primitives with random proportions: quad/hexa/octocopters (X or +
     frames, spinning or still props, landing gear, gimbal) and small fixed-wing UAVs (conventional,
     V-tail and twin-boom). Eight colour families from black consumer drones to olive military ones.
   - Physical sky model (clear, hazy, golden-hour) or flat overcast light, with a matching sun.
   - Camera with a random lens (16-135 mm) looking 0-65 degrees above the horizon.
   - Each drone is placed so it appears a chosen number of pixels wide (log-uniform 5-300 px, so many
     tiny ones), in a random attitude. 12% of scenes have no drone at all, only decoys.
2. **Label it exactly.** Every mesh vertex is projected into the camera to get the box, objects are
   kept from overlapping, and the box is tightened to the visible pixels using the render's alpha.
3. **Composite and degrade** (`synth/compose.py`). Objects are rendered on a transparent background,
   then pasted onto either a procedural sky (gradient, clouds, treeline) or a **crop of a real photo**
   that contains no drone, and put through camera effects: resolution loss, blur, sensor noise,
   white-balance shifts and JPEG compression. One render becomes several training images.
4. **Train and compare** (`scripts/run_experiments.sh`) using the drone detector's own training and
   evaluation code, so every number is directly comparable with v1/v2.

## The experiments

All models are scored on the **same real, held-out test set** (8,349 Seraphim test images) and the
same 1,050 drone-free COCO photos. Synthetic images are only ever used for training.

| Run | Training data | What it tests |
|---|---|---|
| `synth_only` | 0 real + synthetic | How far synthetic data alone gets you (the sim-to-real gap) |
| `low_real` vs `low_real_synth` | 1,000 real, with/without 5,000 synthetic | Does synthetic data help when real data is scarce? |
| `full_cont` vs `full_synth` | v2 fine-tuned 10 more epochs, with/without synthetic | Does it still help a strong model? `full_cont` is the fair control: same extra training, no synthetic data |

## Speed

On an M5 Max Mac Studio with Blender 5.3 (EEVEE): 5,000 scenes in about 7 minutes, i.e. roughly
0.1 s per labeled scene, then about 10 minutes to composite 10,000 training images.

## Run it

Needs [Blender](https://www.blender.org/download/) 4.2+ and a checkout of
[drone-detector](https://github.com/ovbrav/drone-detector) with its data and Python environment.

```bash
# 1. Render scenes (resumable; 4 Blender processes in parallel)
COUNT=5000 JOBS=4 scripts/render_all.sh

# 2. Real drone-free backgrounds, cut from TRAINING photos only
python scripts/extract_backgrounds.py ../drone-detector/data/subset/train backgrounds/seraphim --max 3000

# 3. Composite into a YOLO dataset (2 variants per render) and eyeball the labels
python -m synth.compose --renders renders --out dataset/synth --variants 2 --backgrounds backgrounds/seraphim
python scripts/preview.py dataset/synth --out docs/preview.jpg

# 4. Train + evaluate every model, then build results/summary.md and the chart
DD=../drone-detector scripts/run_experiments.sh
python scripts/make_chart.py
```

Tests (no Blender needed; the render smoke test runs if `bpy` is installed): `python -m pytest -q`

## Limits

- Drones are built from simple shapes, not detailed 3D models; at a distance that matters less than up close.
- Real-photo backgrounds come from the same dataset family as the test set (training split only), which
  helps realism but means results on very different cameras may differ.

## Credits

Real backgrounds and test images: [Seraphim drone detection dataset](https://huggingface.co/datasets/lgrzybowski/seraphim-drone-detection-dataset)
(CC BY 4.0). Drone-free test photos: COCO 2017 (Flickr, various CC licenses). Code: MIT.
