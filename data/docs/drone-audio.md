# drone-audio: hearing drones with a small CNN

A 120k-parameter convolutional network that listens to one second of audio at a time and says
whether a drone is flying nearby. It was trained on real outdoor drone flights (5 m to about 2 km
away) plus 50 kinds of everyday sounds as hard negatives. It was tested on flights and sounds it
never saw, and it runs entirely in the browser.

![Demo: a quiet field, a helicopter, a drone pass, a chainsaw, then quiet again](docs/demo.gif)

*The demo plays a 30-second scene: a quiet field, a helicopter, a real drone pass, a chainsaw, then
the field again. Top strip: what the model hears (log-mel spectrogram). Bottom strip: drone
probability. The alarm fires when the 2-second average crosses the threshold.*

It's the "ears" half of a small counter-drone sensing stack, next to
[drone-detector](https://github.com/ovbrav/drone-detector) (camera, YOLO) and
[drone-tracker](https://github.com/ovbrav/drone-tracker) (tracking and alerts). See
[docs/FUSION.md](docs/FUSION.md) for how the microphone and the camera are combined.

## Results (held-out test set)

Test data that training and threshold-setting never touched:
- **674 one-second windows from 10 drone flights.** The dataset's own interval-disjoint split
  keeps whole flights apart, so no audio is shared with training.
- **150 windows of the recording site's own background** (no drone).
- **3,232 windows of ESC-50 fold 5**, covering 50 everyday sound classes such as engines,
  helicopters, airplanes, chainsaws, wind, rain, birds and insects.

| Model | Drone recall | Precision | False alarms, everyday sounds | False alarms, site background | Recall when the drone is as loud as the noise (0 dB SNR) |
|---|---|---|---|---|---|
| Baseline: logistic regression on band statistics | 96.9% | 96.3% | 0.5% | 5.3% | 24.3% |
| CNN v1 | 100.0% | 94.7% | 1.1% | 2.7% | 86.2% |
| **CNN v2 (shipped)** | **100.0%** | **90.2%** | **2.2%** | **0.7%** | **89.9%** |
| CNN v2, 3 training seeds (mean ± sd) | 100.0 ± 0.1% | 91.5 ± 1.9% | 1.9 ± 0.4% | 0.9 ± 0.8% | 84.7 ± 4.0% |
| CNN v2, temporal split (train on the first 65% of the session, test on the last 20%) | 100.0% | 92.4% | 2.1% | 3.5% | 97.3% |

With the demo's 2-second smoothing, v2 keeps 100% recall, and false alarms drop to 1.5% on
everyday sounds and 0.0% on the site background. Full tables: [results/SUMMARY.md](results/SUMMARY.md).

**Where the CNN earns its keep is noise.** On clean audio, even a simple baseline does well. To test
robustness, the test drones were buried under held-out everyday sounds at fixed drone-to-noise
ratios:

| Drone-to-noise ratio (dB) | -20 | -15 | -10 | -5 | 0 | +5 | +10 | +20 |
|---|---|---|---|---|---|---|---|---|
| CNN v2 | 23.0% | 36.5% | 54.3% | 73.9% | **89.9%** | 97.0% | 98.7% | 99.7% |
| Baseline | 5.9% | 8.8% | 13.8% | 18.0% | 24.3% | 38.0% | 55.6% | 80.4% |

<p>
<img src="results/v2/recall_vs_snr.png" width="49%" alt="Recall vs SNR">
<img src="results/v2/false_alarms_by_class.png" width="49%" alt="False alarms on hard negative sounds">
</p>

**Hardest non-drone sounds (v2):** sea waves (12.5% of windows alarm), car horns (11.1%), mouse
clicks (10.9%), keyboard typing (10.0%) and engines (9.7%). The "obvious" lookalikes do better:
helicopter 1.4%, airplane 4.2%, chainsaw, vacuum cleaner and insects 0%.

## The bug the demo caught: v1 learned "loud = drone"

While recording the demo GIF, v1 kept alarming on the quiet field. Here's why. Drones in the
training data are usually louder than the background recorded at the same site, so v1 had partly
learned loudness as a shortcut. A loudness check confirmed it: the same test audio was played back
quieter or louder.

| | Site background false alarms at +0 / +10 / +20 dB | Drone recall at -10 / -20 / -30 dB |
|---|---|---|
| v1 | 2.7% / 4.0% / **76.7%** | 99.9% / 98.4% / 91.7% |
| **v2** | 0.7% / 0.0% / 1.3% | 100% / 100% / 100% |

The fix (v2) scales every one-second window to the same loudness before taking features
(`droneaudio/features.py`, mirrored in `web/dsp.js`). That way, the model has to judge the
*shape* of the sound (the rotor harmonics) rather than how loud it is. The test set's headline
numbers didn't flag this, because they were all recorded at the same volume. That's why the
loudness check is now part of `scripts/evaluate.py`. The trade-off is that v2 alarms a bit more
on everyday sounds (2.2% vs 1.1%).

## How it works

```
audio ─▶ 1 s window @ 16 kHz ─▶ loudness-normalise ─▶ 64-band log-mel (97 frames) ─▶ CNN ─▶ P(drone)
```

- **Model:** four conv blocks with global average pooling (`droneaudio/model.py`), 120,217
  parameters, a 484 KB ONNX file. One window takes about 0.6 ms with ONNX Runtime on a single cloud CPU core.
- **Training** (`scripts/train.py`): drones are mixed under real everyday sounds at -5 to +20 dB,
  negatives are mixed with other negatives, and audio gets random time shifts. Classes are
  balanced by sampling. The model is picked on validation (clean balanced accuracy plus recall at
  0 dB). The alarm threshold is set so that at most about 2% of validation negatives alarm.
- **Splits:** dataset segments overlap by 50%, so the dataset's leakage-free interval split is
  used, and a test (`tests/test_splits.py`) checks that no source recording appears in two splits.
- **Browser demo** (`web/`): the same log-mel features are re-implemented in JavaScript, and
  `tests/test_web_parity.py` checks them against Python. The model runs with ONNX Runtime Web
  (WebAssembly). It supports the microphone, file upload and example clips. No audio leaves the
  device.

Training on a Mac Studio (M5 Max, MPS) takes about 2 s per epoch, and the whole pipeline (3 seeds,
the temporal split, a baseline, evaluation and the demo build) finishes in about 6 minutes.

## Run it

```bash
# data: ITU ARIS drone set (CC BY 4.0) from Zenodo -> ~/Downloads, ESC-50 is cloned automatically
#   https://doi.org/10.5281/zenodo.22682338
bash scripts/run_all.sh            # venv, data prep, train, evaluate, summary, demo build, tests

python -m http.server -d web 8000  # open http://localhost:8000
python scripts/fuse.py clip.mp4 --tracks ../drone-tracker/out/clip/tracks.csv   # mic + camera fusion
```

Individual steps: `scripts/prepare_data.py`, `train.py`, `evaluate.py`, `baseline.py`,
`summarize.py`, `build_web.py`, `deploy_space.py` (static Hugging Face Space), `make_demo_gif.js`.

## Honest limits

- **One recording session, one site, three drone models, one microphone.** All drone test audio
  comes from the same day as the training audio, even though the flights are different. The
  dataset's authors found that models trained on *other* public drone recordings reached only
  57–66% balanced accuracy on this set. Expect a real drop on a new site, new drones or a new mic
  until there's more varied training data. The 100% recall should be read as "within this
  recording setup".
- **The noise test is synthetic.** Drones were mixed with recorded sounds, not recorded in real
  noisy scenes.
- **Precision depends on the mix.** The 90% figure comes from this test set's ratio of drone to
  non-drone audio. In a real deployment, where drones are rare, false alarms per hour matter more.
  At 1.5% of smoothed windows, that is still too many for unattended use without a second sensor.
  That second sensor is the point of [docs/FUSION.md](docs/FUSION.md).
- **Presence only.** One microphone can't give direction or range. A small mic array could.
- No distance labels are available per segment, so recall vs. distance couldn't be measured. The
  loudness and SNR tests are the closest proxies.

## Data and licences

- **ITU ARIS Lab. Acoustic Drone Dataset**, by İ. M. Muhacıroğlu and T. Akgül (2026), Zenodo,
  [10.5281/zenodo.22682338](https://doi.org/10.5281/zenodo.22682338), **CC BY 4.0**. It provides
  the drone and site background audio, and the drone and quiet-field demo clips come from its
  test split.
- **ESC-50**, by K. J. Piczak (2015), [github.com/karolpiczak/ESC-50](https://github.com/karolpiczak/ESC-50),
  **CC BY-NC 3.0**. It's used for training and testing only and isn't redistributed here. The
  helicopter and chainsaw demo clips come from its ESC-10 subset, which is CC BY.
- The often-used "DroneAudioDataset" (Al-Emadi et al.) was deliberately **not** used, because its
  licence forbids defence and security applications.
- Code: MIT.
