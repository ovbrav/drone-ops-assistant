# Sensor fusion: microphone + camera

This repo is the "ears" half of a small counter-drone sensing stack:

| Piece | Repo | What it gives |
|---|---|---|
| Eyes | [drone-detector](https://github.com/ovbrav/drone-detector) | YOLO box + confidence per video frame |
| Tracking | [drone-tracker](https://github.com/ovbrav/drone-tracker) | track IDs, speed, heading, zone alerts (`tracks.csv`) |
| Ears | **drone-audio** (this repo) | drone probability per second of sound |

## Why bother with two sensors?

The camera and the microphone fail in different places:

| Situation | Camera | Microphone |
|---|---|---|
| Drone is a few pixels wide, or behind trees | often misses | still hears it (this dataset has drones out of frame at up to ~2 km) |
| Night, fog, glare | misses | unaffected |
| Loud wind, traffic, power tools | unaffected | recall drops (see recall-vs-SNR curve) |
| Bird or kite in frame | can false-alarm | ignores it |
| "Where is it?" | yes | no (one mic = presence only) |

## How the fusion works (`droneaudio/fusion.py`)

Every 0.5 s we take the audio probability `a` and the best camera detection confidence `v`
and add their evidence in log-odds, assuming the two sensors make independent mistakes:

    logit(p_fused) = logit(prior) + w_a·(logit(a) − logit(prior)) + w_v·(logit(v) − logit(prior))

A sensor that is missing (no camera on that side, mic muted) simply adds no evidence. The
weights `w_a`, `w_v` let an operator trust one sensor less, for example on a windy day.

On top of the number, each time step gets a status an operator can act on:

| Status | Meaning | Suggested action |
|---|---|---|
| `CONFIRMED` | heard and seen | track it; position is known |
| `HEARD` | heard, not seen | drone likely out of frame: pan or zoom the camera |
| `SEEN` | seen, not heard | far away or loud surroundings: keep tracking |
| `CLEAR` | neither | nothing to do |

## Try it

```bash
# camera side (in the drone-tracker repo)
python -m dronetrack run clip.mp4 --out-dir out/clip
# ears + fusion (in this repo): scores the video's own soundtrack
python scripts/fuse.py clip.mp4 --tracks ../drone-tracker/out/clip/tracks.csv --out results/fusion/clip.csv
```

## Honest limits

- The weights are not learned: there is no public dataset with synchronized video, audio and
  labels for the same drone flights, so the fusion rule is reasoned, not trained. Collecting
  that data is the obvious next step.
- "Independent mistakes" is an assumption. A loud engine nearby could fool the mic while its
  vehicle also fools the camera.
- One microphone gives presence, not direction. A small mic array (4+ mics) would give
  bearing, which could point the camera automatically.
