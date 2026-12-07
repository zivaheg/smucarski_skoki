# Domen Prevc 254.5 m jump: posture re-analysis

## Scope and reliability

The corrected run measures the live broadcast from 15.9–31.1 s and the slow-motion replay
from 57.7–81.4 s at 0.1 s intervals. It excludes the crowd, later celebration, and the static
lower-left athlete portrait. The live pass supplies image location; the phase-matched replay
supplies the higher-resolution posture in `fused_timeline`.

| pass | samples | subject location | body pose | ski geometry |
|---|---:|---:|---:|---:|
| live/primary | 153 | 100.0% | 77.1% | 69.3% |
| slow-motion replay | 238 | 100.0% | 97.9% | 97.1% |

The missing live poses are mainly the very wide landing/out-run shot. The annotated video
shows a cyan location box without a skeleton in those frames. This is deliberate: the jumper
is too small for defensible joint estimates.

## What the measurements show

The most useful pattern is a rapid transition into a low-drag, extended flight posture:

* In the first 10–25% of flight, the replay's median body-to-ski angle is 1.7° in the
  side/oblique frames where that 2-D measure is valid. The hips are still comparatively open
  (median 159.2°) and the knees almost straight (171.6°).
* In the central 25–75% of flight, median knee angle stays exceptionally stable at about
  171–172°. Median hip angle is about 128–130°, showing the torso folded forward while the
  legs remain extended.
* The projected ski V opens strongly: the frontal replay gives median V angles of 52.2° in
  the 25–50% interval and 59.4° in the 50–75% interval. These are image-plane projections,
  not calibrated 3-D ski angles.
* The estimated body centre of mass remains roughly 0.7 body lengths ahead of the ankles
  along the ski direction through most of the central flight. This is a body-relative image
  measure, not a location on the hill.
* In the final 10% before contact, the skis close (median projected V 2.7°), the body-to-ski
  angle rises (42.5° in the available side views), the hips open to about 140°, and the knees
  begin to flex (median 164.6°). That is a clear, coordinated landing transition rather than
  an early loss of flight posture.

The official result adds useful context: 254.5 m from gate 12 at 103.1 km/h, with 0.32 m/s
wind and −4.6 wind-compensation points. The FIS hill data are HS 240 m and K 200 m. Sources:
[official results](https://medias3.fis-ski.com/pdf/2025/JP/3190/2025JP3190RL.pdf),
[FIS event report](https://www.fis-ski.com/ski-jumping/news/2024-25/prevc-produces-astounding-world-record-as-lanisek-wins-in-planica),
and [FIS hill certificate](https://medias3.fis-ski.com/pdf/homologations/JP/SLO/FLY3_SLO_Planica_HS240.pdf).

## Interpretation

This single video cannot prove why the jump was record-breaking. It does, however, support a
useful hypothesis: Prevc combined a fast in-run with a very quick reduction of body-to-ski
angle, long knee extension, a deep and stable forward hip position, a large V configuration,
and a late landing transition. That combination is consistent with preserving speed while
maintaining a large lifting surface for most of the flight.

The data should not be read as a metric 3-D trajectory. Hill dimensions alone cannot calibrate
the broadcast cameras because they pan, zoom, and change viewpoint. A causal comparison would
need several jumps from the same camera setup (ideally competitors and Prevc's shorter first
round), synchronized wind data, and either camera calibration points or a second camera.

## Artifacts

* `sj.posture.json`: full measurements, definitions, event/hill metadata, coverage, and fused
  primary/replay timeline.
* `sj.posture.csv`: flat scalar table.
* `sj_posture_debug.mp4`: annotated clips with subject box, skeleton, skis, phase, and angles.
* `sj_posture_angles.png`: phase-aligned posture plot.

