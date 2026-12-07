# Domen Prevc multi-pass fusion report

## What changed

The live broadcast and slow-motion replay are now joined as repeated observations of the same
jump rather than selecting only the nearest replay pose. The version-2 fusion:

1. aligns the recordings with a monotonic dynamic-programming match of the posture sequence;
2. maps replay samples onto the primary takeoff-to-landing clock;
3. checks whether estimated limb and torso length ratios remain physically consistent;
4. fits robust smooth-motion curves with field-specific camera-view and quality weights; and
5. reports local disagreement and observation support without changing the raw measurements.

Replay density is normalized, so four slow-motion samples do not count as four independent
votes against one live sample. A curve is reported only near actual observations; it is left
null through unsupported camera views or long gaps.

## Alignment and consistency results

The fused timeline contains 54 primary-clock phases. Alignment used 44 valid live poses and
202 valid replay poses. Coarse camera-view agreement between nearest linearly matched frames
was 29.5%; nonlinear alignment increased it to 54.5%. The median replay-clock correction was
0.06 normalized jump phase and the maximum was 0.19. The nearest aligned replay sample is at
most 0.019 phase away from a fused output point.

The body-proportion prior used 351 poses. Median consistency was 0.96 on a 0–1 scale; the least
consistent pose scored 0.54 and was downweighted rather than deleted. Absolute MediaPipe world
scale was not forced to an external height.

The V1 result was also checked at identical video timestamps. V1 uses the same MediaPipe heavy
model and a closely related detector, so it was treated as a correlated repeat run rather than
an independent vote. Median absolute differences were 2.14° for body-to-ski, 2.25° for knee,
1.60° for hip and 0.90° for projected ski V. These produce uncertainty floors of 3.17°, 3.34°,
2.37° and 1.33° respectively. Large isolated disagreements remain visible in the diagnostics;
they are downweighted and are not allowed to shift the fused central curve.

| fused quantity | observations (live + replay) | supported phases | median robust residual | median local uncertainty |
|---|---:|---:|---:|---:|
| body-to-ski 2-D | 26 + 45 | 43 / 54 | 3.28° | 4.49° |
| ski V 2-D | 32 + 176 | 54 / 54 | 3.93° | 3.51° |
| knee 2-D | 44 + 202 | 54 / 54 | 2.97° | 6.12° |
| hip 2-D | 44 + 202 | 54 / 54 | 6.11° | 7.44° |
| knee 3-D estimate | 44 + 202 | 54 / 54 | 5.14° | 8.30° |

These uncertainty values measure local cross-pass/model disagreement, not error against
laboratory motion capture. They should be used to distinguish large posture changes from small
differences that the video cannot resolve.

## External anthropometry decision

Several secondary athlete databases report Domen Prevc at 177 cm, while the current FIS
biography does not publish height or segment lengths. The 1.77 m value is retained as reference
metadata but is not imposed on the landmarks. Measuring thigh or torso proportions from press
photos would add unknown perspective, clothing and pose errors. Fixed within-video bone ratios
provide a stronger validation signal for this task.

Reference pages:

* https://www.fis-ski.com/DB/general/athlete-biography.html?competitorid=186516&sector=jp&type=result
* https://www.skijumping.pl/zawodnicy/2523/domen-prevc/
* https://www.skispringen.com/athlet/domen-prevc/

## Artifacts

* `sj.posture.fused.json` — complete raw and fused result with diagnostics.
* `sj.posture.fused.raw.csv` — all 391 original per-frame measurements.
* `sj.posture.fused.csv` — 54 aligned fused phases with uncertainty and support.
* `sj_posture_fused_angles.png` — raw/fused posture comparison.

The previous `sj.posture.*` files remain unchanged for direct comparison.
