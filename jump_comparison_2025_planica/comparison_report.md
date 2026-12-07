# Planica 2025 jump comparison

Source video: [FIS competition highlights](https://www.youtube.com/watch?v=VHLqGK5DOyg),
30 March 2025. Official data: [FIS results PDF](https://www.fis-ski.com/DB/pdf/2025/JP/3190/2025JP3190RL.pdf)
and [FIS event report](https://www.fis-ski.com/ski-jumping/news/2024-25/prevc-produces-astounding-world-record-as-lanisek-wins-in-planica).

## Extracted jumps

| clip | source interval | athlete / round | distance |
|---|---:|---|---:|
| `01_domen_prevc_245.0m_round1.mp4` | 00:12.8–00:28.0 | Domen Prevc, first round | 245.0 m |
| `02_anze_lanisek_247.5m_round1.mp4` | 00:42.6–00:59.0 | Anže Lanišek, first round | 247.5 m |
| `03_andreas_wellinger_236.5m_final.mp4` | 01:12.8–01:28.5 | Andreas Wellinger, final | 236.5 m |
| `04_domen_prevc_254.5m_world_record.mp4` | 01:39.0–02:09.0 | Domen Prevc, final, with replay | 254.5 m |
| `05_anze_lanisek_241.5m_final.mp4` | 02:15.5–02:36.5 | Anže Lanišek, final | 241.5 m |

`takeoff_aligned_comparison.mp4` places all five live jumps on one takeoff-aligned screen. The
comparison was rebuilt frame by frame from the 25 fps source. The common reference is the
end-of-table transition: takeoff extension is complete, the skis are still parallel, and the
jumper is entering the first airborne frame. The remaining uncertainty is approximately one
source frame (±0.04 s); this is still visual alignment rather than official timing.

| jump | previous reference | corrected reference | change |
|---|---:|---:|---:|
| Prevc 245.0 m, R1 | 5.92 s | 5.96 s | +0.04 s |
| Lanišek 247.5 m, R1 | 2.80 s | 2.88 s | +0.08 s |
| Wellinger 236.5 m, final | 6.00 s | 6.08 s | +0.08 s |
| Prevc 254.5 m, final | 5.80 s | 5.84 s | +0.04 s |
| Lanišek 241.5 m, final | 6.00 s | 5.72 s | −0.28 s |

The large correction to Lanišek's final jump removes the apparent displacement seen in the old
phase sheet. It was a synchronization artefact, not evidence that the gate-11 jump was physically
several metres ahead at the same elapsed flight time. The other four corrections are only one or
two frames and do not materially change their comparison. `takeoff_reference_frames.jpg` exposes
the five selected reference frames, while `alignment_manifest.csv` records the timing choices and
`archive_before_realign/` preserves the earlier outputs.
The first phase-sheet column is labelled +0.32 s because eight frames is the nearest exact 25 fps
sample to the former nominal +0.3 s column.

## Official comparison

Positive wind values in this table are headwind. Headwind produces negative wind points because
it is expected to help the jumper.

| jump | speed | gate | wind | wind points | gate points | style | round total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prevc 245.0 m, R1 | 103.7 km/h | 13 | +0.09 m/s | −1.3 | 0.0 | 57.0 | 229.7 |
| Lanišek 247.5 m, R1 | 104.0 km/h | 13 | +0.15 m/s | −2.2 | 0.0 | 58.5 | 233.3 |
| Wellinger 236.5 m, final | 103.5 km/h | 12 | +0.33 m/s | −4.8 | +18.0 | 58.5 | 235.5 |
| Prevc 254.5 m, final | 103.1 km/h | 12 | +0.32 m/s | −4.6 | +18.0 | 46.5 | 245.3 |
| Lanišek 241.5 m, final | 102.3 km/h | 11 | +0.53 m/s | −7.6 | +27.1 | 59.5 | 248.8 |

The broadcast's final-round `WIND/GATE` number is the sum of gate and wind compensation. It is
not the wind reading. For example, Prevc's displayed +13.4 is +18.0 for gate minus 4.6 for
headwind. Lanišek's +19.5 is +27.1 minus 7.6.

## What the controlled comparisons show

### Prevc versus Wellinger: the cleanest control

Both jumped from gate 12. Their measured headwind was essentially identical (+0.32 versus
+0.33 m/s), and Wellinger actually had the higher inrun speed (103.5 versus 103.1 km/h). Prevc
still went 18.0 m farther. Wind, gate, and measured speed therefore cannot explain the record.
The main difference has to be the takeoff/early-flight state and the efficiency of the ensuing
flight, although the broadcast cannot separate takeoff force from takeoff direction.

### Prevc versus Lanišek in the final

Lanišek did not have the same inrun: the jury moved him from gate 12 to gate 11 after the record.
He also had more headwind (+0.53 versus +0.32 m/s), but his takeoff speed was 0.8 km/h lower.
Using the FIS compensation values as distance equivalents, Prevc's one-gate advantage is worth
about 7.6 m and Lanišek's additional headwind is worth about 2.5 m. The net expected advantage
for Prevc is therefore about 5.1 m, while the actual distance difference is 13.0 m. Roughly 8 m
of the gap remains after the official gate/wind correction. This is an estimate from the scoring
model, not a physical reconstruction.

Lanišek won because his final landing earned 59.5 style points versus Prevc's 46.5, and because
the lower gate gave him more gate compensation. Prevc's compensated distance component was
still better.

### Prevc versus himself

The record was 9.5 m longer than his first-round 245.0 m even though it came from one gate lower.
The record jump had 0.23 m/s more measured headwind. Converting the official gate and wind
factors into distance equivalents makes the final-round environment about 4.7 m worse overall
than his first-round environment; the residual performance difference is about 14 m. Cross-round
comparisons are less controlled than the Wellinger comparison, but this is strong evidence that
the record was an exceptional execution rather than a wind gift.

## What is visible in the footage

The clearest technical difference remains the first second after takeoff. Reinspection of five
side-view frames from 0.72–1.04 s after the corrected reference (`early_flight_comparison.jpg`)
preserves the original ordering. The earlier manual median projected
body-to-ski angle was about 2.9° for the record, compared with 9.4° for Prevc's 245 m jump,
12.1° for Lanišek's 247.5 m jump, and 20.9° for Wellinger's 236.5 m jump. These are 2-D screen
measurements from the same broadcast camera sequence, not calibrated 3-D angles. They have not
been promoted to higher-precision values merely because the synchronization improved. The
one-to-two-frame adjustments do not change the large, consistent visual difference: the record
still shows the fastest transition into a nearly parallel, low-drag flight posture.

The record jump also shows:

- long, extended legs and a deep forward hip position after the early transition;
- no obvious arm correction, roll, or ski wobble through the central flight;
- the flat posture held very late, with the landing preparation delayed until the final part;
- a very deep/squat landing because the flight had carried beyond the normal safe telemark area.

The earlier multi-pass analysis of the record replay found the same pattern: about 1.7° median
body-to-ski angle in early flight, stable knees around 171–172°, and a large projected ski V in
the central flight. Those absolute values should be treated as video-derived estimates.

## Interpretation

The best-supported explanation is a combination of an unusually effective takeoff and an
exceptionally rapid, stable transition into Prevc's low-drag flight system. The modest headwind
helped, but it was not exceptional among these jumps: Wellinger had virtually the same official
wind and Lanišek had more. The record footage is especially notable for how little energy appears
to be lost to posture changes or corrections.

What the video cannot establish is the exact takeoff impulse, angle of attack, aerodynamic force,
or the wind encountered at every point of the trajectory. The official wind number is an
aggregate used for compensation; it is not a full time-varying wind field. FIS rules require wind
measurements along the landing slope, but local gusts and the timing of those gusts can still
matter. Therefore the defensible conclusion is not that wind had zero influence, but that the
record cannot plausibly be explained by the published wind/gate conditions alone.
