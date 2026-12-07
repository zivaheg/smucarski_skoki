# Planica 10 m wind-angle lookup

This is the readable slice of the full 5 m guide. Positive wind is headwind; negative is tailwind. Each cell is **air-relative AoA engineering centre / ground-referenced ski pitch / V opening / body-to-ski safe band**, in degrees. It assumes wind along the local hill tangent, zero independent updraft, zero crosswind, and low turbulence.

The AoA centre uses an explicitly provisional 1.0° per 1 m/s interpolation inside the published flying-hill bound (maximum reported optimum adjustment 4.9°). It is not a measured universal response. Use `distance_longitudinal_guide.csv` for the directional AoA band and evidence flags.

| Distance | −1.0 m/s | −0.5 m/s | 0.0 m/s | +0.5 m/s | +1.0 m/s | n |
|---:|---:|---:|---:|---:|---:|---:|
| 10 m | 19.7 / 8.4 / 31.4 / 12–20 | 19.2 / 7.9 / 31.4 / 12–20 | 18.7 / 7.4 / 31.4 / 12–20 | 18.2 / 6.8 / 31.4 / 12–20 | 17.7 / 6.3 / 31.4 / 12–20 | 102 |
| 20 m | 23.6 / 7.8 / 34.7 / 8–16 | 23.1 / 7.2 / 34.7 / 8–16 | 22.6 / 6.7 / 34.7 / 8–16 | 22.1 / 6.1 / 34.7 / 8–16 | 21.6 / 5.5 / 34.7 / 8–16 | 102 |
| 30 m | 24.9 / 4.9 / 32.6 / 5–12 | 24.4 / 4.4 / 32.6 / 5–12 | 23.9 / 3.8 / 32.6 / 5–12 | 23.4 / 3.3 / 32.6 / 5–12 | 22.9 / 2.7 / 32.6 / 5–12 | 102 |
| 40 m | 26.9 / 3.2 / 31.6 / 5–12 | 26.4 / 2.7 / 31.6 / 5–12 | 25.9 / 2.2 / 31.6 / 5–12 | 25.4 / 1.7 / 31.6 / 5–12 | 24.9 / 1.2 / 31.6 / 5–12 | 102 |
| 50 m | 27.4 / 0.9 / 30.5 / 5–12 | 26.9 / 0.4 / 30.5 / 5–12 | 26.4 / -0.0 / 30.5 / 5–12 | 25.9 / -0.5 / 30.5 / 5–12 | 25.4 / -1.0 / 30.5 / 5–12 | 102 |
| 60 m | 28.6 / -0.5 / 29.7 / 5–12 | 28.1 / -0.9 / 29.7 / 5–12 | 27.6 / -1.4 / 29.7 / 5–12 | 27.1 / -1.8 / 29.7 / 5–12 | 26.6 / -2.3 / 29.7 / 5–12 | 102 |
| 70 m | 29.5 / -1.5 / 28.2 / 5–12 | 29.0 / -2.0 / 28.2 / 5–12 | 28.5 / -2.4 / 28.2 / 5–12 | 28.0 / -2.9 / 28.2 / 5–12 | 27.5 / -3.3 / 28.2 / 5–12 | 102 |
| 80 m | 30.1 / -2.5 / 27.1 / 5–12 | 29.6 / -3.0 / 27.1 / 5–12 | 29.1 / -3.4 / 27.1 / 5–12 | 28.6 / -3.9 / 27.1 / 5–12 | 28.1 / -4.4 / 27.1 / 5–12 | 102 |
| 90 m | 30.6 / -3.0 / 26.9 / 5–12 | 30.1 / -3.5 / 26.9 / 5–12 | 29.6 / -4.0 / 26.9 / 5–12 | 29.1 / -4.5 / 26.9 / 5–12 | 28.6 / -5.0 / 26.9 / 5–12 | 102 |
| 100 m | 30.8 / -3.7 / 25.8 / 5–12 | 30.3 / -4.2 / 25.8 / 5–12 | 29.8 / -4.8 / 25.8 / 5–12 | 29.3 / -5.2 / 25.8 / 5–12 | 28.8 / -5.8 / 25.8 / 5–12 | 102 |
| 110 m | 31.2 / -4.1 / 26.0 / 5–12 | 30.7 / -4.6 / 26.0 / 5–12 | 30.2 / -5.1 / 26.0 / 5–12 | 29.7 / -5.6 / 26.0 / 5–12 | 29.2 / -6.1 / 26.0 / 5–12 | 102 |
| 120 m | 32.4 / -3.5 / 26.0 / 5–12 | 31.9 / -4.0 / 26.0 / 5–12 | 31.4 / -4.5 / 26.0 / 5–12 | 30.9 / -5.0 / 26.0 / 5–12 | 30.4 / -5.5 / 26.0 / 5–12 | 102 |
| 130 m | 33.1 / -3.2 / 26.4 / 5–12 | 32.6 / -3.7 / 26.4 / 5–12 | 32.1 / -4.2 / 26.4 / 5–12 | 31.6 / -4.7 / 26.4 / 5–12 | 31.1 / -5.2 / 26.4 / 5–12 | 102 |
| 140 m | 33.6 / -3.0 / 25.7 / 5–12 | 33.1 / -3.5 / 25.7 / 5–12 | 32.6 / -4.0 / 25.7 / 5–12 | 32.1 / -4.5 / 25.7 / 5–12 | 31.6 / -5.0 / 25.7 / 5–12 | 102 |
| 150 m | 33.9 / -2.8 / 26.3 / 5–12 | 33.4 / -3.3 / 26.3 / 5–12 | 32.9 / -3.8 / 26.3 / 5–12 | 32.4 / -4.3 / 26.3 / 5–12 | 31.9 / -4.8 / 26.3 / 5–12 | 102 |
| 160 m | 34.4 / -2.4 / 26.7 / 5–12 | 33.9 / -2.9 / 26.7 / 5–12 | 33.4 / -3.4 / 26.7 / 5–12 | 32.9 / -3.8 / 26.7 / 5–12 | 32.4 / -4.3 / 26.7 / 5–12 | 102 |
| 170 m | 34.4 / -2.6 / 27.1 / 5–12 | 33.9 / -3.0 / 27.1 / 5–12 | 33.4 / -3.5 / 27.1 / 5–12 | 32.9 / -4.0 / 27.1 / 5–12 | 32.4 / -4.5 / 27.1 / 5–12 | 102 |
| 180 m | 35.1 / -1.8 / 28.0 / 6–14 | 34.6 / -2.2 / 28.0 / 6–14 | 34.1 / -2.7 / 28.0 / 6–14 | 33.6 / -3.2 / 28.0 / 6–14 | 33.1 / -3.6 / 28.0 / 6–14 | 102 |
| 190 m | 34.5 / -2.7 / 30.6 / 8–16 | 34.0 / -3.1 / 30.6 / 8–16 | 33.5 / -3.6 / 30.6 / 8–16 | 33.0 / -4.0 / 30.6 / 8–16 | 32.5 / -4.5 / 30.6 / 8–16 | 102 |
| 200 m | 32.3 / -4.9 / 26.6 / 11–20 | 31.8 / -5.3 / 26.6 / 11–20 | 31.3 / -5.7 / 26.6 / 11–20 | 30.8 / -6.2 / 26.6 / 11–20 | 30.3 / -6.6 / 26.6 / 11–20 | 101 |
| 210 m | 29.9 / -7.1 / 23.4 / 14–24 | 29.4 / -7.5 / 23.4 / 14–24 | 28.9 / -7.9 / 23.4 / 14–24 | 28.4 / -8.4 / 23.4 / 14–24 | 27.9 / -8.8 / 23.4 / 14–24 | 87 |
| 220 m | 28.0 / -8.7 / 22.9 / 18–29 | 27.5 / -9.1 / 22.9 / 18–29 | 27.0 / -9.5 / 22.9 / 18–29 | 26.5 / -9.9 / 22.9 / 18–29 | 26.0 / -10.4 / 22.9 / 18–29 | 47 |

## Non-negotiable interpretation rules

- **0–35 m:** the cell is a comparison prior, not a coaching command. Published models show that local early headwind can help or hurt depending on the athlete's drag/lift polar; a universal sign does not exist there.
- **After 200 m:** the local reference becomes survivor-biased because only jumps that reached the distance remain. At 220 m only part of the 102-jump reference cohort is still represented.
- **Crosswind below 3 m/s:** do not manufacture a left/right ski asymmetry. The research-supported default is symmetry; use the computed crossflow angle as a disturbance indicator.
- **Gust scale above 0.30 m/s:** the fixed centre should not be treated as an optimum. Use the athlete's safe central posture and preserve pitching margin.
- **Roll/edge:** the project sensor roll is shown in the CSV as a reference only. It is not interchangeable with the 5–10° isolated-ski edge range from wind-tunnel work.
