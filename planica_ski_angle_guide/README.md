# Planica distance-resolved ski-angle and wind guide

## Result

The guide now follows the jump every **5 m from the table to 240 m**, rather than dividing it into three flight phases. A readable lookup is shown every 10 m, which is also the spatial resolution recommended in the mechanistic wind-compensation literature for resolving local posture changes and gusts.

The central result is [distance_wind_lookup.md](distance_wind_lookup.md). Each wind cell contains:

`air-relative ski AoA / ground-referenced ski pitch / V opening / body-to-ski safe band`

The full files preserve all important wind dimensions:

- signed longitudinal wind from −2 to +2 m/s in 0.25 m/s steps;
- distance along the Planica flight in 5 m steps;
- wind direction in the vertical plane relative to the hill tangent;
- independent updraft or downdraft;
- crosswind magnitude;
- turbulence/gust scale;
- local relative air speed and relative airflow direction;
- an explicit warning where the athlete/equipment aerodynamic polar prevents a universal answer.

This is substantially more specific than the old phase matrix, but it is still an **engineering prior**, not a universal coaching prescription. No published study and no current project variable can support one exact optimal tuple for every athlete and every wind vector.

## What “normal competition wind” means here

Positive values mean headwind and negative values mean tailwind, matching the FIS result sheets and the wind-optimisation papers.

Recent official Planica results put the useful broadcast-scale range near **−1.0 to +0.6 m/s**: the 2024 final round ranged from −1.00 to −0.22 m/s, while the 2025 final round ranged from −0.24 to +0.58 m/s. The readable matrix therefore uses −1.0, −0.5, 0, +0.5, and +1.0 m/s. [FIS Planica 2024 results](https://medias2.fis-ski.com/pdf/2024/JP/3188/2024JP3188RL.pdf), [FIS Planica 2025 results](https://medias3.fis-ski.com/pdf/2025/JP/3190/2025JP3190RL.pdf)

The local 203-flight archive contains individual zone values from about −1.78 to +2.44 m/s, so the detailed engineering grid extends to ±2 m/s. The ±4 m/s scenarios in the published flying-hill optimisation are retained only as a research bound, not presented as ordinary Planica competition conditions. [Jung, Müller, and Staat (2019)](https://pubmed.ncbi.nlm.nih.gov/30940358/)

## The important wind factors

The broadcast number is only a weighted, time-averaged tangential component. It does not identify the complete wind experienced by the athlete. For posture analysis the important factors are:

1. **Longitudinal sign and speed.** A steady headwind increases relative air speed. In whole-flight optimisation, the best ski AoA was lower in headwind and higher in tailwind.
2. **Where the wind acts.** Wind over the first tens of metres can have the opposite distance effect from the same wind later in the flight. Its sign depends on the athlete's drag/lift polar.
3. **Vertical-plane direction.** Two winds with the same tangential component but different up/down angles change the relative-flow angle and the required ground-referenced ski pitch.
4. **Crosswind.** It introduces crossflow, yaw force, roll moment, and a stability task. The local archive stores only magnitude, not the side.
5. **Gust size and turbulence.** An aggressive low body-to-ski angle can be efficient but can also sit near the pitching-stability boundary. A fixed “optimum angle” is the wrong output in a gust.
6. **The athlete/equipment aerodynamic polar.** Suit, body size, ski, posture, and individual technique determine the drag and lift areas. This is especially important during the early-flight reverse-wind region.
7. **Relative air speed, not ground speed alone.** Aerodynamic force scales with the square of relative airflow speed. The guide therefore computes the air-relative vector at every distance.

These are not speculative additions. Mechanistic studies identify wind speed, wind direction, flight location, athlete/equipment performance, hill size, and landing profile as joint determinants of wind effect. They recommend simultaneous kinematic and wind data at least every 10 m. [Jung, Müller, and Virmavirta (2021)](https://www.sciencedirect.com/science/article/pii/S002192902100364X/pdf)

## Angle definitions

- **Air-relative ski AoA** is the mean ski-pitch direction relative to local airflow. This is the aerodynamic quantity that should respond to wind.
- **Ground-referenced ski pitch** is the orientation that a calibrated sensor or reconstructed 3D ski would report relative to horizontal. It is not equal to AoA because the airflow is already descending steeply.
- **V opening** is the direct project channel for the angle between the skis.
- **Body-to-ski angle β** is a whole-body posture variable. Published optimisation generally pushes it toward the smallest athlete-specific stable value for most of the flight and increases it for landing preparation.
- **Hip angle γ** is included as a safe external-literature envelope in the CSV, but it is not recoverable from the ski sensors alone.
- **Project roll/edge** is retained as a descriptive sensor reference. It is not interchangeable with the 5–10° isolated-ski edge optimum reported in wind-tunnel work because the coordinate frames and system constraints differ.

The calm Planica reference curve is derived from the 102-jump long-flight reference half of the 203 accepted flights. Its median air-relative AoA rises from about 19° at 10 m, through about 30° at 100 m, to about 34° at 180 m. V opening establishes rapidly around 31–35° in the first 10–30 m, then remains mostly in the 26–32° region before landing preparation. These are observed reference values, not proof of causal optima.

## How the numeric wind correction is handled

The strongest flying-hill optimisation result is directional: headwind requires a lower optimal AoA and tailwind a higher one. Across the simulated wind scenarios, the largest optimal AoA adjustment was 4.9°, and adopting the wind-specific solution improved flying-hill distance by as much as 6.4 m. The paper does **not** publish a universal transferable degrees-per-m/s coefficient. [Jung, Müller, and Staat (2019)](https://pubmed.ncbi.nlm.nih.gov/30940358/)

The guide therefore outputs two things:

- a **directional band** bounded by the published 4.9° result; and
- a clearly labelled **engineering centre** using 1.0° of AoA change per 1 m/s, lower in headwind and higher in tailwind.

That 1.0°/m/s centre is an interpolation prior, deliberately inside the published bound. It is useful for a simulator and for comparing jumps, but it must be replaced by an athlete-specific Planica optimiser before it becomes a coaching instruction.

The wind geometry is not interpolated: it is computed from the median Planica velocity vector, the local landing-hill tangent, the requested wind direction, updraft/downdraft, and crosswind. This produces the ground-referenced ski pitch required to realize the chosen air-relative AoA.

## Why the first 30–35 m cannot have one universal wind rule

A 2022 simulation compared two equal-distance jumps with different drag/lift time courses. When wind acted only in early flight, one aerodynamic polar gained from headwind while the other showed the reverse: tailwind increased and headwind decreased distance until a turnover around 31–33 m in that 133 m reference jump. The authors attribute the difference mainly to early drag. [Virmavirta and Kivekäs (2022)](https://jyx.jyu.fi/bitstream/handle/123456789/80866/1-s2.0-S0021929022001531-main.pdf)

The turnover distance also changed markedly when the vertical-plane wind direction was moved ±20° from the landing-slope tangent. It would be scientifically wrong to scale the 31–33 m value directly to Planica and pretend it is universal. The guide flags 0–35 m as athlete-polar-dependent. A professional Planica system needs to estimate each athlete's current drag and lift areas from dense kinematics and wind.

## Crosswind and turbulence rules

The available CFD evidence found small lateral-wind forces and moments below about 3 m/s, with materially stronger effects above 4.5 m/s. Yaw/roll asymmetry reduced aerodynamic performance. [Hu, Tang, and Liu (2024)](https://www.mdpi.com/2076-3417/14/4/1390)

Therefore this guide does not invent a left/right ski-angle correction for normal crosswind. Below 3 m/s it recommends maintaining symmetry and reports the crossflow angle as a stability load. At 3–4.5 m/s it raises a yaw/roll monitoring warning. Above 4.5 m/s it leaves the normal guide and treats the condition as a stability hazard.

For gust/turbulence scale:

- up to 0.15 m/s: use the performance prior;
- 0.15–0.30 m/s: use the safe centre of the athlete's range, not the aggressive limit;
- above 0.30 m/s: do not claim a fixed numeric optimum; prioritize symmetry and pitching margin.

Those thresholds are operational categories tied to the local archive distribution, not established universal physiological limits.

## What this says about Prevc and Wellinger

The official 2025 values for the compared final-round jumps were almost identical in displayed average wind: Domen Prevc +0.32 m/s and Andreas Wellinger +0.33 m/s, from the same gate, with similar in-run speed. That controls one broadcast variable; it does not prove that the local 3D wind field was identical over every 10 m of flight.

The video work found a much smaller projected early body-to-ski angle for Prevc than for Wellinger. The literature makes that a plausible performance mechanism: a smaller β can increase distance, especially in headwind, but only if the athlete can keep the pitching moment stable. Wellinger's jump could still be very good with a larger projected β because there is no single winning posture. Take-off impulse, velocity direction, individual drag/lift polar, transition timing, ski AoA, V geometry, and stability all trade against one another; published optimisation has also found substantially different angle time courses with similar jump lengths.

The scientifically defensible comparison is therefore not “Prevc used 2° and Wellinger used 20°, so the angle explains 18 m.” It is: **Prevc appears to have established a more aggressive low-β configuration early and sustained an efficient air-relative AoA/V combination, while Wellinger used a less aggressive but still effective individual solution.** Dense local wind would be needed to say how much of the distance difference came from posture rather than an unobserved wind patch.

## Selection bias after 200 m

All 102 reference jumps contribute through roughly 195 m. After that, the curve increasingly describes only jumps that survived to the distance: 95 contribute at 205 m, 65 at 215 m, 31 at 225 m, 9 at 235 m, and only 3 at 240 m. The late curve is useful for landing-preparation description, but it is not an unbiased ideal for an ordinary jump. There are no local instrumented reference flights at the 254.5 m record distance.

## What would make this valuable to Planica professionals

The professional product should not be a generic colour matrix. It should be a **Planica athlete-specific digital twin**:

1. measure signed 3D wind and athlete kinematics at least every 10 m;
2. reconstruct true ski/body orientation in a verified coordinate frame;
3. use inverse dynamics to estimate the athlete's current drag and lift areas along the flight;
4. fit repeated jumps hierarchically so each athlete has an individual baseline and wind response;
5. optimize the whole 0–240 m angle time course under joint-rate, pitching-moment, landing, and gust-robustness constraints;
6. validate recommendations prospectively with coaches and hill safety staff.

That would answer something slow-motion video cannot: not merely what posture was visible, but **how much distance each athlete lost or gained in the actual spatial wind field, and what safe change would have improved that specific jump**. The current guide is the prior and data schema for that system, not its final validated coaching output.

## Files

- [distance_wind_lookup.md](distance_wind_lookup.md): human-readable 10 m × five-wind matrix.
- [distance_reference_5m.csv](distance_reference_5m.csv): Planica reference medians and interquartile ranges every 5 m, with sample counts.
- [distance_longitudinal_guide.csv](distance_longitudinal_guide.csv): every 5 m × longitudinal wind from −2 to +2 m/s in 0.25 m/s steps.
- [wind_vector_sensitivity.csv](wind_vector_sensitivity.csv): 10 m grid crossing longitudinal wind, ±20° direction offsets, up/down wind, crosswind, and turbulence.
- [competition_wind_range_basis.csv](competition_wind_range_basis.csv): official and local range justification.
- [distance_guide_evidence.csv](distance_guide_evidence.csv): primary-source findings and exactly how each is used.
- [distance_guide_summary.json](distance_guide_summary.json): machine-readable conventions and bounds.
- [build_distance_wind_guide.py](build_distance_wind_guide.py): reproducible generator.

The earlier phase-level outputs remain in the folder for auditability, but the distance-resolved files supersede them for interpretation.

Run the new analysis from the repository root:

```powershell
$env:PYTHONPATH = (Resolve-Path '.video_tools').Path
python planica_ski_angle_guide/build_distance_wind_guide.py
```

This is a research prototype for analysts, coaches, and hill owners. It is not an athlete instruction or safety clearance.
