# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify an irregularly sampled vibration series and estimate when its
baseline changed: `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, or `insufficient_data` (rules A/B/C). Pure Python 3
standard library, deterministic, no network, ~0.35 s on a 30,000-point
series (limit 1.2 s).

## Run it

```sh
python3 main.py
```

`main.py` reads every `.in` file in `MAKEFUN_INPUT_DIR` (default
`/input`) and writes the matching `.out` file in `MAKEFUN_OUTPUT_DIR`
(default `/output`). For local testing, `python3 main.py in.json
out.json` works too. Input is one JSON line,
`{"timestamps": [...], "values": [...]}`; output is one JSON line,
`{"label": ..., "onset_time": ...}` (`onset_time` is `null` unless
the label is a change).

## Method

All levels are compared in log10 amplitude, turning multiplicative
noise and steps into additive shifts.

1. **Floor removal.** Inactive periods log low "floor" readings far
   below the active level. The largest gap in sorted log values marks
   a candidate split; it counts as floor only when the low side looks
   like floor (few readings, interleaved in time with the active
   readings, drifting, or far below the active level) — not like a
   genuine pre-change baseline (stable, time-separated, >= 6 readings
   spanning >= 10 days, within 10x of the active level).
2. **Glitch removal.** A reading whose neighbours on both sides agree
   with each other but not with it is an isolated sensor glitch,
   unless the same level recurs nearby (a recurring operating level,
   not a glitch). Timestamps are kept for the span/count rules.
3. **Operating levels.** When two levels interleave in time, the
   change scan uses the upper (working) level only, so a shift in how
   often each level occurs cannot mimic a level change.
4. **Rules A/B.** Fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data`.
5. **Change-point scan.** For every split with >= 6 readings before
   (spanning >= 10 days) and >= 7 after (spanning >= 14 days), the
   log-mean before/after is compared; the best split is the candidate
   onset. A peak-based backup detector catches short spikes the
   mean scan dilutes.
6. **Shape.** Pre-onset level vs early/mid/late post-onset medians: a
   peak that recovers toward baseline is a spike; a flat plateau
   after a quick transition is a step; a level that keeps climbing
   through the end is a sustained rise. Onsets: walk back from the
   split to the midpoint crossing for steps/spikes; earliest
   14-day forward-window median above baseline for rises.
7. **Rule C.** A clear upward departure only at the very end, with
   2–5 elevated readings too recent to confirm, is
   `insufficient_data` (restart transients, returns to an earlier
   high regime, and lone glitches do not trigger it). A detected
   change whose refined onset fails the confirmation counts/spans is
   likewise unconfirmed.
8. Otherwise `no_change`.

## Local results

- Kit dev examples: **8/8 pass** with the kit's own checker
  (`examples/reference/checker/main.ts`), onsets within tolerance
  (e.g. dev-1 rise 42.02 vs 42.09; dev-7 spike 38.43 vs 38.99).
- 18 self-made synthetic cases (rule A/B/C, step across a gap, ramp,
  overshoot, full/partial spike, two-stage and slowing rises,
  restart transient, drift, weekly cycles, glitches, operating-level
  mimics): **17/18** — the one miss is an ultra-gentle two-stage
  rise (stage 1 at 1%/day against 6% noise) whose label is right but
  whose onset lands late.
- 30,000-point series: ~0.35 s per run; two runs byte-identical.

---

<sub>Entered on [make.fun](https://make.fun/?ref=weian77&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
