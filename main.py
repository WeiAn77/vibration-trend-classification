#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one irregularly sampled vibration series (JSON: {"timestamps": [...],
"values": [...]}) and writes {"label": ..., "onset_time": ...}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. Pure Python 3 standard library, deterministic, no
network, no randomness.

Method (all levels in log10 amplitude, which turns multiplicative
noise/steps into additive shifts):
  1. Floor removal: inactive periods log low "floor" readings far below
     the active level. The largest gap in sorted log values marks a
     candidate floor split; it is accepted as floor only when the low
     side looks like floor (few readings, interleaved in time with the
     active readings, drifting, or far below the active level) and not
     like a genuine pre-change baseline (stable, time-separated, >= 6
     readings spanning >= 10 days, within 10x of the active level).
  2. Glitch removal: a reading whose neighbours on BOTH sides agree with
     each other but not with it is an isolated sensor glitch, unless
     the same level recurs nearby (a recurring operating level, not a
     glitch). Its timestamp is kept for span/count rules; its value is
     dropped. When two interleaved operating levels are present, the
     change scan uses the upper (working) level only, so a shift in
     how often each level occurs cannot mimic a level change.
  3. Rules A/B: fewer than 15 active readings, or active span < 14 days
     -> insufficient_data.
  4. Change-point scan: for every split with >= 6 readings before
     (spanning >= 10 days) and >= 7 after (spanning >= 14 days), compare
     the log-mean before/after. The best split is the candidate onset.
  5. Shape: compare the pre-onset level with the early-post, mid-post
     and late-post medians. A peak that recovers toward baseline is a
     spike; a flat plateau after a quick transition is a step; a level
     that keeps climbing through the end is a sustained rise.
  6. Rule C: if no change is confirmed but the last 2-5 active readings
     are clearly elevated and recent, the series is unjudgeable ->
     insufficient_data (unless the tail is a restart transient, a return
     to an earlier high regime, or a lone glitch).
  7. Otherwise no_change.
"""

import json
import math
import os
import sys
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

LOG2 = math.log10(2.0)          # 0.301 dex
FLOOR_GAP = 0.45                # dex; min log-gap for a floor candidate
STEP_MIN = 0.05                 # dex; smallest accepted step departure
RISE_MIN = 0.10                 # dex; smallest accepted total rise
SPIKE_MIN = 0.10                # dex; smallest accepted spike peak
GLITCH_DEV = 0.45               # dex; isolated-point deviation


def _median(xs):
    return median(xs)


def _log_median(vals):
    return median([math.log10(v) for v in vals])


def _window_median(times, logs, t0, t1):
    """Median of log values with t0 <= t < t1; None when empty."""
    vals = [y for t, y in zip(times, logs) if t0 <= t < t1]
    return median(vals) if vals else None


def _tail_median(times, logs, days):
    """Median of log values in the last `days` of the series."""
    if not times:
        return None
    return _window_median(times, logs, times[-1] - days, times[-1] + 1e-9)


def _interleaved(low_times, high_times):
    """True when two time-sorted clusters genuinely interleave: each
    cluster has readings on both sides of the other's median time.

    A step's pre/post clusters fail this (time-separated); recurring
    operating levels and scattered floor readings pass it.
    """
    if not low_times or not high_times:
        return False
    ml = median(low_times)
    mh = median(high_times)
    return (low_times[0] <= mh <= low_times[-1]
            and high_times[0] <= ml <= high_times[-1])


def detect_floor(times, values):
    """Return a boolean active-mask, or None when no floor is found.

    `times`/`values` are the raw series. Floor readings are the low
    cluster separated from the active level by the largest gap in
    sorted log10 values.
    """
    n = len(values)
    logs = [math.log10(v) for v in values]
    order = sorted(range(n), key=lambda i: logs[i])
    svals = [logs[i] for i in order]
    best_gap, best_i = 0.0, -1
    for i in range(n - 1):
        g = svals[i + 1] - svals[i]
        if g > best_gap:
            best_gap, best_i = g, i
    if best_gap < FLOOR_GAP or best_i < 0:
        return None
    thr = 0.5 * (svals[best_i] + svals[best_i + 1])
    low_idx = [i for i in range(n) if logs[i] <= thr]
    high_idx = [i for i in range(n) if logs[i] > thr]
    if len(low_idx) < 2 or len(high_idx) < 2:
        return None
    low_logs = [logs[i] for i in low_idx]
    high_logs = [logs[i] for i in high_idx]
    med_low = median(low_logs)
    med_high = median(high_logs)
    # The low side must sit well below the active level.
    if svals[best_i] > med_high - math.log10(5.0):
        return None
    low_times = sorted(times[i] for i in low_idx)
    high_times = sorted(times[i] for i in high_idx)
    interleaved = _interleaved(low_times, high_times)
    # Drift: first-quarter vs last-quarter median of the low side.
    q = max(1, len(low_times) // 4)
    first_q = median([logs[i] for i in low_idx
                      if times[i] <= low_times[q - 1]]) \
        if len(low_times) >= 4 else med_low
    last_q = median([logs[i] for i in low_idx
                     if times[i] >= low_times[-q]]) \
        if len(low_times) >= 4 else med_low
    drifting = abs(last_q - first_q) > LOG2
    deep = (med_high - med_low) > 1.0
    few = len(low_idx) < 6
    if interleaved or drifting or deep or few:
        return [logs[i] > thr for i in range(n)]
    return None


def remove_glitches(times, logs):
    """Mark isolated glitches. Returns list of kept indices.

    A reading is a glitch when the medians of its (up to) 3 neighbours
    on each side agree with each other but the reading deviates from
    them by more than GLITCH_DEV dex. A step edge fails the
    "both sides agree" test, so genuine transitions survive. A
    recurring level is not a glitch either: when at least two other
    readings nearby sit at the same level, the reading is kept.
    """
    n = len(logs)
    keep = [True] * n
    for i in range(n):
        left = logs[max(0, i - 3):i]
        right = logs[i + 1:i + 4]
        if len(left) < 2 or len(right) < 2:
            continue
        ml, mr = median(left), median(right)
        if abs(ml - mr) > 0.15:
            continue
        if abs(logs[i] - 0.5 * (ml + mr)) <= GLITCH_DEV:
            continue
        similar = 0
        for j in range(max(0, i - 15), min(n, i + 16)):
            if j != i and abs(logs[j] - logs[i]) < 0.15:
                similar += 1
                if similar >= 2:
                    break
        if similar < 2:
            keep[i] = False
    return keep


def upper_level_series(times, logs):
    """Restrict to the upper mode when the series is bimodal with two
    interleaved operating levels.

    Recurring operating levels (a low idle level alternating with the
    working level) otherwise confound the change scan: a shift in how
    often each level occurs moves the overall median even when no
    level changed. The working level is the upper mode; a genuine
    change moves it. Returns (times, logs) unchanged when there is no
    such split: a step's pre/post clusters are time-separated, a
    spike's peak is time-concentrated, and a smooth rise has no gap,
    so none of them qualifies.
    """
    n = len(logs)
    if n < 20:
        return times, logs
    order = sorted(range(n), key=lambda i: logs[i])
    svals = [logs[i] for i in order]
    best_gap, best_i = 0.0, -1
    for i in range(n - 1):
        g = svals[i + 1] - svals[i]
        if g > best_gap:
            best_gap, best_i = g, i
    if best_gap < 0.15 or best_i < 0:
        return times, logs
    low_idx = [i for i in range(n) if logs[i] <= svals[best_i]]
    high_idx = [i for i in range(n) if logs[i] > svals[best_i]]
    if len(low_idx) < max(3, int(0.15 * n)):
        return times, logs
    if len(high_idx) < 15:
        return times, logs
    low_times = sorted(times[i] for i in low_idx)
    high_times = sorted(times[i] for i in high_idx)
    if not _interleaved(low_times, high_times):
        return times, logs
    ut = [times[i] for i in high_idx]
    ul = [logs[i] for i in high_idx]
    if len(ut) < 15 or ut[-1] - ut[0] < 14.0:
        return times, logs
    return ut, ul


def rolling_median(logs, w=5):
    """Centred rolling median (window w, odd)."""
    n = len(logs)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(logs[lo:hi]))
    return out


def robust_sigma(logs, smooth):
    """Noise scale from residuals to the rolling median."""
    res = [abs(a - b) for a, b in zip(logs, smooth)]
    if not res:
        return 0.02
    return max(0.015, 1.4826 * median(res))


def best_split(times, logs, sigma):
    """Best change-point split. Returns (k, dep_dex, z) or None.

    k splits logs[:k] / logs[k:]; gates enforce the confirmation
    counts/spans (6 before spanning >= 10 d; 7 after spanning >= 14 d).
    """
    n = len(logs)
    if n < 13:
        return None
    # Prefix sums of log values for O(1) segment means.
    pref = [0.0]
    for y in logs:
        pref.append(pref[-1] + y)
    best = None
    t0, t1 = times[0], times[-1]
    for k in range(6, n - 6):
        if times[k - 1] - t0 < 10.0:
            continue
        if t1 - times[k] < 14.0:
            continue
        npre, npost = k, n - k
        mpre = pref[k] / npre
        mpost = (pref[n] - pref[k]) / npost
        dep = mpost - mpre
        if abs(dep) < STEP_MIN:
            continue
        neff = min(npre, npost, 50)
        z = abs(dep) / (sigma / math.sqrt(neff) + 0.005)
        if best is None or z > best[2]:
            best = (k, dep, z)
    return best


def refine_onset(times, smooth, k, pre_level, post_level):
    """Onset of a sharp transition: walk back from the split while the
    smoothed series stays on the new side of the midpoint level.

    Walking back (instead of scanning forward) is immune to early
    noise excursions: the walk stops at the first sustained drop back
    to the old level, i.e. at the transition itself. One single dip
    is tolerated so a noisy reading inside the transition does not
    stop the walk early.
    """
    mid = 0.5 * (pre_level + post_level)
    rising = post_level > pre_level

    def beyond(y):
        return y >= mid if rising else y <= mid

    j = k
    dips = 0
    start = max(0, k - 60)
    while j > start:
        if beyond(smooth[j - 1]):
            dips = 0
            j -= 1
        else:
            dips += 1
            if dips >= 2:
                break
            j -= 1
    return times[j]


def fit_rise_onset(times, logs, k, pre_level):
    """Onset of a gradual rise: the earliest time whose forward
    14-day window median already sits above the pre-change level.

    A linear/log-linear extrapolation of the rise misfires when the
    rise accelerates (it extrapolates far too early) or when a cycle
    trough drags the fit (too late). The forward-window median looks
    ahead just enough to catch the departure as it starts, while a
    14-day window is wide enough to average out daily/weekly cycles
    and point noise. The search runs over the whole series (not just
    up to the scan split): a departure that only shows at the very
    end must still be found, so the confirmation check can reject it
    as unconfirmed. Returns None when nothing is found.
    """
    marg = 0.05
    for j in range(0, len(times)):
        w = [y for t, y in zip(times, logs)
             if times[j] <= t < times[j] + 14.0]
        if len(w) < 4:
            w = logs[j:j + 7]
        if len(w) >= 4 and median(w) > pre_level + marg:
            return times[j]
    return None


def tail_is_insufficient(active_t, active_logs, clean_t, clean_logs):
    """Rule C: a clear upward departure only at the very end, with
    2-5 elevated active readings, too recent to confirm.

    Returns True when rule C applies. `active_*` keep glitch
    timestamps (values excluded from the level math via clean_*).
    """
    n = len(clean_logs)
    if n < 17:
        return False
    base = median(clean_logs[:-5]) if n > 5 else None
    if base is None:
        return False
    # Try tail lengths 2..5: all tail readings clearly elevated.
    for m in range(2, 6):
        tail = clean_logs[-m:]
        if min(tail) <= base + 0.05:
            continue
        if median(tail) <= base + 0.08:
            continue
        # First elevated tail reading in the cleaned series.
        t_first = clean_t[-m]
        # Last pre-departure active timestamp (full active times,
        # glitches included) and last active timestamp.
        pre_times = [t for t in active_t if t < t_first]
        if not pre_times:
            continue
        t_last_pre = pre_times[-1]
        t_last = active_t[-1]
        mid = 0.5 * (t_last_pre + t_first)
        if t_last - mid >= 7.0:
            continue
        # Restart transient? Elevation starting right after a long
        # inactive gap is a transient, not a rule-C departure.
        if t_first - t_last_pre > 5.0:
            return False
        # Return to an earlier high regime? If the tail level matches
        # an earlier sustained window, it is a return, not new.
        early = _window_median(clean_t, clean_logs,
                               clean_t[0], clean_t[0] + 14.0)
        if early is not None and abs(median(tail) - early) < 0.05:
            return False
        return True
    return False


def _confirmed(times, onset):
    """The brief's confirmation rules for a change at `onset`: at
    least 6 readings strictly before it spanning at least 10 days,
    and at least 7 at or after it spanning at least 14 days."""
    pre = [t for t in times if t < onset]
    post = [t for t in times if t >= onset]
    return (len(pre) >= 6 and len(post) >= 7
            and len(pre) >= 2 and pre[-1] - pre[0] >= 10.0
            and len(post) >= 2 and post[-1] - post[0] >= 14.0)


def detect_spike_backup(times, logs, smooth):
    """Peak-based spike detector, used only when the mean-difference
    scan finds no confirmed change.

    A short spike barely moves the post-onset mean, so the scan can
    miss it; its peak still stands out. Guards: the peak must clear
    the baseline by 0.12 dex, the elevation must last at least 5 days
    over at least 4 readings (a briefer bump is a transient, not a
    spike), the series must recover toward baseline by the end, and
    the elevation must not start right after a long inactive gap
    (that is a restart transient).
    """
    if len(times) < 20:
        return None
    baseline = median(logs)
    peak_i = max(range(len(smooth)), key=lambda i: smooth[i])
    peak = smooth[peak_i]
    if peak - baseline < 0.12:
        return None
    thr = baseline + 0.05
    lo = peak_i
    while lo > 0 and smooth[lo - 1] > thr:
        lo -= 1
    hi = peak_i
    while hi + 1 < len(smooth) and smooth[hi + 1] > thr:
        hi += 1
    if hi - lo + 1 < 4:
        return None
    if times[hi] - times[lo] < 5.0:
        return None
    if lo > 0 and times[lo] - times[lo - 1] > 5.0:
        return None
    late = _tail_median(times, logs, 14.0)
    if late is None:
        late = median(logs[-7:])
    if late - baseline > 0.5 * (peak - baseline):
        return None
    return ("spike_recovery", times[lo])


def classify(timestamps, values):
    """Return (label, onset_time_or_None)."""
    n = len(timestamps)
    if n == 0:
        return "insufficient_data", None
    logs_all = [math.log10(v) for v in values]
    active = detect_floor(timestamps, values)
    if active is None:
        active = [True] * n
    at = [t for t, a in zip(timestamps, active) if a]
    av = [v for v, a in zip(values, active) if a]
    alogs = [y for y, a in zip(logs_all, active) if a]

    # Rules A / B (glitch timestamps count as active timestamps).
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    keep = remove_glitches(at, alogs)
    ct = [t for t, k in zip(at, keep) if k]
    cl = [y for y, k in zip(alogs, keep) if k]
    if len(ct) < 15:
        return "insufficient_data", None
    # Levels: use the upper operating mode when two levels interleave;
    # spans/counts below still use the full active series.
    ut, ul = upper_level_series(ct, cl)
    smooth = rolling_median(ul, 5)
    sigma = robust_sigma(ul, smooth)

    result = None
    split = best_split(ut, ul, sigma)
    if split is not None and split[2] >= 6.0:
        k, dep, z = split
        tk = ut[k]
        pre = _window_median(ut, ul, tk - 28.0, tk)
        if pre is None:
            pre = median(ul[:k])
        post_e = _window_median(ut, ul, tk, tk + 14.0)
        if post_e is None:
            post_e = median(ul[k:k + 7])
        post_l = _tail_median(ut, ul, 14.0)
        if post_l is None:
            post_l = median(ul[-7:])
        # Thirds of the post-onset period (robust to ramps vs rises).
        post_logs = ul[k:]
        npost = len(post_logs)
        third = max(1, npost // 3)
        e3 = median(post_logs[:third])
        m3 = median(post_logs[third:2 * third]) if npost >= 3 else e3
        l3 = median(post_logs[2 * third:]) if npost >= 3 else e3
        peak = max(smooth[k:]) if k < len(smooth) else post_e

        d_e = post_e - pre
        d_l = post_l - pre
        d_p = peak - pre
        d_late3 = l3 - pre

        if dep >= 0:
            # Spike: a clear peak that recovers mostly toward baseline.
            if d_p >= SPIKE_MIN and d_l <= 0.5 * d_e + 0.02 and d_e >= 0.05:
                onset = refine_onset(ut, smooth, k, pre, peak)
                result = ("spike_recovery", onset)
            # Sustained rise: the level keeps climbing through the
            # end (late third above early third and above mid third).
            elif (d_late3 >= RISE_MIN and (l3 - e3) >= 0.06
                    and (l3 - m3) >= 0.02):
                onset = fit_rise_onset(ut, ul, k, pre)
                if onset is None:
                    onset = refine_onset(ut, smooth, k, pre, l3)
                result = ("sustained_rise", onset)
            # Step: a clear departure that plateaus.
            elif (d_e >= STEP_MIN
                    and abs(d_l - d_e) <= max(0.06, 0.5 * abs(d_e))):
                onset = refine_onset(ut, smooth, k, pre, m3)
                result = ("step_stable", onset)
            # A large late departure that is not a clean step is a rise.
            elif d_late3 >= RISE_MIN:
                onset = fit_rise_onset(ut, ul, k, pre)
                if onset is None:
                    onset = refine_onset(ut, smooth, k, pre, l3)
                result = ("sustained_rise", onset)

    if result is not None:
        label, onset = result
        if _confirmed(ct, onset):
            return label, onset
        # A detected departure that cannot be confirmed (too few
        # readings, or too short a span, around the onset) is not a
        # classifiable change.
        return "insufficient_data", None

    # No confirmed change from the scan: a short spike may still hide
    # in the peak, then rule C, then no change.
    spike = detect_spike_backup(ut, ul, smooth)
    if spike is not None:
        label, onset = spike
        if _confirmed(ct, onset):
            return label, onset
        return "insufficient_data", None
    if tail_is_insufficient(at, alogs, ut, ul):
        return "insufficient_data", None
    return "no_change", None


def solve_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    timestamps = [float(t) for t in data["timestamps"]]
    values = [float(v) for v in data["values"]]
    label, onset = classify(timestamps, values)
    if onset is not None:
        onset = round(float(onset), 4)
        onset = min(max(onset, timestamps[0]), timestamps[-1])
    ans = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(ans) + "\n")


def main(argv):
    if len(argv) > 1:
        in_path = argv[1]
        out_path = argv[2] if len(argv) > 2 else None
        if out_path is None:
            with open(in_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            label, onset = classify(
                [float(t) for t in data["timestamps"]],
                [float(v) for v in data["values"]])
            sys.stdout.write(json.dumps(
                {"label": label, "onset_time": onset}) + "\n")
            return 0
        solve_file(in_path, out_path)
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    ins = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in ins:
        stem = fn[:-3]
        solve_file(os.path.join(in_dir, fn),
                   os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
