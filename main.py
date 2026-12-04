# vibration-trend: classify a sensor series; place the onset of a real baseline change.
#
# The brief's own order of business is the order here: read the series, drop inactive floor
# readings, apply rule C (a departure confined to the last few readings is not a change),
# then decide between a spike that recovers, a real upward baseline change, and no change.
# A change only stands once it clears the confirmation window around its onset.
#
# Standard library only. Reads /input/<id>.in and writes /output/<id>.out, one JSON line each.
import json, os, sys
import statistics as S

IN_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")


def med(xs):
    """Median of a list, or 0.0 when it is empty: every statistic here is robust."""
    return S.median(xs) if xs else 0.0


def robust_sigma(xs):
    """Spread from the median absolute deviation: heavy tails do not inflate it."""
    m = med(xs)
    return 1.4826 * med([abs(x - m) for x in xs])


def live_readings(ts, vs):
    """Drop inactive floor readings: the operating level, not the floor, sets the median."""
    cut = 0.25 * med(vs)
    return [(t, v) for t, v in zip(ts, vs) if v > 0 and v >= cut]


def split_sse(av, k, pre2, pre1, tot2, tot1, n):
    """SSE of a two-level step fit split at k, from prefix sums."""
    c = pre2[k] - pre1[k] * pre1[k] / k if k else 0.0
    m = n - k
    if m:
        o2 = tot2 - pre2[k]
        o1 = tot1 - pre1[k]
        c += o2 - o1 * o1 / m
    return c


def step_point(at, av):
    """Index of the least-squares two-level split, or None when the series is too short."""
    n = len(av)
    if n < 14:
        return None
    p1 = [0.0] * (n + 1)
    p2 = [0.0] * (n + 1)
    for i, y in enumerate(av):
        p1[i + 1] = p1[i] + y
        p2[i + 1] = p2[i] + y * y
    best, arg = float("inf"), None
    for k in range(6, n - 6):
        c = split_sse(av, k, p2, p1, p2[n], p1[n], n)
        if c < best - 1e-12:
            best, arg = c, k
    return arg


def drift_ratio(at, av):
    """Least-squares rise over the segment as a fraction of its mean level."""
    n = len(av)
    if n < 6:
        return 0.0
    xs = [a - at[0] for a in at]
    mx = sum(xs) / n
    my = sum(av) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0 or my <= 0:
        return 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, av)) / den
    return slope * (xs[-1] - xs[0]) / my


def departs(at, av, level, run=4):
    """First reading whose following run stays above the level: a held departure, not a glitch."""
    for i in range(len(av)):
        if av[i] > level and med(av[i:i + run]) > level:
            return at[i]
    return None


def tail_only(post, pre, at):
    """Rule C: a departure confined to the last two to five active readings.

    Both times are active timestamps of the full series, as the brief states: the last
    reading minus the midpoint between the last reading before the departure and the
    first reading of it.
    """
    if not pre or not (2 <= len(post) <= 5):
        return False
    middle = (pre[-1] + post[0]) / 2.0
    return (at[-1] - middle) < 7


def confirmed(pre, post):
    """The confirmation window a change must clear to be reported as one.

    Six active readings strictly before onset spanning ten days, and seven at or after
    it spanning fourteen days. A series short of either is not a confirmation.
    """
    if len(pre) < 6 or len(post) < 7:
        return False
    return (pre[-1] - pre[0]) >= 10 and (post[-1] - post[0]) >= 14


def tail_gate(label, onset, at):
    """One gate for every change label: rule C first, then the confirmation window."""
    post = [t for t in at if t >= onset]
    pre = [t for t in at if t < onset]
    if tail_only(post, pre, at) or not confirmed(pre, post):
        return {"label": "insufficient_data", "onset_time": None}
    return {"label": label, "onset_time": onset}


def tail_only_departure(at, av):
    """Rule C: a clear upward departure confined to the last 2-5 active readings.

    The level and its spread come from the leading third of the active readings, so a
    series whose baseline never moved has a tight threshold; the time test uses the full
    active timestamps, exactly as the brief states it.
    """
    n = len(av)
    if n < 20:
        return False
    head = av[:max(6, n // 3)]
    base = med(head)
    sig = max(robust_sigma(head), 0.02 * abs(base), 1e-12)
    thr = base + max(2.5 * sig, 0.25 * abs(base))
    last_low = None
    for i in range(n - 1, -1, -1):
        if av[i] <= thr:
            last_low = i
            break
    if last_low is None or last_low >= n - 1:
        return False
    tail = av[last_low + 1:]
    if not (2 <= len(tail) <= 5) or any(v <= thr for v in tail):
        return False
    return (at[-1] - (at[last_low] + at[last_low + 1]) / 2.0) < 7


def two_line_split(at, av):
    """Least-squares two-segment breakpoint: the day the slope changes most."""
    n = len(av)
    if n < 14:
        return None
    x = at
    sx = [0.0] * (n + 1)
    sy = [0.0] * (n + 1)
    sxx = [0.0] * (n + 1)
    sxy = [0.0] * (n + 1)
    for i in range(n):
        xi = x[i] - x[0]
        yi = av[i]
        sx[i + 1] = sx[i] + xi
        sy[i + 1] = sy[i] + yi
        sxx[i + 1] = sxx[i] + xi * xi
        sxy[i + 1] = sxy[i] + xi * yi

    def sse(a, b_):
        m = b_ - a
        if m < 2:
            return float("inf")
        SX = sx[b_] - sx[a]
        SY = sy[b_] - sy[a]
        SXX = sxx[b_] - sxx[a]
        SXY = sxy[b_] - sxy[a]
        den = m * SXX - SX * SX
        if den <= 1e-12:
            return float("inf")
        sl = (m * SXY - SX * SY) / den
        ic = (SY - sl * SX) / m
        out = 0.0
        for i in range(a, b_):
            xi = x[i] - x[0]
            d = av[i] - (ic + sl * xi)
            out += d * d
        return out

    best = (float("inf"), None)
    for k in range(6, n - 6):
        c = sse(0, k) + sse(k, n)
        if c < best[0]:
            best = (c, k)
    return at[best[1]] if best[1] is not None else None


def classify(ts, vs):
    if not vs:
        return {"label": "insufficient_data", "onset_time": None}
    act = live_readings(ts, vs)
    if len(act) < 15:
        return {"label": "insufficient_data", "onset_time": None}
    at = [t for t, _ in act]
    av = [v for _, v in act]
    if at[-1] - at[0] < 14:
        return {"label": "insufficient_data", "onset_time": None}
    # Rule C: a departure that lives only in the last few readings is not a change at all.
    if tail_only_departure(at, av):
        return {"label": "insufficient_data", "onset_time": None}

    n = len(av)
    w = max(6, n // 3)
    early = med(av[:w])
    late = med(av[-w:])
    sig = max(robust_sigma(av[:w]), 0.02 * abs(early), 1e-12)
    span = at[-1] - at[0]
    tail = med(av[-max(2, n // 8):])
    pi = max(range(n), key=lambda i: av[i])
    peak = av[pi]
    peak_pos = (at[pi] - at[0]) / span if span > 0 else 0.0

    # A mid-series elevation that gives more than half of itself back is a spike, not a plateau.
    if 0.12 <= peak_pos <= 0.88 and peak > early + 3.5 * sig:
        gave_back = (peak - tail) / (peak - early) if peak > early else 0.0
        if gave_back > 0.55 and tail < 0.85 * peak:
            on = departs(at, av, early + 0.4 * (peak - early))
            if on is not None:
                return tail_gate("spike_recovery", on, at)

    # A real upward baseline change: large against the level and against the noise.
    # The z gate sits just under 4 robust sigmas: enough to clear heavy-tailed noise,
    # low enough to catch a quiet step that a wide noise estimate would hide.
    rel = (late - early) / early if early > 0 else 0.0
    z = (late - early) / sig
    if rel > 0.12 and z > 3.35:
        thr = early + max(2 * sig, 0.15 * early)
        k = step_point(at, av)
        on_step = at[k] if k is not None else departs(at, av, thr)
        on_first = departs(at, av, thr)
        # A climb keeps moving after it starts (0.35 of its level over the segment); a step holds.
        rise = drift_ratio(at[k:], av[k:]) if k is not None else drift_ratio(at, av)
        if rise > 0.35 and on_first is not None:
            # A climb's onset is the earlier of the held departure and the two-line breakpoint:
            # a slow ramp crosses the held level late, the breakpoint catches where it bent.
            two = two_line_split(at, av)
            on_rise = on_first if two is None else min(on_first, two)
            return tail_gate("sustained_rise", on_rise, at)
        on = on_step if on_step is not None else on_first
        if on is not None:
            return tail_gate("step_stable", on, at)

    return {"label": "no_change", "onset_time": None}


def main():
    try:
        names = sorted(n for n in os.listdir(IN_DIR) if n.endswith(".in"))
    except OSError as err:
        sys.stderr.write("vibration-trend: cannot list %s: %s\n" % (IN_DIR, err))
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    for name in names:
        stem = name[:-3]
        try:
            with open(os.path.join(IN_DIR, name), encoding="utf-8") as f:
                doc = json.loads(f.read())
            ans = classify([float(x) for x in doc["timestamps"]], [float(x) for x in doc["values"]])
        except Exception as err:
            sys.stderr.write("vibration-trend: %s: %s\n" % (stem, err))
            ans = {"label": "insufficient_data", "onset_time": None}
        with open(os.path.join(OUT_DIR, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(ans) + "\n")


main()
