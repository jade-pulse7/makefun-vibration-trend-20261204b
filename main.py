# vibration-trend: classify a sensor series and place the onset of a real baseline change.
# Standard library only. Reads /input/<id>.in and writes /output/<id>.out, one JSON line each.
import json, os, sys
import statistics as S

IN_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")


def med(xs):
    return S.median(xs) if xs else 0.0


def active(ts, vs):
    # Inactive floor readings sit far below the operating level; the median of the
    # whole series is set by the readings that carry the baseline.
    cut = 0.25 * med(vs)
    return [(t, v) for t, v in zip(ts, vs) if v > 0 and v >= cut]


def split_cost(av, k, pre2, pre1, tot2, tot1, n):
    # SSE of a two-level (piecewise constant) fit split at k, from prefix sums.
    o2 = tot2 - pre2[k]
    o1 = tot1 - pre1[k]
    c = pre2[k] - pre1[k] * pre1[k] / k if k else 0.0
    m = n - k
    if m:
        c += o2 - o1 * o1 / m
    return c


def best_split(at, av):
    n = len(av)
    if n < 14:
        return None
    p1 = [0.0] * (n + 1)
    p2 = [0.0] * (n + 1)
    for i, y in enumerate(av):
        p1[i + 1] = p1[i] + y
        p2[i + 1] = p2[i] + y * y
    best = (float("inf"), None)
    for k in range(6, n - 6):
        c = split_cost(av, k, p2, p1, p2[n], p1[n], n)
        if c < best[0] - 1e-12:
            best = (c, k)
    return best[1]


def slope_ratio(at, av):
    n = len(av)
    if n < 6:
        return 0.0
    xs = [a - at[0] for a in at]
    mx = sum(xs) / n
    my = sum(av) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0 or my <= 0:
        return 0.0
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, av)) / den
    return sl * (xs[-1] - xs[0]) / my


def sig_of(xs):
    m = med(xs)
    d = med([abs(x - m) for x in xs])
    return 1.4826 * d


def first_hold(at, av, thr, run=4):
    n = len(av)
    for i in range(n):
        if av[i] > thr and med(av[i:i + run]) > thr:
            return at[i]
    return None


def classify(ts, vs):
    if not vs:
        return {"label": "insufficient_data", "onset_time": None}
    act = active(ts, vs)
    if len(act) < 15:
        return {"label": "insufficient_data", "onset_time": None}
    at = [t for t, _ in act]
    av = [v for _, v in act]
    if at[-1] - at[0] < 14:
        return {"label": "insufficient_data", "onset_time": None}

    n = len(av)
    w = max(6, n // 3)
    early = med(av[:w])
    late = med(av[-w:])
    sig = max(sig_of(av[:w]), 0.02 * abs(early), 1e-12)
    span = at[-1] - at[0]
    tail = med(av[-max(2, n // 8):])
    pi = max(range(n), key=lambda i: av[i])
    peak = av[pi]
    peak_pos = (at[pi] - at[0]) / span if span > 0 else 0.0

    # A mid-series elevation that gives most of itself back is a spike.
    if 0.12 <= peak_pos <= 0.88 and peak > early + 3.5 * sig:
        gave = (peak - tail) / (peak - early) if peak > early else 0.0
        if gave > 0.55 and tail < 0.85 * peak:
            on = first_hold(at, av, early + 0.4 * (peak - early))
            if on is not None:
                return {"label": "spike_recovery", "onset_time": on}

    # A real baseline change: big enough against both the level and the noise.
    rel = (late - early) / early if early > 0 else 0.0
    z = (late - early) / sig
    if rel > 0.12 and z > 3.4:
        k = best_split(at, av)
        on_step = at[k] if k is not None else first_hold(at, av, early + max(2 * sig, 0.15 * early))
        on_first = first_hold(at, av, early + max(2 * sig, 0.15 * early))
        # A climb keeps moving after it starts; a step moves once and holds.
        if k is not None:
            rise = slope_ratio(at[k:], av[k:])
        else:
            rise = slope_ratio(at, av)
        if rise > 0.45 and on_first is not None:
            return {"label": "sustained_rise", "onset_time": on_first}
        on = on_step if on_step is not None else on_first
        if on is not None:
            post = [t for t in at if t >= on]
            pre = [t for t in at if t < on]
            # Rule C: a departure seen only in the last few readings is not confirmed.
            if 2 <= len(post) <= 5 and pre and (at[-1] - (pre[-1] + post[0]) / 2.0) < 7:
                return {"label": "insufficient_data", "onset_time": None}
            return {"label": "step_stable", "onset_time": on}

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
