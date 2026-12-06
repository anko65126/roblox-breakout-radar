"""Undervisited Radar: rank the Roblox games under 25,000 visits that are
most likely to pass 100,000 visits within the next 30 days.

For each test case the program reads the snapshot JSON from /input/<id>.in
and writes {"ranked": [...]} to /output/<id>.out.

Model sketch
------------
A breakout needs roughly 75,000+ fresh visits in 30 days, so what matters
is the game's current daily level and whether its growth persists.  For
every eligible game we estimate

* a robust current level and daily growth rate from the 14 daily counts
  (Theil-Sen slope on log counts, so a one-day spike cannot fake a trend),
* a 30-day projection that lets that growth decay gradually, and
* staying-power signals: the share of visits that became favorites and
  the average session length, plus spike/concentration penalties.

Those features feed a small logistic model whose weights were fitted on
the twelve public practice snapshots.  The snapshot-wide drift of the
established (>= 25k visit) games estimates the kind of week: when the
whole platform is sinking, the answer stays empty unless one game is
overwhelmingly likely, which keeps weeks where nothing breaks out at an
empty list.  Games are ranked by breakout probability, and the list
length is the one that maximizes the expected score under the contest's
rank-weighted formula, at most ten names.
"""

import json
import math
import os
import statistics
import sys

# Logistic model constants, fitted on the public practice snapshots.
# Each feature is standardized with (value - MU) / SD before weighting.
FEATURE_ORDER = (
    "loglevel", "slope_ts", "slope7", "sustained", "accel", "margin",
    "flat_margin", "fav", "logsess", "conc", "spike", "upfrac", "cv",
    "logage", "new", "logvisits", "drift", "slope_x_drift",
    "level_x_slope", "slope_hist", "young_level", "young_spike",
    "fav_slope", "sess_slope",
)
WEIGHTS = {
    "loglevel": 0.5351, "slope_ts": -0.42, "slope7": -0.5329,
    "sustained": 0.7219, "accel": -0.0932, "margin": 0.3517,
    "flat_margin": 0.4118, "fav": 0.4327, "logsess": 0.5125,
    "conc": 0.4503, "spike": -0.642, "upfrac": -0.206, "cv": -0.0704,
    "logage": -0.1589, "new": -0.0084, "logvisits": 0.0661,
    "drift": 0.5746, "slope_x_drift": 0.0996, "level_x_slope": 0.389,
    "slope_hist": 0.7427, "young_level": -0.0353, "young_spike": 0.3844,
    "fav_slope": -0.1173, "sess_slope": -0.0183,
}
MU = {
    "loglevel": 4.6997, "slope_ts": 0.0083, "slope7": 0.0164,
    "sustained": -0.0338, "accel": -0.0008, "margin": -2.0052,
    "flat_margin": -2.2209, "fav": 0.5247, "logsess": 2.5577,
    "conc": 0.2675, "spike": 2.3706, "upfrac": 0.4557, "cv": 0.474,
    "logage": 3.5728, "new": 0.1273, "logvisits": 8.0603, "drift": 1.0049,
    "slope_x_drift": 0.0373, "level_x_slope": 0.0572, "slope_hist": 0.0076,
    "young_level": 0.7279, "young_spike": 0.5519, "fav_slope": 0.0271,
    "sess_slope": 0.0243,
}
SD = {
    "loglevel": 1.5188, "slope_ts": 0.0899, "slope7": 0.1464,
    "sustained": 0.1146, "accel": 0.1612, "margin": 1.0656,
    "flat_margin": 0.7846, "fav": 0.2985, "logsess": 0.5574,
    "conc": 0.1691, "spike": 2.0693, "upfrac": 0.1939, "cv": 0.5281,
    "logage": 1.5817, "new": 0.3333, "logvisits": 1.315, "drift": 0.139,
    "slope_x_drift": 0.1287, "level_x_slope": 0.5112, "slope_hist": 0.0655,
    "young_level": 1.9419, "young_spike": 1.858, "fav_slope": 0.2684,
    "sess_slope": 0.236,
}
BIAS = -5.4779

SINKING_DRIFT = 0.89   # platform drift below this counts as a sinking week
SINKING_OVERRIDE = 0.65  # probability a lone pick needs in a sinking week
RANK_WEIGHTS = tuple(1.0 / math.log2(i + 2) for i in range(10))


def clamp(value, low, high):
    return low if value < low else high if value > high else value


def theil_sen_slope(xs, ys):
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return statistics.median(slopes) if slopes else 0.0


def ols_slope(xs, ys):
    if len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def platform_drift(games):
    """Median week-over-week change of the established games' traffic."""
    ratios = []
    for game in games:
        daily = game.get("daily_visits") or []
        if game.get("visits", 0) >= 25000 and len(daily) == 14:
            first = sum(daily[:7])
            if first > 200:
                ratios.append(sum(daily[7:]) / first)
    return statistics.median(ratios) if ratios else 1.0


def game_features(game, drift):
    daily = [float(v) for v in (game.get("daily_visits") or [])]
    if not daily:
        daily = [0.0]
    age = int(game.get("days_since_release") or len(daily))
    visits = float(game.get("visits") or 0)
    live = daily[-min(age, len(daily)):] if age < len(daily) else daily[:]
    if not live:
        live = [0.0]
    logs = [math.log(v + 1.0) for v in live]
    xs = list(range(len(live)))

    slope = clamp(theil_sen_slope(xs, logs), -0.35, 0.5)
    intercept = statistics.median([y - slope * x for x, y in zip(xs, logs)])
    fitted_level = math.exp(intercept + slope * xs[-1]) - 1.0
    last3 = sum(daily[-3:]) / min(3, len(daily))
    level = max(0.0, 0.55 * fitted_level + 0.45 * last3)

    slope7 = clamp(ols_slope(xs[-7:], logs[-7:]), -0.4, 0.6)
    recent = ols_slope(xs[-5:], logs[-5:])
    early = ols_slope(xs[:-5], logs[:-5]) if len(xs) > 5 else slope
    accel = clamp(recent - early, -0.5, 0.5)
    # Growth that was already there in the early days and is still there
    # now: a late spike alone cannot raise the smaller of the two.
    sustained = clamp(min(early, recent), -0.35, 0.5)

    # 30-day projection: growth persists but decays a little each day.
    projected = 0.0
    cumulative = 0.0
    decay = 1.0
    for _ in range(30):
        cumulative += slope * decay
        decay *= 0.965
        projected += level * math.exp(min(cumulative, 4.0))
    margin = clamp(math.log(visits + projected + 1.0) - math.log(100000.0),
                   -3.0, 1.0)
    flat_margin = clamp(math.log(visits + 30.0 * level + 1.0)
                        - math.log(100000.0), -3.0, 1.0)

    favorites = float(game.get("favorites") or 0)
    fav_share = favorites / visits if visits > 0 else 0.0
    session = float(game.get("avg_session_min") or 0)

    last7 = daily[-7:]
    concentration = max(last7) / (sum(last7) + 1.0)
    spike = min(max(daily) / (statistics.median(daily[-5:]) + 1.0), 8.0)
    rises = sum(1 for i in range(1, len(live)) if live[i] > live[i - 1])
    upfrac = rises / max(1, len(live) - 1)
    mean7 = sum(last7) / len(last7)
    cv = min(statistics.pstdev(last7) / mean7, 3.0) if mean7 > 0 else 0.0

    loglevel = math.log(level + 1.0)
    logsess = math.log(session + 1.0)
    is_new = 1.0 if age <= 4 else 0.0
    # A slope measured on two or three days is mostly noise; trust it
    # in proportion to how much history backs it.
    history_share = min(1.0, (len(live) - 1) / 8.0)
    return {
        "loglevel": loglevel,
        "slope_ts": slope,
        "slope7": slope7,
        "sustained": sustained,
        "accel": accel,
        "margin": margin,
        "flat_margin": flat_margin,
        "fav": fav_share * 10.0,
        "logsess": logsess,
        "conc": concentration,
        "spike": spike,
        "upfrac": upfrac,
        "cv": cv,
        "logage": math.log(max(age, 1)),
        "new": is_new,
        "logvisits": math.log(visits + 1.0),
        "drift": drift,
        "slope_x_drift": slope * (drift - 1.0) * 10.0,
        "level_x_slope": loglevel * slope,
        "slope_hist": slope * history_share,
        "young_level": loglevel * is_new,
        "young_spike": spike * is_new,
        "fav_slope": fav_share * 10.0 * slope * 5.0,
        "sess_slope": logsess * slope,
    }


def breakout_probability(features):
    total = BIAS
    for name in FEATURE_ORDER:
        total += WEIGHTS[name] * (features[name] - MU[name]) / SD[name]
    total = clamp(total, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-total))


def choose_list_length(probabilities, drift):
    """How many of the top games to name.

    The score rewards correct picks by rank and divides by the weights
    of max(list length, number of breakouts), so each extra name only
    pays when its probability is high enough.  We pick the length that
    maximizes the expected score, estimating the breakout count from
    the probabilities themselves.  In a sinking week the answer stays
    empty unless one game is overwhelmingly likely.
    """
    if not probabilities:
        return 0
    if drift < SINKING_DRIFT:
        return 1 if probabilities[0] >= SINKING_OVERRIDE else 0
    expected_breakouts = min(10, max(2, round(sum(probabilities))))
    best_length, best_value, earned = 1, -1.0, 0.0
    for length in range(1, 11):
        if length <= len(probabilities):
            earned += probabilities[length - 1] * RANK_WEIGHTS[length - 1]
        divisor = sum(RANK_WEIGHTS[:max(length, expected_breakouts)])
        value = earned / divisor
        if value > best_value:
            best_value, best_length = value, length
    return best_length


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    scored = []
    seen_ids = set()
    for game in games:
        visits = game.get("visits") or 0
        game_id = game.get("id")
        if not isinstance(game_id, str) or visits >= 25000:
            continue
        if game_id in seen_ids:
            continue  # a repeated id in the answer fails the whole test
        seen_ids.add(game_id)
        probability = breakout_probability(game_features(game, drift))
        scored.append((probability, game_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    length = choose_list_length([p for p, _ in scored], drift)
    return [game_id for _, game_id in scored[:length]]


def run_case(input_path, output_path):
    with open(input_path, "r", encoding="utf-8-sig") as handle:
        snapshot = json.load(handle)
    ranked = rank_snapshot(snapshot)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    if len(argv) >= 3:
        run_case(argv[1], argv[2])
        return
    names = sorted(name for name in os.listdir("/input") if name.endswith(".in"))
    os.makedirs("/output", exist_ok=True)
    for name in names:
        run_case(os.path.join("/input", name),
                 os.path.join("/output", name[:-3] + ".out"))


if __name__ == "__main__":
    main(sys.argv)
