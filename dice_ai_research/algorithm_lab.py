import hashlib
import json
import math
from collections import Counter
from itertools import combinations, product


TOTALS = tuple(range(3, 19))
THEORETICAL_COUNTS = Counter(sum(dice) for dice in product(range(1, 7), repeat=3))
THEORETICAL = tuple(THEORETICAL_COUNTS[total] / 216 for total in TOTALS)


def _validate_alpha(definition):
    alpha = float(definition.get("alpha", 1.0))
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a positive finite number")
    return alpha


def _normalize(values):
    values = [max(0.0, float(value)) for value in values]
    total = sum(values)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("algorithm produced an invalid probability distribution")
    return [value / total for value in values]


def predict_total(history, definition):
    family = definition.get("family")
    if family == "uniform":
        return [1 / len(TOTALS)] * len(TOTALS)
    if family == "theoretical":
        return list(THEORETICAL)

    if family == "empirical":
        alpha = _validate_alpha(definition)
        counts = Counter(row["total"] for row in history)
        denominator = len(history) + alpha
        return [
            (counts[total] + alpha * THEORETICAL[index]) / denominator
            for index, total in enumerate(TOTALS)
        ]

    if family == "recency_weighted":
        alpha = _validate_alpha(definition)
        decay = float(definition.get("decay", 0.95))
        if not math.isfinite(decay) or not 0 < decay <= 1:
            raise ValueError("decay must be in (0, 1]")
        counts = [0.0] * len(TOTALS)
        weight_total = 0.0
        for age, row in enumerate(reversed(history)):
            weight = decay**age
            counts[row["total"] - TOTALS[0]] += weight
            weight_total += weight
        denominator = weight_total + alpha
        return [
            (count + alpha * THEORETICAL[index]) / denominator
            for index, count in enumerate(counts)
        ]

    if family == "transition":
        alpha = _validate_alpha(definition)
        if len(history) < 2:
            return list(THEORETICAL)
        previous_total = history[-1]["total"]
        counts = Counter(
            current["total"]
            for previous, current in zip(history, history[1:])
            if previous["total"] == previous_total
        )
        denominator = sum(counts.values()) + alpha
        return [
            (counts[total] + alpha * THEORETICAL[index]) / denominator
            for index, total in enumerate(TOTALS)
        ]

    if family == "weighted_ensemble":
        components = definition.get("components")
        weights = definition.get("weights")
        if not isinstance(components, list) or len(components) < 2:
            raise ValueError("weighted_ensemble requires at least two components")
        if not isinstance(weights, list) or len(weights) != len(components):
            raise ValueError("weights must match ensemble components")
        weights = [float(weight) for weight in weights]
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("ensemble weights must be finite and non-negative")
        weight_total = sum(weights)
        if weight_total <= 0:
            raise ValueError("ensemble weights must sum to a positive value")
        combined = [0.0] * len(TOTALS)
        for component, weight in zip(components, weights):
            prediction = predict_total(history, component)
            for index, probability in enumerate(prediction):
                combined[index] += probability * weight / weight_total
        return _normalize(combined)

    if family == "power":
        exponent = float(definition.get("exponent", 1.0))
        if not math.isfinite(exponent) or exponent <= 0:
            raise ValueError("power exponent must be positive and finite")
        component = definition.get("component")
        if not isinstance(component, dict):
            raise ValueError("power requires one component")
        probabilities = predict_total(history, component)
        return _normalize([probability**exponent for probability in probabilities])

    raise ValueError(f"Unsupported algorithm family: {family!r}")


def _candidate(name, definition, parents=None):
    return {"name": name, "definition": definition, "parents": parents or []}


def _definition_key(definition):
    return json.dumps(definition, sort_keys=True, separators=(",", ":"))


def _mutations(algorithm):
    definition = algorithm["definition"]
    family = definition.get("family")
    algorithm_id = algorithm["id"]
    candidates = []

    if family in {"empirical", "recency_weighted", "transition"}:
        alpha = _validate_alpha(definition)
        for factor in (0.5, 2.0):
            mutation = dict(definition)
            mutation["alpha"] = round(min(20.0, max(0.05, alpha * factor)), 6)
            candidates.append(
                _candidate(
                    f"{algorithm['name']}_alpha_{mutation['alpha']}",
                    mutation,
                    [algorithm_id],
                )
            )

    if family == "recency_weighted":
        decay = float(definition.get("decay", 0.95))
        for delta in (-0.05, 0.02):
            mutation = dict(definition)
            mutation["decay"] = round(min(0.999, max(0.5, decay + delta)), 6)
            candidates.append(
                _candidate(
                    f"{algorithm['name']}_decay_{mutation['decay']}",
                    mutation,
                    [algorithm_id],
                )
            )

    if family == "weighted_ensemble" and len(definition["weights"]) == 2:
        weight = float(definition["weights"][0])
        for delta in (-0.1, 0.1):
            first_weight = round(min(0.95, max(0.05, weight + delta)), 6)
            mutation = dict(definition)
            mutation["weights"] = [first_weight, round(1 - first_weight, 6)]
            candidates.append(
                _candidate(
                    f"{algorithm['name']}_weight_{first_weight}",
                    mutation,
                    [algorithm_id],
                )
            )
    if family == "power":
        exponent = float(definition.get("exponent", 1.0))
        for factor in (0.5, 2.0):
            mutation = dict(definition)
            mutation["exponent"] = round(min(4.0, max(0.25, exponent * factor)), 6)
            candidates.append(
                _candidate(
                    f"{algorithm['name']}_power_{mutation['exponent']}",
                    mutation,
                    [algorithm_id],
                )
            )
    return candidates


def _definition_depth(definition):
    family = definition.get("family")
    if family == "weighted_ensemble":
        return 1 + max(_definition_depth(component) for component in definition["components"])
    if family == "power":
        return 1 + _definition_depth(definition["component"])
    return 1


def generate_candidates(promising_algorithms=(), max_candidates=20):
    max_candidates = min(100, max(1, int(max_candidates)))
    candidates = [
        _candidate("uniform_total", {"family": "uniform"}),
        _candidate("theoretical_dice_total", {"family": "theoretical"}),
        _candidate("empirical_alpha_0.5", {"family": "empirical", "alpha": 0.5}),
        _candidate("empirical_alpha_1", {"family": "empirical", "alpha": 1.0}),
        _candidate("empirical_alpha_2", {"family": "empirical", "alpha": 2.0}),
        _candidate(
            "recency_decay_0.9",
            {"family": "recency_weighted", "alpha": 1.0, "decay": 0.9},
        ),
        _candidate(
            "recency_decay_0.97",
            {"family": "recency_weighted", "alpha": 1.0, "decay": 0.97},
        ),
        _candidate("transition_alpha_1", {"family": "transition", "alpha": 1.0}),
        _candidate(
            "empirical_power_0.75",
            {
                "family": "power",
                "component": {"family": "empirical", "alpha": 1.0},
                "exponent": 0.75,
            },
        ),
        _candidate(
            "theory_empirical_ensemble",
            {
                "family": "weighted_ensemble",
                "components": [
                    {"family": "theoretical"},
                    {"family": "empirical", "alpha": 1.0},
                ],
                "weights": [0.5, 0.5],
            },
        ),
        _candidate(
            "recency_transition_ensemble",
            {
                "family": "weighted_ensemble",
                "components": [
                    {"family": "recency_weighted", "alpha": 1.0, "decay": 0.95},
                    {"family": "transition", "alpha": 1.0},
                ],
                "weights": [0.5, 0.5],
            },
        ),
    ]

    eligible_parents = [
        parent
        for parent in promising_algorithms
        if _definition_depth(parent["definition"]) < 3
    ][:4]
    for left, right in combinations(eligible_parents, 2):
        candidates.append(
            _candidate(
                f"ensemble_{left['name']}_{right['name']}",
                {
                    "family": "weighted_ensemble",
                    "components": [left["definition"], right["definition"]],
                    "weights": [0.5, 0.5],
                },
                [left["id"], right["id"]],
            )
        )

    for parent in eligible_parents:
        candidates.extend(_mutations(parent))

    unique = []
    seen = set()
    for candidate in candidates:
        key = _definition_key(candidate["definition"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
        if len(unique) >= max_candidates:
            break
    return unique


def dataset_fingerprint(records):
    content = [
        {
            "session": row.get("session"),
            "round_no": row.get("round_no"),
            "update_at": row.get("update_at"),
            "total": row["total"],
        }
        for row in records
    ]
    serialized = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _wilson_interval(successes, samples):
    if not samples:
        return [None, None]
    z = 1.96
    rate = successes / samples
    denominator = 1 + z * z / samples
    center = (rate + z * z / (2 * samples)) / denominator
    margin = z * math.sqrt(
        rate * (1 - rate) / samples + z * z / (4 * samples * samples)
    ) / denominator
    return [round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6)]


def evaluate_algorithm(records, definition, min_train=30):
    if len(records) <= min_train:
        return {
            "status": "insufficient_data",
            "samples": 0,
            "minimum_train_records": min_train,
        }

    correct = 0
    log_losses = []
    brier_scores = []
    for index in range(min_train, len(records)):
        probabilities = predict_total(records[:index], definition)
        actual_index = records[index]["total"] - TOTALS[0]
        actual_probability = max(probabilities[actual_index], 1e-15)
        log_losses.append(-math.log(actual_probability))
        brier_scores.append(
            sum(
                (probability - (1.0 if position == actual_index else 0.0)) ** 2
                for position, probability in enumerate(probabilities)
            )
            / len(TOTALS)
        )
        correct += int(max(range(len(TOTALS)), key=probabilities.__getitem__) == actual_index)

    samples = len(log_losses)
    return {
        "status": "ok",
        "samples": samples,
        "accuracy": round(correct / samples, 6),
        "accuracy_wilson_95": _wilson_interval(correct, samples),
        "log_loss": round(sum(log_losses) / samples, 6),
        "brier_score": round(sum(brier_scores) / samples, 6),
        "validation": "chronological_walk_forward",
    }


def verify_against_baselines(metrics, baselines):
    if metrics.get("status") != "ok" or not baselines:
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "verified": False,
            "reason": "Not enough data for a walk-forward comparison.",
        }

    comparisons = {}
    improved_all = True
    for baseline_name, baseline_metrics in baselines.items():
        if baseline_metrics.get("status") != "ok":
            return {
                "status": "INSUFFICIENT_EVIDENCE",
                "verified": False,
                "reason": f"Baseline {baseline_name} has insufficient data.",
            }
        log_loss_gain = baseline_metrics["log_loss"] - metrics["log_loss"]
        brier_gain = baseline_metrics["brier_score"] - metrics["brier_score"]
        improved = log_loss_gain > 0 and brier_gain > 0
        improved_all = improved_all and improved
        comparisons[baseline_name] = {
            "log_loss_gain": round(log_loss_gain, 6),
            "brier_score_gain": round(brier_gain, 6),
            "improved_both_metrics": improved,
        }

    return {
        "status": "PROMISING" if improved_all else "NOT_IMPROVED",
        "verified": False,
        "baselines": comparisons,
        "reason": (
            "Both proper scoring metrics improved against every baseline; independent "
            "replication and multiple-testing correction are still required."
            if improved_all
            else "The candidate did not improve both proper scoring metrics against every baseline."
        ),
    }


def verify_against_theoretical(metrics, baseline_metrics):
    return verify_against_baselines(
        metrics,
        {"theoretical": baseline_metrics},
    )
