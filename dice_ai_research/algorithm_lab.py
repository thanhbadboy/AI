import ast
import functools
import hashlib
import json
import math
import operator
from collections import Counter
from itertools import combinations, product


TOTALS = tuple(range(3, 19))
THEORETICAL_COUNTS = Counter(sum(dice) for dice in product(range(1, 7), repeat=3))
THEORETICAL = tuple(THEORETICAL_COUNTS[total] / 216 for total in TOTALS)
_FORMULA_FEATURES = {
    "total",
    "theoretical",
    "historical",
    "recent",
    "transition",
    "historical_count",
    "recent_count",
    "transition_count",
    "sample_size",
    "last_total",
    "run_length",
    "last_dice_1",
    "last_dice_2",
    "last_dice_3",
}
_FORMULA_FUNCTIONS = {
    "abs": abs,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "min": min,
    "max": max,
    "pow": pow,
}
_FORMULA_DATA_FUNCTIONS = {
    "count_total",
    "face_frequency",
    "double_frequency",
    "triple_frequency",
    "double_total_frequency",
    "triple_total_frequency",
    "transition_frequency",
    "face_transition_frequency",
    "streak_length",
    "outcome_streak_length",
}
_FORMULA_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_FORMULA_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_FORMULA_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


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


@functools.lru_cache(maxsize=256)
def _parse_formula(expression):
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 512:
        raise ValueError("formula expression must be a non-empty string of at most 512 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except (RecursionError, SyntaxError, ValueError) as error:
        raise ValueError("formula expression has invalid Python expression syntax") from error
    nodes = list(ast.walk(tree))
    if len(nodes) > 128:
        raise ValueError("formula expression exceeds the 128-node limit")
    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Constant,
        *tuple(_FORMULA_BINARY_OPERATORS),
        *tuple(_FORMULA_UNARY_OPERATORS),
    )
    if any(not isinstance(node, allowed_nodes) for node in nodes):
        raise ValueError("formula may contain only numeric expressions and approved math functions")
    if any(
        isinstance(node, ast.Call)
        and (
            not isinstance(node.func, ast.Name)
            or node.func.id not in set(_FORMULA_FUNCTIONS) | _FORMULA_DATA_FUNCTIONS
        )
        for node in nodes
    ):
        raise ValueError("formula calls must use approved math or statistics functions")
    return tree.body


def _formula_parameters(definition):
    parameters = definition.get("parameters", {})
    if not isinstance(parameters, dict) or len(parameters) > 32:
        raise ValueError("formula parameters must be an object with at most 32 entries")
    reserved_names = (
        _FORMULA_FEATURES
        | set(_FORMULA_FUNCTIONS)
        | _FORMULA_DATA_FUNCTIONS
        | set(_FORMULA_CONSTANTS)
    )
    normalized = {}
    for name, value in parameters.items():
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or name.startswith("_")
            or name in reserved_names
        ):
            raise ValueError(f"invalid or reserved formula parameter name: {name!r}")
        if isinstance(value, bool):
            raise ValueError(f"formula parameter {name!r} must be a finite number")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"formula parameter {name!r} must be a finite number") from error
        if not math.isfinite(number) or abs(number) > 1_000_000:
            raise ValueError(f"formula parameter {name!r} is outside the supported range")
        normalized[name] = number
    return normalized


def _evaluate_formula_node(node, names, depth=0):
    if depth > 24:
        raise ValueError("formula expression exceeds the 24-level depth limit")
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("formula constants must be numeric")
        result = float(node.value)
    elif isinstance(node, ast.Name):
        if node.id not in names:
            raise ValueError(f"unsupported formula variable: {node.id}")
        return names[node.id]
    elif isinstance(node, ast.UnaryOp):
        operation = _FORMULA_UNARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError("unsupported unary operator in formula")
        result = operation(_evaluate_formula_node(node.operand, names, depth + 1))
    elif isinstance(node, ast.BinOp):
        operation = _FORMULA_BINARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError("unsupported binary operator in formula")
        left = _evaluate_formula_node(node.left, names, depth + 1)
        right = _evaluate_formula_node(node.right, names, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > 16:
            raise ValueError("formula exponent must be between -16 and 16")
        result = operation(left, right)
    elif isinstance(node, ast.Call):
        if (
            not isinstance(node.func, ast.Name)
            or node.func.id not in set(_FORMULA_FUNCTIONS) | _FORMULA_DATA_FUNCTIONS
        ):
            raise ValueError("formula calls must use approved math or statistics functions")
        if node.keywords or len(node.args) > 8:
            raise ValueError("formula functions accept up to 8 positional arguments")
        function = names.get(node.func.id)
        if not callable(function):
            raise ValueError("formula function is unavailable")
        arguments = [
            _evaluate_formula_node(argument, names, depth + 1)
            for argument in node.args
        ]
        if node.func.id == "exp" and (len(arguments) != 1 or abs(arguments[0]) > 50):
            raise ValueError("exp accepts one argument with absolute value at most 50")
        if node.func.id == "pow" and (len(arguments) != 2 or abs(arguments[1]) > 16):
            raise ValueError("pow accepts two arguments and an exponent between -16 and 16")
        result = function(*arguments)
    else:
        raise ValueError("unsupported formula expression")
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        raise ValueError("formula must evaluate to a number")
    result = float(result)
    if not math.isfinite(result) or abs(result) > 1e100:
        raise ValueError("formula result must be finite and within the supported range")
    return result


def _formula_probabilities(history, definition):
    expression = _parse_formula(definition.get("expression"))
    parameters = _formula_parameters(definition)
    alpha = float(parameters.get("alpha", 1.0))
    if not math.isfinite(alpha) or alpha <= 0 or alpha > 1_000_000:
        raise ValueError("formula parameter alpha must be positive and at most 1000000")
    window_value = float(parameters.get("window", 30))
    if not window_value.is_integer() or not 1 <= window_value <= 10000:
        raise ValueError("formula parameter window must be an integer from 1 to 10000")
    window = int(window_value)

    sample_size = len(history)
    recent_history = history[-window:]
    last_total = float(history[-1]["total"]) if history else 10.5
    latest_run = 0
    for row in reversed(history):
        if row["total"] != last_total:
            break
        latest_run += 1
    last_dice = history[-1].get("dice", (0, 0, 0)) if history else (0, 0, 0)
    if not isinstance(last_dice, (list, tuple)) or len(last_dice) != 3:
        last_dice = (0, 0, 0)

    historical_counts = Counter(row["total"] for row in history)
    recent_counts = Counter(row["total"] for row in recent_history)
    transition_counts = Counter()
    if history:
        transition_counts.update(
            current["total"]
            for previous, current in zip(history, history[1:])
            if previous["total"] == history[-1]["total"]
        )
    historical_denominator = sample_size + alpha
    recent_denominator = len(recent_history) + alpha
    transition_denominator = sum(transition_counts.values()) + alpha

    def integer_argument(value, name, minimum, maximum):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{name} must be an integer from {minimum} to {maximum}") from error
        if not math.isfinite(number) or not number.is_integer() or not minimum <= number <= maximum:
            raise ValueError(f"{name} must be an integer from {minimum} to {maximum}")
        return int(number)

    @functools.lru_cache(maxsize=32)
    def records_in_window(window=30):
        window = integer_argument(window, "window", 1, 10000)
        return tuple(history[-window:])

    @functools.lru_cache(maxsize=256)
    def count_total(target_total, window=30):
        target_total = integer_argument(target_total, "total", 3, 18)
        return float(sum(
            row["total"] == target_total
            for row in records_in_window(window)
        ))

    @functools.lru_cache(maxsize=256)
    def face_frequency(position, face, window=30):
        position = integer_argument(position, "position", 1, 3) - 1
        face = integer_argument(face, "face", 1, 6)
        rows = records_in_window(window)
        if not rows:
            return 0.0
        matches = sum(
            isinstance(row.get("dice"), (list, tuple))
            and len(row["dice"]) == 3
            and row["dice"][position] == face
            for row in rows
        )
        return matches / len(rows)

    @functools.lru_cache(maxsize=32)
    def double_frequency(window=30):
        rows = records_in_window(window)
        if not rows:
            return 0.0
        doubles = sum(
            isinstance(row.get("dice"), (list, tuple))
            and len(row["dice"]) == 3
            and len(set(row["dice"])) == 2
            for row in rows
        )
        return doubles / len(rows)

    @functools.lru_cache(maxsize=32)
    def triple_frequency(window=30):
        rows = records_in_window(window)
        if not rows:
            return 0.0
        triples = sum(
            isinstance(row.get("dice"), (list, tuple))
            and len(row["dice"]) == 3
            and len(set(row["dice"])) == 1
            for row in rows
        )
        return triples / len(rows)

    @functools.lru_cache(maxsize=256)
    def conditional_pattern_frequency(target_total, window, pattern):
        target_total = integer_argument(target_total, "total", 3, 18)
        matches = [
            row for row in records_in_window(window)
            if (
                row["total"] == target_total
                and isinstance(row.get("dice"), (list, tuple))
                and len(row["dice"]) == 3
            )
        ]
        if not matches:
            return 0.0
        if pattern == "double":
            selected = sum(len(set(row["dice"])) == 2 for row in matches)
        else:
            selected = sum(len(set(row["dice"])) == 1 for row in matches)
        return selected / len(matches)

    @functools.lru_cache(maxsize=512)
    def transition_frequency(previous_total, next_total, window=30):
        previous_total = integer_argument(previous_total, "previous_total", 3, 18)
        next_total = integer_argument(next_total, "next_total", 3, 18)
        rows = records_in_window(window)
        transitions = [
            (previous["total"], current["total"])
            for previous, current in zip(rows, rows[1:])
            if previous["total"] == previous_total
        ]
        if not transitions:
            return 0.0
        return sum(current == next_total for _, current in transitions) / len(transitions)

    @functools.lru_cache(maxsize=512)
    def face_transition_frequency(position, previous_face, next_face, window=30):
        position = integer_argument(position, "position", 1, 3) - 1
        previous_face = integer_argument(previous_face, "previous_face", 1, 6)
        next_face = integer_argument(next_face, "next_face", 1, 6)
        rows = records_in_window(window)
        transitions = [
            (previous["dice"][position], current["dice"][position])
            for previous, current in zip(rows, rows[1:])
            if (
                isinstance(previous.get("dice"), (list, tuple))
                and len(previous["dice"]) == 3
                and isinstance(current.get("dice"), (list, tuple))
                and len(current["dice"]) == 3
                and previous["dice"][position] == previous_face
            )
        ]
        if not transitions:
            return 0.0
        return sum(current == next_face for _, current in transitions) / len(transitions)

    @functools.lru_cache(maxsize=32)
    def streak_length(target_total):
        target_total = integer_argument(target_total, "total", 3, 18)
        length = 0
        for row in reversed(history):
            if row["total"] != target_total:
                break
            length += 1
        return float(length)

    @functools.lru_cache(maxsize=2)
    def outcome_streak_length(is_tai):
        if is_tai not in {0.0, 1.0}:
            raise ValueError("is_tai must be 0 or 1")
        length = 0
        for row in reversed(history):
            if (row["total"] >= 11) != bool(is_tai):
                break
            length += 1
        return float(length)

    data_functions = {
        "count_total": count_total,
        "face_frequency": face_frequency,
        "double_frequency": double_frequency,
        "triple_frequency": triple_frequency,
        "double_total_frequency": lambda target_total, window=30: (
            conditional_pattern_frequency(target_total, window, "double")
        ),
        "triple_total_frequency": lambda target_total, window=30: (
            conditional_pattern_frequency(target_total, window, "triple")
        ),
        "transition_frequency": transition_frequency,
        "face_transition_frequency": face_transition_frequency,
        "streak_length": streak_length,
        "outcome_streak_length": outcome_streak_length,
    }

    scores = []
    for index, total in enumerate(TOTALS):
        names = {
            **_FORMULA_FUNCTIONS,
            **data_functions,
            **_FORMULA_CONSTANTS,
            **parameters,
            "total": float(total),
            "theoretical": THEORETICAL[index],
            "historical": (
                historical_counts[total] + alpha * THEORETICAL[index]
            ) / historical_denominator,
            "recent": (
                recent_counts[total] + alpha * THEORETICAL[index]
            ) / recent_denominator,
            "transition": (
                transition_counts[total] + alpha * THEORETICAL[index]
            ) / transition_denominator,
            "historical_count": float(historical_counts[total]),
            "recent_count": float(recent_counts[total]),
            "transition_count": float(transition_counts[total]),
            "sample_size": float(sample_size),
            "last_total": last_total,
            "run_length": float(latest_run),
            "last_dice_1": float(last_dice[0]),
            "last_dice_2": float(last_dice[1]),
            "last_dice_3": float(last_dice[2]),
        }
        score = _evaluate_formula_node(expression, names)
        if score < 0:
            raise ValueError("formula scores must be non-negative")
        scores.append(score)
    return _normalize(scores)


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

    if family == "window_empirical":
        alpha = _validate_alpha(definition)
        window = int(definition.get("window", 30))
        if window <= 0:
            raise ValueError("window must be positive")
        counts = Counter(row["total"] for row in history[-window:])
        denominator = len(history[-window:]) + alpha
        return [
            (counts[total] + alpha * THEORETICAL[index]) / denominator
            for index, total in enumerate(TOTALS)
        ]

    if family == "decay_transition":
        alpha = _validate_alpha(definition)
        decay = float(definition.get("decay", 0.9))
        if not math.isfinite(decay) or not 0 < decay <= 1:
            raise ValueError("decay must be in (0, 1]")
        if len(history) < 2:
            return list(THEORETICAL)
        target = history[-1]["total"]
        counts = [0.0] * len(TOTALS)
        weight_total = 0.0
        for age in range(1, len(history)):
            previous = history[-1 - age]["total"]
            current = history[len(history) - age]["total"]
            if previous == target:
                weight = decay ** (age - 1)
                counts[current - TOTALS[0]] += weight
                weight_total += weight
        denominator = weight_total + alpha
        if weight_total <= 0:
            return list(THEORETICAL)
        return [
            (count + alpha * THEORETICAL[index]) / denominator
            for index, count in enumerate(counts)
        ]

    if family == "window_transition":
        alpha = _validate_alpha(definition)
        window = int(definition.get("window", 30))
        transition_weight = float(definition.get("transition_weight", 0.7))
        if window <= 0:
            raise ValueError("window must be positive")
        if not math.isfinite(transition_weight) or not 0 <= transition_weight <= 1:
            raise ValueError("transition_weight must be in [0, 1]")
        if len(history) < 2:
            return list(THEORETICAL)
        local_history = history[-window:]
        target = local_history[-1]["total"]
        counts = Counter(
            current["total"]
            for previous, current in zip(local_history, local_history[1:])
            if previous["total"] == target
        )
        denominator = sum(counts.values()) + alpha
        transition = [
            (counts[total] + alpha * THEORETICAL[index]) / denominator
            for index, total in enumerate(TOTALS)
        ]
        empirical = predict_total(
            history,
            {"family": "window_empirical", "alpha": alpha, "window": window},
        )
        return _normalize([
            transition_weight * transition[index] + (1 - transition_weight) * empirical[index]
            for index in range(len(TOTALS))
        ])

    if family == "python_formula":
        return _formula_probabilities(history, definition)

    raise ValueError(f"Unsupported algorithm family: {family!r}")


def validate_algorithm_definition(definition):
    if not isinstance(definition, dict):
        return {"valid": False, "reason": "definition must be an object"}
    try:
        probabilities = predict_total([], definition)
        if len(probabilities) != len(TOTALS):
            return {"valid": False, "reason": "unexpected probability shape"}
        if any(not math.isfinite(value) or value < 0 for value in probabilities):
            return {"valid": False, "reason": "probabilities must be finite and non-negative"}
        if not math.isclose(sum(probabilities), 1.0, rel_tol=1e-9, abs_tol=1e-9):
            return {"valid": False, "reason": "probabilities do not sum to one"}
        return {"valid": True, "reason": "valid declarative algorithm"}
    except (ArithmeticError, KeyError, RecursionError, TypeError, ValueError) as error:
        return {"valid": False, "reason": str(error)}


def classify_algorithm_candidate(candidate, existing_definitions=()):
    definition_key = _definition_key(candidate["definition"])
    known_keys = {
        _definition_key(item["definition"]) if isinstance(item, dict) and "definition" in item
        else _definition_key(item)
        for item in existing_definitions
    }
    if definition_key in known_keys:
        return "VARIANT"
    if candidate.get("parents"):
        return "VARIANT"
    family = candidate["definition"].get("family")
    if family in {"window_empirical", "decay_transition", "python_formula"}:
        return "NOVEL"
    return "VARIANT"


def _candidate(name, definition, parents=None, hypothesis=None, discovery_type=None):
    return {
        "name": name,
        "definition": definition,
        "parents": parents or [],
        "hypothesis": hypothesis,
        "discovery_type": discovery_type,
    }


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
    if family == "window_empirical":
        window = int(definition.get("window", 30))
        for delta in (-15, 15):
            mutation = dict(definition)
            mutation["window"] = max(10, window + delta)
            candidates.append(
                _candidate(
                    f"{algorithm['name']}_window_{mutation['window']}",
                    mutation,
                    [algorithm_id],
                )
            )
    if family == "decay_transition":
        decay = float(definition.get("decay", 0.9))
        for delta in (-0.1, 0.05):
            mutation = dict(definition)
            mutation["decay"] = round(min(0.999, max(0.5, decay + delta)), 6)
            candidates.append(
                _candidate(
                    f"{algorithm['name']}_decay_{mutation['decay']}",
                    mutation,
                    [algorithm_id],
                )
            )
    if family == "window_transition":
        window = int(definition.get("window", 30))
        transition_weight = float(definition.get("transition_weight", 0.7))
        candidates.append(
            _candidate(
                f"{algorithm['name']}_window_{max(10, window - 10)}",
                {**definition, "window": max(10, window - 10)},
                [algorithm_id],
            )
        )
        for delta in (-0.15, 0.15):
            candidates.append(
                _candidate(
                    f"{algorithm['name']}_transition_weight_{round(min(0.95, max(0.05, transition_weight + delta)), 6)}",
                    {
                        **definition,
                        "transition_weight": round(
                            min(0.95, max(0.05, transition_weight + delta)),
                            6,
                        ),
                    },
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
            "novel_window_empirical_30",
            {"family": "window_empirical", "alpha": 1.0, "window": 30},
            hypothesis="Local distribution over the latest 30 rounds may outperform the full-history mean.",
            discovery_type="NOVEL",
        ),
        _candidate(
            "novel_window_empirical_60",
            {"family": "window_empirical", "alpha": 1.0, "window": 60},
            hypothesis="A medium-term window may track distribution shifts without full-history pollution.",
            discovery_type="NOVEL",
        ),
        _candidate(
            "novel_decay_transition_0.9",
            {"family": "decay_transition", "alpha": 1.0, "decay": 0.9},
            hypothesis="Recent transitions from the latest total may contain a stronger regime signal.",
            discovery_type="NOVEL",
        ),
        _candidate(
            "novel_window_transition_30",
            {
                "family": "window_transition",
                "alpha": 1.0,
                "window": 30,
                "transition_weight": 0.7,
            },
            hypothesis="A short-window transition signal combined with local empirical frequency may adapt to changing regimes.",
            discovery_type="NOVEL",
        ),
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


def _top_prediction_accuracy(probabilities, actual_index):
    maximum = max(probabilities)
    best_indices = [
        index for index, probability in enumerate(probabilities)
        if math.isclose(probability, maximum, rel_tol=0.0, abs_tol=1e-15)
    ]
    return 1.0 / len(best_indices) if actual_index in best_indices else 0.0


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
        try:
            probabilities = predict_total(records[:index], definition)
        except (ArithmeticError, KeyError, RecursionError, TypeError, ValueError) as error:
            if definition.get("family") != "python_formula":
                raise
            return {
                "status": "invalid_formula",
                "samples": 0,
                "reason": str(error),
                "validation": "chronological_walk_forward",
            }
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
        correct += _top_prediction_accuracy(probabilities, actual_index)

    samples = len(log_losses)
    window_size = max(5, min(30, samples // 3))
    window_losses = []
    for start in range(0, samples, window_size):
        chunk = log_losses[start:start + window_size]
        if chunk:
            window_losses.append(round(sum(chunk) / len(chunk), 6))
    mean_loss = sum(log_losses) / samples
    variance = sum((value - mean_loss) ** 2 for value in log_losses) / samples
    stability_std = round(math.sqrt(variance), 6)
    confidence_width = 1.96 * stability_std / math.sqrt(samples)
    brier_mean = sum(brier_scores) / samples
    return {
        "status": "ok",
        "samples": samples,
        "accuracy": round(correct / samples, 6),
        "accuracy_wilson_95": _wilson_interval(correct, samples),
        "log_loss": round(sum(log_losses) / samples, 6),
        "brier_score": round(sum(brier_scores) / samples, 6),
        "log_loss_95_ci": [
            round(max(0.0, mean_loss - confidence_width), 6),
            round(mean_loss + confidence_width, 6),
        ],
        "stability_std": stability_std,
        "window_log_losses": window_losses,
        "probability_calibration": round(brier_mean, 6),
        "log_loss_samples": log_losses,
        "validation": "chronological_walk_forward",
    }


def paired_log_loss_p_value(candidate_losses, baseline_losses):
    if len(candidate_losses) != len(baseline_losses) or len(candidate_losses) < 2:
        return None
    differences = [
        float(candidate) - float(baseline)
        for candidate, baseline in zip(candidate_losses, baseline_losses)
    ]
    if not all(math.isfinite(value) for value in differences):
        return None
    mean_difference = sum(differences) / len(differences)
    variance = sum((value - mean_difference) ** 2 for value in differences) / (len(differences) - 1)
    if variance == 0:
        return 0.0 if mean_difference < 0 else 1.0
    z_score = mean_difference / math.sqrt(variance / len(differences))
    return min(1.0, max(0.0, 0.5 * math.erfc(-z_score / math.sqrt(2))))


def benjamini_hochberg(p_values, alpha=0.05):
    if not p_values:
        return {"alpha": alpha, "p_values": [], "adjusted": [], "significant": []}
    values = [float(value) for value in p_values]
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError("p-values must be finite values in [0, 1]")
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    adjusted = [0.0] * len(p_values)
    running = 1.0
    significant = set()
    for rank_index in range(len(indexed) - 1, -1, -1):
        original_index, p_value = indexed[rank_index]
        rank = rank_index + 1
        running = min(running, p_value * len(indexed) / rank)
        adjusted[original_index] = round(min(1.0, running), 6)
        if adjusted[original_index] <= alpha:
            significant.add(original_index)
    return {
        "alpha": alpha,
        "p_values": values,
        "adjusted": adjusted,
        "significant": sorted(significant),
    }


def evaluate_holdout(records, holdout_start, definition):
    if holdout_start <= 0 or holdout_start >= len(records):
        return {
            "status": "insufficient_data",
            "samples": 0,
            "minimum_train_records": holdout_start,
        }
    correct = 0
    log_losses = []
    brier_scores = []
    for index in range(holdout_start, len(records)):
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
        correct += _top_prediction_accuracy(probabilities, actual_index)
    if not log_losses:
        return {"status": "insufficient_data", "samples": 0}
    mean_loss = sum(log_losses) / len(log_losses)
    variance = sum((value - mean_loss) ** 2 for value in log_losses) / len(log_losses)
    return {
        "status": "ok",
        "samples": len(log_losses),
        "accuracy": round(correct / len(log_losses), 6),
        "accuracy_wilson_95": _wilson_interval(correct, len(log_losses)),
        "log_loss": round(mean_loss, 6),
        "brier_score": round(sum(brier_scores) / len(brier_scores), 6),
        "stability_std": round(math.sqrt(variance), 6),
        "log_loss_samples": log_losses,
        "validation": "chronological_holdout",
        "holdout_start": holdout_start,
    }


def independent_verification(records, definition, baselines=None, min_train=30):
    baselines = baselines or {}
    n = len(records)
    if n < min_train * 2:
        return {
            "status": "INSUFFICIENT_DATA",
            "verified": False,
            "holdout_used": False,
            "reason": "Not enough records for development, validation and holdout splits.",
        }
    development_end = int(n * 0.6)
    validation_end = int(n * 0.8)
    development = evaluate_algorithm(records[:development_end], definition, min_train)
    validation = evaluate_algorithm(records[:validation_end], definition, min_train)

    holdout_metrics = None
    holdout_used = False
    if len(records) - validation_end >= max(5, min_train // 3):
        holdout_used = True
        holdout_metrics = evaluate_holdout(records, validation_end, definition)

    baseline_names = list(baselines.keys())
    result = {
        "status": "VERIFICATION_PENDING",
        "verified": False,
        "holdout_used": holdout_used,
        "splits": {
            "development": development,
            "validation": validation,
            "holdout": holdout_metrics,
        },
        "multiple_testing": {
            "method": "benjamini_hochberg",
            "candidate_count": len(baseline_names) + 1,
        },
    }
    if development.get("status") == "ok" and validation.get("status") == "ok" and holdout_used:
        if baselines:
            comparison = verify_against_baselines(validation, baselines)
            result["validation_comparison"] = comparison
            result["status"] = "INDEPENDENTLY_VERIFIED" if comparison["verified"] else "NOT_VERIFIED"
        else:
            result["status"] = "HOLDOUT_COMPLETE"
            result["reason"] = "Holdout metrics were computed; baselines were not supplied."
    return result


def analyze_prediction_failures(records, definition, min_train=30):
    if len(records) <= min_train:
        return {
            "status": "insufficient_data",
            "groups": [],
            "hypotheses": [],
        }
    errors = []
    for index in range(min_train, len(records)):
        probabilities = predict_total(records[:index], definition)
        actual = records[index]["total"]
        predicted = TOTALS[max(range(len(TOTALS)), key=probabilities.__getitem__)]
        actual_probability = probabilities[actual - TOTALS[0]]
        errors.append({
            "index": index,
            "actual": actual,
            "predicted": predicted,
            "error": abs(predicted - actual),
            "actual_probability": actual_probability,
            "log_loss": -math.log(max(actual_probability, 1e-15)),
        })
    thirds = max(1, math.ceil(len(errors) / 3))
    groups = []
    for phase in range(3):
        chunk = errors[phase * thirds:(phase + 1) * thirds]
        if chunk:
            groups.append({
                "phase": phase + 1,
                "samples": len(chunk),
                "mean_absolute_error": round(sum(row["error"] for row in chunk) / len(chunk), 6),
                "mean_log_loss": round(sum(row["log_loss"] for row in chunk) / len(chunk), 6),
                "wrong_count": sum(row["predicted"] != row["actual"] for row in chunk),
            })
    hypotheses = []
    if len(groups) >= 2 and groups[-1]["mean_log_loss"] > groups[0]["mean_log_loss"] * 1.1:
        hypotheses.append(
            "The latest period has materially worse calibration; test for a distribution regime change."
        )
    if groups and max(group["wrong_count"] / group["samples"] for group in groups) >= 0.7:
        hypotheses.append(
            "Prediction accuracy is consistently weak; the candidate may not encode the generating process."
        )
    return {
        "status": "ok",
        "samples": len(errors),
        "groups": groups,
        "hypotheses": hypotheses,
        "model_drift_suspected": (
            len(groups) >= 2
            and groups[-1]["mean_log_loss"] > groups[0]["mean_log_loss"] * 1.1
        ),
    }


def detect_distribution_drift(records, baseline_window=100, recent_window=30):
    if len(records) < recent_window + 10:
        return {
            "status": "INSUFFICIENT_DATA",
            "changed": False,
            "alert": False,
            "reason": "Need more observations than the baseline and recent windows.",
        }
    recent = records[-recent_window:]
    baseline = records[-(baseline_window + recent_window):-recent_window]
    if len(baseline) < 10:
        return {
            "status": "INSUFFICIENT_DATA",
            "changed": False,
            "alert": False,
            "reason": "Historical baseline window is too small.",
        }
    baseline_counts = Counter(row["total"] for row in baseline)
    recent_counts = Counter(row["total"] for row in recent)
    total_variation = sum(
        abs(recent_counts[total] / len(recent) - baseline_counts[total] / len(baseline))
        for total in TOTALS
    ) / 2
    threshold = max(0.08, 1.96 * math.sqrt(1 / len(baseline) + 1 / len(recent)))
    changed = total_variation > threshold
    return {
        "status": "CHANGE_DETECTED" if changed else "NO_SIGNIFICANT_CHANGE",
        "changed": changed,
        "alert": changed,
        "total_variation": round(total_variation, 6),
        "threshold": round(threshold, 6),
        "baseline_window": len(baseline),
        "recent_window": len(recent),
        "requires_reverification": changed,
    }


def confidence_assessment(metrics, baselines=None, replication_verified=False):
    baselines = baselines or {}
    if metrics.get("status") != "ok":
        return {
            "level": "INSUFFICIENT_EVIDENCE",
            "score": 0.0,
            "factors": {"samples": 0},
        }
    samples = metrics["samples"]
    stability = max(0.0, 1.0 - min(1.0, metrics.get("stability_std", 1.0)))
    sample_factor = min(1.0, samples / 100)
    improvement_factor = 0.0
    if baselines:
        gains = []
        for baseline in baselines.values():
            if baseline.get("status") == "ok":
                gains.append(
                    max(0.0, baseline["log_loss"] - metrics["log_loss"])
                    + max(0.0, baseline["brier_score"] - metrics["brier_score"])
                )
        improvement_factor = min(1.0, sum(gains) / max(1, len(gains)))
    calibration = max(0.0, 1.0 - metrics.get("probability_calibration", 1.0) * 4)
    score = (
        0.25 * stability
        + 0.25 * sample_factor
        + 0.25 * improvement_factor
        + 0.15 * calibration
        + (0.10 if replication_verified else 0.0)
    )
    level = "HIGH" if score >= 0.75 else "MODERATE" if score >= 0.5 else "LOW"
    return {
        "level": level,
        "score": round(score, 6),
        "factors": {
            "average_log_loss": metrics["log_loss"],
            "brier_score": metrics["brier_score"],
            "accuracy_wilson_95": metrics["accuracy_wilson_95"],
            "stability_std": metrics["stability_std"],
            "window_log_losses": metrics["window_log_losses"],
            "replication_verified": replication_verified,
        },
    }


def skeptical_review(
    metrics,
    baselines,
    candidate_count=1,
    multiple_testing=None,
    candidate_index=None,
    independent_replication_verified=False,
):
    multiple_testing = multiple_testing or {"method": "none"}
    comparison = verify_against_baselines(metrics, baselines)
    adjusted_candidates = max(1, int(candidate_count))
    adjusted_p_value = None
    if (
        multiple_testing.get("method") == "benjamini_hochberg"
        and candidate_index is not None
        and 0 <= candidate_index < len(multiple_testing.get("adjusted", []))
    ):
        adjusted_p_value = multiple_testing["adjusted"][candidate_index]
    passed_initial_review = (
        comparison["status"] == "PROMISING"
        and adjusted_p_value is not None
        and adjusted_p_value <= multiple_testing.get("alpha", 0.05)
    )
    can_claim = passed_initial_review and bool(independent_replication_verified)
    replication_required = not bool(independent_replication_verified)
    return {
        "status": "PASSED_INITIAL_REVIEW" if passed_initial_review else "CLAIM_REJECTED",
        "passed_initial_review": passed_initial_review,
        "can_claim_discovery": can_claim,
        "adjusted_p_value": adjusted_p_value,
        "claims": [
            "Random performance improvement",
            "Data leakage",
            "Multiple-testing selection bias",
        ],
        "candidate_count": adjusted_candidates,
        "multiple_testing": multiple_testing,
        "independent_replication_required": replication_required,
        "result": (
            "Candidate passed initial skeptical review; independent replication is still required."
            if passed_initial_review and not can_claim
            else "Candidate passed skeptical review and independent replication."
            if can_claim
            else "Candidate did not pass initial skeptical review."
        ),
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
