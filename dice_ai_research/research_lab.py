from collections import Counter, defaultdict
from itertools import product
from math import log2


def entropy(counter):
    n = sum(counter.values())
    if not n:
        return 0.0
    return -sum((v / n) * log2(v / n) for v in counter.values() if v)


def analyze_sequence_history(records, triple_top_n=10):
    """Return JSON-ready historical and conditional next-roll analysis."""
    valid_records = [
        row for row in records
        if isinstance(row.get("dice"), (list, tuple))
        and len(row["dice"]) == 3
        and all(isinstance(face, int) and 1 <= face <= 6 for face in row["dice"])
    ]
    triples = [tuple(row["dice"]) for row in valid_records]
    totals = [int(row["total"]) for row in valid_records]
    outcomes = [row["outcome"] for row in valid_records]
    possible_totals = tuple(range(3, 19))
    possible_faces = tuple(range(1, 7))
    possible_triples = tuple(product(possible_faces, repeat=3))

    if not valid_records:
        return {
            "status": "INSUFFICIENT_DATA",
            "sample_size": 0,
            "reason": "No validated dice observations are available.",
        }

    latest = valid_records[-1]
    latest_dice = triples[-1]
    latest_total = totals[-1]

    total_counts = Counter(totals)
    historical_total_distribution = {
        str(total): {
            "count": total_counts[total],
            "probability": round(total_counts[total] / len(totals), 8),
        }
        for total in possible_totals
    }

    total_transitions = defaultdict(Counter)
    triple_transitions = defaultdict(Counter)
    position_transitions = [defaultdict(Counter) for _ in range(3)]
    outcome_transitions = defaultdict(Counter)
    for index in range(len(valid_records) - 1):
        previous_total, next_total = totals[index], totals[index + 1]
        previous_triple, next_triple = triples[index], triples[index + 1]
        total_transitions[previous_total][next_total] += 1
        triple_transitions[previous_triple][next_triple] += 1
        outcome_transitions[outcomes[index]][outcomes[index + 1]] += 1
        for position in range(3):
            position_transitions[position][previous_triple[position]][
                next_triple[position]
            ] += 1

    prior_counts = Counter(triples)
    prior_denominator = len(triples) + len(possible_triples)
    triple_prior = {
        triple: (prior_counts[triple] + 1) / prior_denominator
        for triple in possible_triples
    }
    current_total_transitions = total_transitions[latest_total]
    total_context_count = sum(current_total_transitions.values())
    total_prior = {
        total: (total_counts[total] + 1) / (len(totals) + len(possible_totals))
        for total in possible_totals
    }
    total_smoothing = 10.0
    next_total_distribution = {
        str(total):         round(
            (
                current_total_transitions[total]
                + total_smoothing * total_prior[total]
            )
            / (total_context_count + total_smoothing),
        12,
        )
        for total in possible_totals
    }
    ranked_totals = sorted(
        possible_totals,
        key=lambda total: (-next_total_distribution[str(total)], total),
    )
    expected_next_total = sum(
        total * next_total_distribution[str(total)]
        for total in possible_totals
    )

    position_analysis = []
    for position in range(3):
        face_counts = Counter(triple[position] for triple in triples)
        current_face = latest_dice[position]
        conditional_counts = position_transitions[position][current_face]
        context_count = sum(conditional_counts.values())
        position_distribution = {
            str(face): round(
                (conditional_counts[face] + 3.0 / 6)
                / (context_count + 3.0),
                8,
            )
            for face in possible_faces
        }
        ranked_faces = sorted(
            possible_faces,
            key=lambda face: (-position_distribution[str(face)], face),
        )
        position_analysis.append({
            "position": position + 1,
            "latest_face": current_face,
            "historical_face_counts": {
                str(face): face_counts[face] for face in possible_faces
            },
            "next_face_given_latest_face": {
                "observations": context_count,
                "smoothing": "Dirichlet(0.5 per face)",
                "probabilities": position_distribution,
                "top_face": ranked_faces[0],
                "top_probability": position_distribution[str(ranked_faces[0])],
            },
        })

    current_triple_transitions = triple_transitions[latest_dice]
    triple_context_count = sum(current_triple_transitions.values())
    triple_smoothing = 20.0
    next_triple_distribution = {
        triple: (
            current_triple_transitions[triple]
            + triple_smoothing * triple_prior[triple]
        ) / (triple_context_count + triple_smoothing)
        for triple in possible_triples
    }
    ranked_triples = sorted(
        possible_triples,
        key=lambda triple: (-next_triple_distribution[triple], triple),
    )
    outcome_context = outcome_transitions[outcomes[-1]]
    outcome_context_count = sum(outcome_context.values())
    outcome_distribution = {
        label: round(
            (outcome_context[label] + 1)
            / (outcome_context_count + 2),
            8,
        )
        for label in ("TAI", "XIU")
    }
    trailing_outcome_streak = 1
    for outcome in reversed(outcomes[:-1]):
        if outcome != outcomes[-1]:
            break
        trailing_outcome_streak += 1

    round_no = latest.get("round_no")
    try:
        next_round = int(round_no) + 1 if round_no is not None else None
    except (TypeError, ValueError):
        next_round = None

    return {
        "status": "ok",
        "sample_size": len(valid_records),
        "latest_observation": {
            "session": latest.get("session"),
            "round_no": round_no,
            "total": latest_total,
            "dice_by_position": list(latest_dice),
            "outcome": outcomes[-1],
            "next_round": next_round,
        },
        "historical_total_distribution": historical_total_distribution,
        "next_total_given_latest_total": {
            "condition": {"previous_total": latest_total},
            "observations": total_context_count,
            "most_likely_total": ranked_totals[0],
            "most_likely_probability": next_total_distribution[str(ranked_totals[0])],
            "expected_total": round(expected_next_total, 8),
            "probabilities": next_total_distribution,
            "top_candidates": [
                {
                    "total": total,
                    "probability": next_total_distribution[str(total)],
                }
                for total in ranked_totals[:5]
            ],
        },
        "dice_positions": position_analysis,
        "next_ordered_triple_given_latest_triple": {
            "condition": {"previous_dice_by_position": list(latest_dice)},
            "observations": triple_context_count,
            "smoothing": "20 prior observations weighted by full-history ordered-triple frequencies",
            "fallback": (
                "conditional transition plus historical ordered-triple frequencies"
                if triple_context_count
                else "historical ordered-triple frequencies; no exact prior-triple transition observed"
            ),
            "distribution": [
                {
                    "dice_by_position": list(triple),
                    "total": sum(triple),
                    "probability": round(next_triple_distribution[triple], 10),
                    "observed_transition_count": current_triple_transitions[triple],
                }
                for triple in possible_triples
            ],
            "top_candidates": [
                {
                    "dice_by_position": list(triple),
                    "total": sum(triple),
                    "probability": round(next_triple_distribution[triple], 10),
                    "observed_transition_count": current_triple_transitions[triple],
                }
                for triple in ranked_triples[:max(1, int(triple_top_n))]
            ],
        },
        "next_outcome_given_latest_outcome": {
            "condition": {"previous_outcome": outcomes[-1]},
            "observations": outcome_context_count,
            "probabilities": outcome_distribution,
        },
        "patterns": {
            "current_outcome_streak": {
                "outcome": outcomes[-1],
                "length": trailing_outcome_streak,
            },
            "historical_exact_latest_triple_count": sum(
                count for triple, count in Counter(triples).items()
                if triple == latest_dice
            ),
        },
        "interpretation": {
            "prediction_is_guaranteed": False,
            "description": (
                "Probabilities summarize historical frequencies and conditional transitions. "
                "They do not establish that future dice outcomes are predictable."
            ),
        },
    }


def run_research(records):
    totals, outcomes, ordered, unordered, faces = Counter(), Counter(), Counter(), Counter(), Counter()
    transitions = Counter()
    conditional = defaultdict(Counter)
    for row in records:
        dice = tuple(row["dice"])
        totals[row["total"]] += 1
        outcomes[row["outcome"]] += 1
        ordered[dice] += 1
        unordered[tuple(sorted(dice))] += 1
        faces.update(dice)
    for previous, current in zip(records, records[1:]):
        transitions[(previous["outcome"], current["outcome"])] += 1
        conditional[previous["outcome"]][current["outcome"]] += 1

    n = len(records)
    theoretical = Counter()
    for dice in product(range(1, 7), repeat=3):
        theoretical[sum(dice)] += 1
    total_rows = {
        str(t): {
            "observed": totals[t],
            "observed_rate": round(totals[t] / n, 6) if n else 0,
            "theoretical_count_out_of_216": theoretical[t],
            "theoretical_probability": round(theoretical[t] / 216, 6),
        }
        for t in range(3, 19)
    }
    return {
        "sample_size": n,
        "total_distribution": total_rows,
        "outcomes": {k: {"count": outcomes[k], "rate": round(outcomes[k] / n, 6) if n else 0} for k in ("TAI", "XIU")},
        "ordered_triple_count_seen": len(ordered),
        "ordered_triples": {"-".join(map(str, k)): v for k, v in ordered.items()},
        "unordered_triple_count_seen": len(unordered),
        "faces": {str(i): {"count": faces[i], "rate": round(faces[i] / (3*n), 6) if n else 0} for i in range(1, 7)},
        "outcome_entropy_bits": round(entropy(outcomes), 6),
        "transitions": {f"{a}->{b}": v for (a, b), v in transitions.items()},
        "transition_probabilities": {
            prev: {nxt: round(count / sum(c.values()), 6) for nxt, count in c.items()}
            for prev, c in conditional.items()
        },
        "note": "Dữ liệu được sắp theo update_at nếu parse được, nếu không dùng round_no. Kiểm tra thứ tự thực tế của API trước khi diễn giải chuỗi.",
    }
