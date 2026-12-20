from collections import Counter, defaultdict
from math import log2
from itertools import product


def entropy(counter):
    n = sum(counter.values())
    if not n:
        return 0.0
    return -sum((v / n) * log2(v / n) for v in counter.values() if v)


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
