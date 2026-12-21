import math


def _regularized_gamma_q(shape, value):
    if shape <= 0 or value < 0:
        raise ValueError("gamma shape must be positive and value non-negative")
    if value == 0:
        return 1.0
    log_factor = -value + shape * math.log(value) - math.lgamma(shape)
    if value < shape + 1:
        term = total = 1.0 / shape
        current_shape = shape
        for _ in range(10000):
            current_shape += 1
            term *= value / current_shape
            total += term
            if abs(term) <= abs(total) * 1e-14:
                break
        lower_tail = total * math.exp(log_factor)
        return min(1.0, max(0.0, 1.0 - lower_tail))

    tiny = 1e-300
    b_value = value + 1 - shape
    c_value = 1 / tiny
    d_value = 1 / b_value
    fraction = d_value
    for iteration in range(1, 10001):
        coefficient = -iteration * (iteration - shape)
        b_value += 2
        d_value = coefficient * d_value + b_value
        if abs(d_value) < tiny:
            d_value = tiny
        c_value = b_value + coefficient / c_value
        if abs(c_value) < tiny:
            c_value = tiny
        d_value = 1 / d_value
        delta = d_value * c_value
        fraction *= delta
        if abs(delta - 1) <= 1e-14:
            break
    return min(1.0, max(0.0, math.exp(log_factor) * fraction))


def _chi_square_test(observed, expected_probabilities):
    sample_size = sum(observed)
    if sample_size == 0:
        return {
            "status": "insufficient_data",
            "sample_size": 0,
            "chi2": None,
            "degrees_of_freedom": None,
            "p_value": None,
            "warning": "No observations.",
        }
    expected = [sample_size * probability for probability in expected_probabilities]
    statistic = sum(
        (actual - estimate) ** 2 / estimate
        for actual, estimate in zip(observed, expected)
        if estimate > 0
    )
    degrees_of_freedom = len(observed) - 1
    low_expected = [round(value, 6) for value in expected if value < 5]
    return {
        "status": "ok" if not low_expected else "low_expected_counts",
        "sample_size": sample_size,
        "chi2": round(statistic, 6),
        "degrees_of_freedom": degrees_of_freedom,
        "p_value": round(
            _regularized_gamma_q(degrees_of_freedom / 2, statistic / 2),
            8,
        ),
        "low_expected_bins": len(low_expected),
        "warning": (
            "Chi-square approximation may be unreliable: some expected counts are below 5."
            if low_expected
            else None
        ),
    }


def _binomial_exact_two_sided(successes, trials, probability):
    if trials <= 0 or not 0 <= successes <= trials or not 0 < probability < 1:
        return None
    observed_log_probability = (
        math.lgamma(trials + 1)
        - math.lgamma(successes + 1)
        - math.lgamma(trials - successes + 1)
        + successes * math.log(probability)
        + (trials - successes) * math.log1p(-probability)
    )
    tail_probability = 0.0
    for count in range(trials + 1):
        log_probability = (
            math.lgamma(trials + 1)
            - math.lgamma(count + 1)
            - math.lgamma(trials - count + 1)
            + count * math.log(probability)
            + (trials - count) * math.log1p(-probability)
        )
        if log_probability <= observed_log_probability + 1e-12:
            tail_probability += math.exp(log_probability)
    return min(1.0, tail_probability)


def propose_hypotheses(research):
    sample_size = research.get("sample_size", 0)
    if sample_size < 100:
        return [{
            "name": "Cỡ mẫu",
            "status": "needs_more_data",
            "question": "Cần thêm dữ liệu trước khi kiểm định các sai lệch nhỏ.",
        }]

    total_distribution = research.get("total_distribution", {})
    observed_totals = [
        int(total_distribution.get(str(total), {}).get("observed", 0))
        for total in range(3, 19)
    ]
    theoretical_probabilities = [
        total_distribution.get(str(total), {}).get(
            "theoretical_probability",
            0,
        )
        for total in range(3, 19)
    ]
    total_test = _chi_square_test(observed_totals, theoretical_probabilities)

    observed_faces = [
        int(research.get("faces", {}).get(str(face), {}).get("count", 0))
        for face in range(1, 7)
    ]
    face_test = _chi_square_test(observed_faces, [1 / 6] * 6)

    ordered_triples = research.get("ordered_triples", {})
    storm_count = sum(
        int(count)
        for triple, count in ordered_triples.items()
        if len(triple.split("-")) == 3 and len(set(triple.split("-"))) == 1
    )
    storm_test = {
        "status": "ok",
        "successes": storm_count,
        "trials": sample_size,
        "expected_probability": 1 / 36,
        "p_value": round(
            _binomial_exact_two_sided(storm_count, sample_size, 1 / 36),
            8,
        ),
        "warning": None,
    }
    return [
        {
            "name": "Phân phối tổng",
            "status": total_test["status"],
            "question": "Tần suất tổng 3–18 có phù hợp xác suất lý thuyết của 3 xúc xắc công bằng không?",
            "test": "chi_square_goodness_of_fit",
            "results": total_test,
            "warning": total_test["warning"],
        },
        {
            "name": "Cân bằng Tài/Xỉu",
            "status": "needs_statistical_test",
            "question": "Tỷ lệ Tài/Xỉu có khác kỳ vọng lý thuyết không?",
            "note": "Theoretical total distribution test above evaluates this broader distribution.",
        },
        {
            "name": "Phân phối mặt xúc xắc",
            "status": face_test["status"],
            "question": "Sáu mặt có xuất hiện với tần suất tương thích nhau không?",
            "test": "chi_square_goodness_of_fit",
            "results": face_test,
            "warning": face_test["warning"],
        },
        {
            "name": "Phụ thuộc chuỗi",
            "status": "needs_out_of_sample_test",
            "question": "Kết quả vòng trước có cung cấp thông tin ngoài mẫu cho vòng sau không?",
        },
        {
            "name": "Tỷ lệ Bão (ba mặt giống nhau)",
            "status": "ok",
            "question": "Tỷ lệ ba xúc xắc cùng mặt có phù hợp xác suất lý thuyết 1/36 không?",
            "test": "exact_binomial_two_sided",
            "results": storm_test,
        },
        {
            "name": "Bộ ba có thứ tự",
            "status": "needs_multiple_testing_correction",
            "question": "Có bộ ba nào xuất hiện lệch đáng kể sau khi hiệu chỉnh kiểm định nhiều lần không?",
        },
    ]
