from collections import Counter


def evaluate_baselines(records):
    # Walk-forward: dự đoán lớp phổ biến nhất trong phần quá khứ, không dùng tương lai.
    if len(records) < 30:
        return {"status": "insufficient_data", "minimum_records": 30}
    history = Counter()
    correct, evaluated = 0, 0
    for index, row in enumerate(records):
        if index >= 20 and history:
            prediction = history.most_common(1)[0][0]
            correct += int(prediction == row["outcome"])
            evaluated += 1
        history[row["outcome"]] += 1
    return {
        "status": "ok",
        "method": "walk_forward_majority_baseline",
        "evaluated": evaluated,
        "accuracy": round(correct / evaluated, 6) if evaluated else None,
        "warning": "Accuracy không chứng minh có khả năng dự đoán; hãy so sánh với baseline ngẫu nhiên và đánh giá trên nhiều giai đoạn.",
    }
