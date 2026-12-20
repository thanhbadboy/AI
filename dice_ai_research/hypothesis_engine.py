def propose_hypotheses(research):
    n = research.get("sample_size", 0)
    if n < 100:
        return [{"name": "Cỡ mẫu", "status": "needs_more_data", "question": "Cần thêm dữ liệu trước khi kiểm định các sai lệch nhỏ."}]
    return [
        {"name": "Phân phối tổng", "status": "needs_statistical_test", "question": "Tần suất tổng 3–18 có phù hợp xác suất lý thuyết của 3 xúc xắc công bằng không?"},
        {"name": "Cân bằng Tài/Xỉu", "status": "needs_statistical_test", "question": "Tỷ lệ Tài/Xỉu có khác kỳ vọng lý thuyết không?"},
        {"name": "Phân phối mặt xúc xắc", "status": "needs_statistical_test", "question": "Sáu mặt có xuất hiện với tần suất tương thích nhau không?"},
        {"name": "Phụ thuộc chuỗi", "status": "needs_out_of_sample_test", "question": "Kết quả vòng trước có cung cấp thông tin ngoài mẫu cho vòng sau không?"},
        {"name": "Bộ ba có thứ tự", "status": "needs_multiple_testing_correction", "question": "Có bộ ba nào xuất hiện lệch đáng kể sau khi hiệu chỉnh kiểm định nhiều lần không?"},
    ]
