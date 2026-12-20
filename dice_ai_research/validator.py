from datetime import datetime


def _sort_key(row):
    value = row.get("update_at")
    if value:
        try:
            return (0, datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp())
        except (ValueError, TypeError, OverflowError):
            pass
    try:
        return (1, int(row.get("round_no")))
    except (ValueError, TypeError):
        return (2, str(row.get("round_no", "")))


def validate_records(rows):
    valid, rejected, seen = [], 0, set()
    for row in rows:
        try:
            dice_raw = row["dice"]
            dice = tuple(int(x) for x in dice_raw)
            if len(dice) != 3 or any(x < 1 or x > 6 for x in dice):
                raise ValueError("dice không hợp lệ")
            total = sum(dice)
            if "tong" in row and int(row["tong"]) != total:
                raise ValueError("tổng không khớp dice")
            key = (str(row.get("session", "")), str(row.get("round_no", "")))
            if row.get("round_no") is None:
                key = (str(row.get("update_at", "")), str(dice))
            if key in seen:
                continue
            seen.add(key)
            valid.append({
                "session": row.get("session"),
                "round_no": row.get("round_no"),
                "dice": dice,
                "total": total,
                "outcome": "TAI" if total >= 11 else "XIU",
                "update_at": row.get("update_at"),
            })
        except (KeyError, TypeError, ValueError):
            rejected += 1
    valid.sort(key=_sort_key)
    return valid, rejected
