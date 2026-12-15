# 다른 사람이 수집한 CSV 검사와 가져오기, 통합 CSV 만들기 (표준 라이브러리만 사용)
#
#   python datatools.py check     data_inbox 폴더의 파일을 검사만 함
#   python datatools.py import    검사를 통과한 파일을 shared_data(통합 데이터)로 복사. 내 데이터와 섞지 않음
#   python datatools.py merge     내 데이터(train_data)를 merged 폴더의 CSV로 합침
#   python datatools.py merge all 내 데이터 + 통합 데이터를 merged/all_sources 폴더에 합침
import csv
import hashlib
import io
import shutil
import statistics
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src" / "beacon"))
from beacon import BEACONS, ROOM_H, ROOM_W  # noqa: E402

TRAIN_DIR = HERE / "train_data"      # 내가 수집한 데이터
SHARED_DIR = HERE / "shared_data"    # 다른 사람에게서 받은 통합 데이터
INBOX_DIR = HERE / "data_inbox"
MERGED_DIR = HERE / "merged"
BEACON_IDS = sorted(BEACONS)
COLUMNS = ["timestamp", "scanner_id", "beacon_id", "rssi", "x", "y"]
MIN_PER_BEACON = 20   # 좌표·비콘당 이보다 적으면 경고
OFFSET_WARN_DB = 8    # 같은 좌표에서 기존 데이터와 이 이상 차이 나면 경고


def read_rows(text: str) -> tuple[list[dict], list[str]]:
    """(읽은 행, 오류). 오류가 하나라도 있으면 가져오지 않습니다."""
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        return [], [f"열이 없습니다: {', '.join(missing)} (쉼표로 구분된 CSV인지 확인)"]

    rows, bad = [], {}
    for number, record in enumerate(reader, 2):
        try:
            row = {"timestamp": datetime.strptime(record["timestamp"], "%Y-%m-%d %H:%M:%S"),
                   "scanner_id": record["scanner_id"].strip(), "beacon_id": record["beacon_id"].strip(),
                   "rssi": float(record["rssi"]), "x": float(record["x"]), "y": float(record["y"])}
        except (AttributeError, TypeError, ValueError):
            bad.setdefault("형식이 틀린 행 (시각은 2026-01-01 09:00:00 형식)", []).append(number)
            continue
        if row["beacon_id"] not in BEACONS:
            bad.setdefault("등록되지 않은 비콘", []).append(number)
        elif not -100 <= row["rssi"] <= -20:
            bad.setdefault("RSSI가 -100~-20 밖", []).append(number)
        elif not (0 <= row["x"] <= ROOM_W and 0 <= row["y"] <= ROOM_H):
            bad.setdefault(f"좌표가 방 밖 (x 0~{ROOM_W:g}, y 0~{ROOM_H:g})", []).append(number)
        else:
            rows.append(row)

    total = len(rows) + sum(map(len, bad.values()))
    errors = []
    for reason, numbers in bad.items():
        if len(numbers) > total * 0.01:  # 1% 이하는 그 행만 버림
            errors.append(f"{reason}: {len(numbers)}행 (예: {numbers[0]}번째 줄)")
    if not rows:
        errors.append("쓸 수 있는 행이 없습니다.")
    return rows, errors


def medians(rows: list[dict]) -> dict:
    """{(x, y, beacon_id): (RSSI 중앙값, 표본 수)}"""
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["x"], r["y"], r["beacon_id"]), []).append(r["rssi"])
    return {k: (statistics.median(v), len(v)) for k, v in groups.items()}


def warnings_for(rows: list[dict], existing: list[dict]) -> list[str]:
    """가져올 수는 있지만 사람이 확인해야 하는 것."""
    new, old = medians(rows), medians(existing)
    out = []
    points = sorted({(x, y) for x, y, _ in new})
    for x, y in points:
        short = [b for b in BEACON_IDS if new.get((x, y, b), (0, 0))[1] < MIN_PER_BEACON]
        if short:
            out.append(f"({x:g}, {y:g}) 표본 부족: {', '.join(short)}")
    diffs = [new[k][0] - old[k][0] for k in new if k in old]
    if diffs:
        offset = statistics.median(diffs)
        if abs(offset) >= OFFSET_WARN_DB:
            out.append(f"기존 데이터보다 신호가 전체적으로 {offset:+.0f}dB 다릅니다. 장치 감도 차이일 수 있습니다.")
        spread = statistics.median(abs(d - offset) for d in diffs)
        if spread >= OFFSET_WARN_DB:
            out.append(f"같은 좌표의 신호 모양이 기존과 많이 다릅니다 (차이 {spread:.0f}dB). "
                       "원점(오른쪽 맨 위)과 x, y 방향을 같게 썼는지 확인하세요.")
    return out


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_folder(folder: Path) -> list[dict]:
    rows = []
    for path in sorted(folder.glob("*.csv")):
        found, _ = read_rows(path.read_text(encoding="utf-8-sig", errors="replace"))
        rows += [{**r, "source_file": path.name} for r in found]
    return rows


def inspect(path: Path, *folders: Path) -> tuple[list[str], list[str], list[dict]]:
    """(오류, 경고, 읽은 행)"""
    try:
        rows, errors = read_rows(path.read_text(encoding="utf-8-sig"))
    except UnicodeError:
        return ["UTF-8 CSV가 아닙니다. 엑셀에서 저장했다면 원본을 다시 받으세요."], [], []
    folders = folders or (TRAIN_DIR, SHARED_DIR)
    if any(digest(p) == digest(path) for folder in folders for p in folder.glob("*.csv")):
        errors.append("이미 있는 파일입니다.")
    elif any((folder / path.name).exists() for folder in folders):
        errors.append("같은 이름의 파일이 있습니다. 이름을 바꿔 주세요.")
    warnings = [] if errors else warnings_for(rows, [r for folder in folders for r in load_folder(folder)])
    return errors, warnings, rows


def run_import(apply: bool, inbox: Path = INBOX_DIR, target: Path = SHARED_DIR) -> int:
    inbox.mkdir(exist_ok=True)
    files = sorted(inbox.glob("*.csv"))
    if not files:
        print(f"검사할 파일이 없습니다. 받은 CSV를 {inbox} 에 넣으세요.")
        return 0
    copied = 0
    for path in files:
        errors, warnings, rows = inspect(path, *((TRAIN_DIR, target) if target == SHARED_DIR else (target,)))
        points = sorted({(r["x"], r["y"]) for r in rows})
        print(f"\n{path.name}: {len(rows)}행, 좌표 {len(points)}곳")
        for message in errors:
            print(f"  [거절] {message}")
        for message in warnings:
            print(f"  [확인] {message}")
        if apply and not errors:
            target.mkdir(exist_ok=True)
            shutil.copy2(path, target / path.name)
            copied += 1
            print(f"  → {target.name}에 복사했습니다.")
    if not apply:
        print("\n검사만 했습니다. 가져오려면: python datatools.py import")
    return copied


def merge(train_dir: Path = TRAIN_DIR, out_dir: Path = MERGED_DIR, *more: Path) -> tuple[int, int]:
    """보기 쉽게 비콘을 열로 펼친 CSV 두 개를 만듭니다. 원본은 바꾸지 않습니다."""
    folders = (train_dir, *more)
    rows = [r for folder in folders for r in load_folder(folder)]
    seconds: dict = {}
    for r in rows:
        key = (r["x"], r["y"], r["scanner_id"], r["timestamp"], r["source_file"])
        seconds.setdefault(key, {})[r["beacon_id"]] = r["rssi"]
    points: dict = {}
    for r in rows:
        points.setdefault((r["x"], r["y"], r["scanner_id"]), {}).setdefault(r["beacon_id"], []).append(r["rssi"])

    out_dir.mkdir(parents=True, exist_ok=True)
    # 수집 원본 형식 그대로 이어 붙인 것 (값을 바꾸거나 빼지 않음)
    with (out_dir / "raw_data.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
        w.writeheader()
        for path in [p for folder in folders for p in sorted(folder.glob("*.csv"))]:
            with path.open(newline="", encoding="utf-8-sig") as source:
                w.writerows(csv.DictReader(source))
    with (out_dir / "all_data.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "scanner_id", "timestamp", *BEACON_IDS, "잡힌_비콘수", "source_file"])
        for (x, y, scanner, time, source), found in sorted(seconds.items()):
            w.writerow([f"{x:g}", f"{y:g}", scanner, time.strftime("%Y-%m-%d %H:%M:%S"),
                        *[f"{found[b]:g}" if b in found else "" for b in BEACON_IDS], len(found), source])
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "scanner_id", *[f"{b}_중앙값" for b in BEACON_IDS],
                    *[f"{b}_표본수" for b in BEACON_IDS], "표본_합계"])
        for (x, y, scanner), found in sorted(points.items()):
            counts = [len(found.get(b, [])) for b in BEACON_IDS]
            w.writerow([f"{x:g}", f"{y:g}", scanner,
                        *[f"{statistics.median(found[b]):g}" if b in found else "" for b in BEACON_IDS],
                        *counts, sum(counts)])
    return len(seconds), len(points)


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command in ("check", "import"):
        run_import(command == "import")
    elif command == "merge":
        everything = sys.argv[2:] == ["all"]
        out = MERGED_DIR / "all_sources" if everything else MERGED_DIR
        lines, points = merge(TRAIN_DIR, out, *([SHARED_DIR] if everything else []))
        print(f"저장: {out}  (raw_data.csv, all_data.csv {lines}줄, summary.csv {points}줄)")
    else:
        print("사용: python datatools.py check | import | merge")


if __name__ == "__main__":
    main()
