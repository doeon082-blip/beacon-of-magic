import asyncio
import csv
import os
import queue
import statistics
import subprocess
import threading
import time
from datetime import datetime

from bleak import BleakScanner
from bleak.backends.device import BLEDevice
from bleak.backends.scanner import AdvertisementData

import beaconExcel
import beaconReport

# ================= 설정 =================
TARGET_MAJOR = 40011
BEACON_LABELS = ["AE:C3", "B3:7D", "AE:BB", "B3:6D", "AA:A5", "3C:34"]  #비어있으면 TARGET_MAJOR 전체 허용
DURATION_SEC = 60                                     # 1회 수집 시간(초)
REPEAT_COUNT = 5                                      # 지점당 연속 수집 횟수
# 어느 폴더에서 실행해도 항상 Beacon/train_data에 저장
OUT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "train_data"))
SESSION = datetime.now().strftime("%Y%m%d_%H%M%S")

SCANNER_ID = "scanner-01"       # 기본 스캐너 ID (임의 지정 가능)
PROMPT_SCANNER_ID = True        # True면 시작 시 scanner_id 직접 입력/확인

SCANNING_MODE = "active"         # beaconScanCompare.py로 비교한 뒤 "passive"로 바꿀 수 있음
TURN_WAIT_SEC = 8                # 회차 사이에 방향을 돌리는 시간(초), 0이면 바로 다음 회차
VOICE_ON = True                  # 음성 안내 (Windows)
SOUND_ON = True                  # 신호 세기 음악 (Windows)
SOUND_EVERY_SEC = 2              # 신호음 간격(초)
MISSING_SEC = 25                 # 이 시간 동안 안 잡히면 경고
# 품질 등급 기준: 수신율 = (비콘이 잡힌 초) / (전체 초)
GRADE_RATES = (("S", 0.17), ("A", 0.14), ("B", 0.10))   # 미달이면 C
UNSTABLE_STD = 6.0               # RSSI 표준편차가 이보다 크면 한 등급 하락
BT_SILENT_SEC = 10               # 주변 BLE 신호가 하나도 없는 시간이 이보다 길면 블루투스 이상으로 판단

# ================= 공유 상태 =================
logging_active = threading.Event()
current_coord = (0.0, 0.0)
coord_lock = threading.Lock()
log_queue: queue.Queue = queue.Queue()
seen_beacons = set()
seen_lock = threading.Lock()
last_advertisement = 0.0         # 아무 BLE 신호나 마지막으로 받은 시각 (블루투스 동작 확인용)
scan_error = ""                  # 스캔 시작에 실패한 이유


def format_timestamp(ts: float) -> str:
    # 초 단위까지만 포맷: 예) 2026-12-13 11:45:00
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def format_avg_rssi(values: list[int | float]):
    avg = round(sum(values) / len(values), 1)
    return int(avg) if avg.is_integer() else avg


def callback(device: BLEDevice, adv: AdvertisementData):
    global last_advertisement
    last_advertisement = time.time()

    md = adv.manufacturer_data
    if 0x004C not in md:
        return
    p = md[0x004C]
    # iBeacon 포맷 검증
    if not (len(p) >= 23 and p[0] == 0x02 and p[1] == 0x15):
        return
    if int.from_bytes(p[18:20], "big") != TARGET_MAJOR:
        return

    beacon_id = device.address[-5:].upper()
    if BEACON_LABELS and beacon_id not in BEACON_LABELS:
        return

    now = time.time()
    with seen_lock:
        seen_beacons.add(beacon_id)

    if logging_active.is_set():
        with coord_lock:
            x, y = current_coord
        log_queue.put((format_timestamp(now), beacon_id, adv.rssi, x, y))


def bluetooth_silent(now: float) -> bool:
    return now - last_advertisement > BT_SILENT_SEC


def scan_thread():
    """스캔을 계속 유지합니다. 시작에 실패하거나 신호가 끊기면 스캐너를 다시 만듭니다."""
    async def run():
        global scan_error
        while True:
            try:
                async with BleakScanner(detection_callback=callback, scanning_mode=SCANNING_MODE):
                    scan_error = ""
                    started = time.time()
                    while time.time() - max(started, last_advertisement) <= BT_SILENT_SEC:
                        await asyncio.sleep(1)
            except Exception as e:  # 블루투스 꺼짐, 어댑터 없음 등 (종류가 다양함)
                scan_error = str(e) or type(e).__name__
            await asyncio.sleep(3)

    asyncio.run(run())


def flush_buckets(
    writer: csv.writer,
    scanner_id: str,
    buckets: dict[tuple[str, str, float, float], list[int]],
    active_sec: str | None,
) -> int:
    """
    active_sec이 지정되면 해당 초보다 이전 초의 버킷만 확정 기록합니다.
    active_sec이 None이면(종료 시) 남은 모든 버킷을 기록합니다.
    """
    written = 0
    keys_to_write = [
        k for k in buckets.keys()
        if active_sec is None or k[0] < active_sec
    ]
    # 시간순, 비콘 ID순 정렬하여 기록
    keys_to_write.sort(key=lambda k: (k[0], k[1]))

    for key in keys_to_write:
        ts_str, beacon_id, x, y = key
        vals = buckets.pop(key)
        avg_rssi = format_avg_rssi(vals)
        writer.writerow([ts_str, scanner_id, beacon_id, avg_rssi, x, y])
        written += 1
    return written


# ================= 음성 / 음악 =================
speech_queue: queue.Queue = queue.Queue()


def speech_worker():
    command = (
        "Add-Type -AssemblyName System.Speech; "
        "(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak($env:SPEAK_TEXT)"
    )
    while True:
        text = speech_queue.get()
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", command],
                env={**os.environ, "SPEAK_TEXT": text},
                capture_output=True,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError):
            pass  # 음성이 안 돼도 수집은 계속


def speak(text: str):
    if VOICE_ON and os.name == "nt":
        speech_queue.put(text)


def play_signal(rssi: float):
    """신호가 셀수록 높은 음을 냅니다. (-90dBm: 400Hz ~ -40dBm: 1200Hz)"""
    if not (SOUND_ON and os.name == "nt"):
        return
    import winsound

    freq = int(400 + (min(-40, max(-90, rssi)) + 90) * 16)
    threading.Thread(target=winsound.Beep, args=(freq, 80), daemon=True).start()


# ================= 화면 / 품질 점수 / 지도 =================
def status_line(round_no: int, remain: int, last: dict, now: float) -> str:
    """캐릭터, 진행 막대, 비콘별 신호 세기를 한 줄로 만듭니다."""
    labels = BEACON_LABELS or sorted(last)
    fresh = [b for b in labels if b in last and now - last[b][0] < MISSING_SEC]
    if labels and len(fresh) == len(labels):
        face = "(^o^)"
    elif len(fresh) >= len(labels) / 2 and fresh:
        face = "(o_o)"
    else:
        face = "(;_;)"

    done = min(10, max(0, int(10 * (DURATION_SEC - remain) / DURATION_SEC)))
    bars = []
    for b in labels:
        level = 0
        if b in fresh:
            level = 3 if last[b][1] >= -50 else 2 if last[b][1] >= -65 else 1
        bars.append(f"{b[-2:]}{'■' * level}{'□' * (3 - level)}")
    return f"{face} {round_no}/{REPEAT_COUNT} [{'■' * done}{'□' * (10 - done)}] {remain:2d}s {' '.join(bars)}"


def grade_round(samples: dict) -> str:
    """samples: {beacon_id: [(ts_str, rssi), ...]} → 등급을 출력하고 반환합니다."""
    labels = BEACON_LABELS or sorted(samples)
    rates, stds, missing = [], [], []
    for b in labels:
        values = samples.get(b, [])
        if not values:
            missing.append(b)
        rates.append(len({ts for ts, _ in values}) / DURATION_SEC)
        if len(values) > 1:
            stds.append(statistics.pstdev([r for _, r in values]))
        avg = f"{statistics.mean(r for _, r in values):.0f}dBm" if values else "없음"
        print(f"    {b}: 수신율 {rates[-1]:4.0%} | 평균 {avg}")

    rate = statistics.mean(rates) if rates else 0.0
    std = statistics.mean(stds) if stds else 0.0
    order = [name for name, _ in GRADE_RATES] + ["C"]
    grade = next((name for name, limit in GRADE_RATES if rate >= limit), "C")
    if std > UNSTABLE_STD:
        grade = order[min(order.index(grade) + 1, len(order) - 1)]
    if missing:
        grade = "C"

    mood = {"S": "(*^o^*) 최고야!", "A": "(^o^) 좋아!", "B": "(o_o) 괜찮아", "C": "(;_;) 다시 해줘..."}
    print(f"  품질 {grade}  {mood[grade]}  (수신율 {rate:.0%}, 흔들림 {std:.1f})")
    return grade


def draw_map(visited: set):
    """수집을 마친 좌표는 ■, 아직인 곳은 □로 표시합니다. (0, 0)은 오른쪽 맨 위."""
    xs = sorted({x for x, _ in visited}, reverse=True)
    ys = sorted({y for _, y in visited})
    print(f"\n  [지점 정복 지도] 정복 {len(visited)}곳")
    for y in ys:
        print(f"  y={y:<5g} " + "".join(f"  {'■' if (x, y) in visited else '□'}   " for x in xs))
    print("          " + "".join(f"x={x:<4g}" for x in xs))


def collect_point(writer: csv.writer, f, scanner_id: str, x: float, y: float, round_no: int, samples: dict) -> int:
    """한 지점에서 DURATION_SEC초 동안 1회 수집하고, 기록한 행 수를 반환합니다."""
    # 초가 바뀌는 순간에 시작 (앞 회차와 같은 timestamp가 중복 기록되지 않도록)
    start_time = int(time.time()) + 1
    time.sleep(max(0.0, start_time - time.time()))

    while not log_queue.empty():
        try:
            log_queue.get_nowait()
        except queue.Empty:
            break

    with coord_lock:
        global current_coord
        current_coord = (x, y)

    # key: (ts_str, beacon_id, x, y) -> [rssi1, rssi2, ...]
    buckets: dict[tuple[str, str, float, float], list[int]] = {}
    total_rows = 0
    end_time = start_time + DURATION_SEC
    logging_active.set()

    last: dict[str, tuple[float, int]] = {}   # beacon_id -> (마지막 수신 시각, rssi)
    warned: set[str] = set()
    bluetooth_warned = False
    next_sound = start_time + SOUND_EVERY_SEC

    try:
        while time.time() < end_time:
            while True:
                try:
                    ts_str, beacon_id, rssi, bx, by = log_queue.get_nowait()
                    buckets.setdefault((ts_str, beacon_id, bx, by), []).append(rssi)
                    samples.setdefault(beacon_id, []).append((ts_str, rssi))
                    last[beacon_id] = (time.time(), rssi)
                    warned.discard(beacon_id)
                except queue.Empty:
                    break

            current_sec = format_timestamp(time.time())
            total_rows += flush_buckets(writer, scanner_id, buckets, active_sec=current_sec)

            remain = max(0, int(end_time - time.time()))
            now = time.time()
            print(f"\r  {status_line(round_no, remain, last, now)}  ", end="", flush=True)

            if bluetooth_silent(now) and not bluetooth_warned:
                bluetooth_warned = True
                print("\n  ★ 블루투스 신호가 끊겼어요. 블루투스를 켜고, 이 회차는 다시 수집하세요.")
                speak("블루투스 신호가 끊겼어요")

            for b in BEACON_LABELS:
                seen_at = last[b][0] if b in last else start_time
                if now - seen_at >= MISSING_SEC and b not in warned:
                    warned.add(b)
                    print(f"\n  경고: {b} 비콘이 {MISSING_SEC}초째 안 잡혀요")
                    speak(f"{b.replace(':', ' ')} 비콘이 안 잡혀요")

            if now >= next_sound:
                next_sound = now + SOUND_EVERY_SEC
                recent = [r for t, r in last.values() if now - t < 5]
                if recent:
                    play_signal(statistics.mean(recent))
            time.sleep(min(0.2, max(0.0, end_time - time.time())))
    finally:
        logging_active.clear()
        while True:
            try:
                ts_str, beacon_id, rssi, bx, by = log_queue.get_nowait()
                buckets.setdefault((ts_str, beacon_id, bx, by), []).append(rssi)
                samples.setdefault(beacon_id, []).append((ts_str, rssi))
            except queue.Empty:
                break

        total_rows += flush_buckets(writer, scanner_id, buckets, active_sec=None)
        f.flush()

    print(f"\n  {round_no}/{REPEAT_COUNT}회 완료: {total_rows}행 저장")
    return total_rows


def wait_for_turn():
    """다음 회차 전에 방향을 돌릴 시간을 줍니다. (몸이나 노트북에 가려지는 영향 줄이기)"""
    if TURN_WAIT_SEC <= 0:
        return
    speak("오른쪽으로 90도 돌려 주세요")
    for remain in range(TURN_WAIT_SEC, 0, -1):
        print(f"\r  오른쪽으로 90도 돌려 주세요... {remain:2d}s ", end="", flush=True)
        time.sleep(1)
    print()


def collect_repeated(writer: csv.writer, f, scanner_id: str, x: float, y: float):
    """한 지점에서 REPEAT_COUNT번 연속으로 수집합니다."""
    total_rows = 0
    round_no = 1
    while round_no <= REPEAT_COUNT:
        f.flush()
        position = f.tell()  # 다시 수집할 때 되돌릴 위치
        samples: dict = {}
        rows = collect_point(writer, f, scanner_id, x, y, round_no, samples)
        grade = grade_round(samples)
        if bluetooth_silent(time.time()):
            print("  ★ 블루투스가 꺼져 있는 것 같아요.")
            grade = "C"
        speak(f"{round_no}회차 끝났어요. 등급 {grade}")
        retry = grade == "C" and input("  이 회차를 버리고 다시 수집할까요? (y=다시 / Enter=저장): ").strip().lower() == "y"
        beaconReport.log_round({
            "time": format_timestamp(time.time()), "scanner_id": scanner_id, "x": x, "y": y,
            "round": round_no, "direction_deg": (round_no - 1) * 90 % 360 if TURN_WAIT_SEC > 0 else 0,
            "grade": grade, "kept": "N" if retry else "Y",
        })
        if retry:
            f.seek(position)
            f.truncate()
            continue
        total_rows += rows
        beaconExcel.make_excel(OUT_DIR)  # 회차가 끝날 때마다 통합 엑셀 갱신
        round_no += 1
        if round_no <= REPEAT_COUNT:
            wait_for_turn()
    speak("이 지점 수집이 모두 끝났어요")
    print(f"  ({x}, {y}) 지점 {REPEAT_COUNT}회 수집 완료: 총 {total_rows}행")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    scanner_id = SCANNER_ID
    if PROMPT_SCANNER_ID:
        entered = input(f"스캐너 ID 입력 (기본값: {SCANNER_ID}): ").strip()
        if entered:
            scanner_id = entered

    path = os.path.join(OUT_DIR, f"{scanner_id}_{SESSION}.csv")
    threading.Thread(target=scan_thread, daemon=True).start()
    threading.Thread(target=speech_worker, daemon=True).start()
    visited = beaconReport.visited_points(OUT_DIR)  # 이전에 수집한 좌표도 지도에 표시
    if visited:
        draw_map(visited)

    print(f"스캐너 ID: {scanner_id} | 저장 파일: {path}")
    print("비콘 수신 대기 중(5초)...")
    time.sleep(5)
    if bluetooth_silent(time.time()):
        print(f"★ BLE 신호를 받지 못했어요. 블루투스가 켜져 있는지 확인하고 다시 실행하세요. {scan_error}")
        return
    with seen_lock:
        print("수신된 비콘:", sorted(seen_beacons))

    header = ["timestamp", "scanner_id", "beacon_id", "rssi", "x", "y"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)

        while True:
            s = input("\n좌표 입력 'x y' (종료는 '0 0'): ").strip()
            if not s:
                continue
            try:
                parts = s.replace(",", " ").split()
                if len(parts) != 2:
                    raise ValueError
                x, y = map(float, parts)
            except ValueError:
                print("형식 오류. 예: 4.5 4.9 (종료: 0 0)")
                continue

            if x == 0.0 and y == 0.0:
                print("'0 0' 입력으로 로깅을 종료합니다.")
                break

            input(f"({x}, {y}) 지점에 스캐너를 두고 Enter → {DURATION_SEC}초 x {REPEAT_COUNT}회 연속 로깅 시작")
            collect_repeated(w, f, scanner_id, x, y)
            visited.add((x, y))
            draw_map(visited)

    print(f"저장 완료: {path}")
    beaconReport.make_report(OUT_DIR, open_browser=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logging_active.clear()
        print("\n수집을 종료합니다.")