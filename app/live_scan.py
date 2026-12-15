# 실시간 비콘 수신기: 이 컴퓨터의 블루투스로 iBeacon 광고를 받아 CSV 한 줄씩 덧붙입니다.
# Streamlit 앱의 "위치 탐색기" 화면이 이 파일을 읽어 위치를 계산합니다. (앱과 따로 도는 프로세스라 앱 환경에 bleak이 없어도 됩니다)
# 직접 실행: src/Beacon/.venv/Scripts/python.exe app/live_scan.py --out live_feed.csv [--seconds 600]
# 파일 형식: epoch_seconds,beacon_id,rssi   (예: 1765800000.12,AE:C3,-61)
import argparse
import asyncio
import time
from pathlib import Path

from bleak import BleakScanner

TARGET_MAJOR = 40011
BEACONS = {"AE:C3", "B3:7D", "AE:BB", "B3:6D", "AA:A5", "3C:34"}  # 주소 끝 5글자
KEEP_LINES = 3000  # 파일이 이보다 길어지면 뒤쪽만 남김


async def scan(path: Path, seconds: float):
    end = time.time() + seconds if seconds else None
    path.write_text("epoch,beacon_id,rssi\n", encoding="utf-8")
    out = path.open("a", encoding="utf-8", buffering=1)  # 줄마다 바로 기록
    lines = 0

    def on_advertisement(device, adv):
        nonlocal lines
        data = adv.manufacturer_data.get(0x004C)  # Apple 제조사 데이터 = iBeacon
        if not data or len(data) < 23 or data[0] != 0x02 or data[1] != 0x15:
            return
        if int.from_bytes(data[18:20], "big") != TARGET_MAJOR:
            return
        beacon = device.address[-5:].upper()
        if beacon in BEACONS:
            out.write(f"{time.time():.2f},{beacon},{adv.rssi}\n")
            lines += 1

    async with BleakScanner(detection_callback=on_advertisement, scanning_mode="active"):
        while end is None or time.time() < end:
            await asyncio.sleep(1)
            if lines > KEEP_LINES:  # 오래된 줄 버리기: 닫고 다시 쓰는 대신 앞부분만 잘라 새로 시작
                out.flush()
                kept = path.read_text(encoding="utf-8").splitlines()[-KEEP_LINES // 2:]
                out.close()
                path.write_text("epoch,beacon_id,rssi\n" + "\n".join(kept) + "\n", encoding="utf-8")
                out = path.open("a", encoding="utf-8", buffering=1)
                lines = len(kept)
    out.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("live_feed.csv"))
    parser.add_argument("--seconds", type=float, default=0, help="0이면 멈출 때까지")
    args = parser.parse_args()
    try:
        asyncio.run(scan(args.out, args.seconds))
    except KeyboardInterrupt:
        pass
