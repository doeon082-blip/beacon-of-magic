# rssi 값과 추정 거리 실시간 시각화
import asyncio
import threading
import time
from collections import defaultdict, deque

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from bleak import BleakScanner
from bleak.backends.device import BLEDevice
from bleak.backends.scanner import AdvertisementData

# ---------------- 설정 ----------------
TARGET_MAJOR = 40011
DUPLICATE_INTERVAL = 1.0      # 같은 비콘 1초 이내 중복 수신 무시
WINDOW_SEC = 60               # 그래프에 보여줄 시간 범위(초)
SMOOTH_N = 5                  # 이동평균 샘플 수 (거리 계산용)
PATH_LOSS_N = 2.5             # 경로손실 지수 n (실내 2~4, 환경에 맞춰 보정)
USE_BEACON_TXPOWER = True     # 패킷의 TxPower(1m 기준 RSSI) 사용 여부
DEFAULT_TX_POWER = -50       # 패킷값 미사용/없을 때 1m 기준 RSSI
SCAN_SECONDS = 3600           # 스캔 유지 시간

# ---------------- 공유 데이터 ----------------
lock = threading.Lock()
last_seen = {}
t0 = time.time()
times = defaultdict(lambda: deque(maxlen=5000))
rssis = defaultdict(lambda: deque(maxlen=5000))
dists = defaultdict(lambda: deque(maxlen=5000))
recent = defaultdict(lambda: deque(maxlen=SMOOTH_N))
tx_power = {}


def rssi_to_distance(rssi, p1m, n=PATH_LOSS_N):
    """Log-distance path loss: d = 10^((P1m - RSSI) / (10 n))"""
    return 10 ** ((p1m - rssi) / (10 * n))


def callback(device: BLEDevice, adv: AdvertisementData):
    md = adv.manufacturer_data
    if 0x004C not in md:
        return
    payload = md[0x004C]
    if not (len(payload) >= 23 and payload[0] == 0x02 and payload[1] == 0x15):
        return
    major = int.from_bytes(payload[18:20], "big")
    if major != TARGET_MAJOR:
        return

    now = time.time()
    mac = device.address
    if mac in last_seen and now - last_seen[mac] < DUPLICATE_INTERVAL:
        return
    last_seen[mac] = now

    rssi = adv.rssi
    # TxPower: signed int8 (마지막 바이트)
    p1m = int.from_bytes(payload[22:23], "big", signed=True)
    if not USE_BEACON_TXPOWER or not (-100 < p1m < 0):
        p1m = DEFAULT_TX_POWER

    label = mac[-5:]  # 구분용 라벨 (MAC 끝 2바이트)

    if label == "3C:34" : p1m = -50
    elif label == "AE:C3" : p1m = -45
    elif label == "B3:7D" : p1m = -45

    with lock:
        tx_power[label] = p1m
        recent[label].append(rssi)
        avg = sum(recent[label]) / len(recent[label])
        times[label].append(now - t0)
        rssis[label].append(rssi)
        dists[label].append(rssi_to_distance(avg, p1m))

    print(f"MAC : {label} | RSSI: {rssi} dBm | 거리≈{dists[label][-1]:.2f} m")


def scan_thread():
    async def run():
        scanner = BleakScanner(detection_callback=callback)
        await scanner.start()
        await asyncio.sleep(SCAN_SECONDS)
        await scanner.stop()
    asyncio.run(run())


def main():
    print(f"iBeacon Major {TARGET_MAJOR} 스캔 중... (그래프 창을 닫으면 종료)")
    threading.Thread(target=scan_thread, daemon=True).start()

    plt.rcParams["font.family"] = ["Malgun Gothic", "Malgun Gothic", "NanumGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    ax1.set_ylabel("RSSI (dBm)")
    ax2.set_ylabel("추정 거리 (m)")
    ax2.set_xlabel("경과 시간 (s)")
    ax1.set_title(f"Major {TARGET_MAJOR} 비콘 실시간 신호")
    ax1.grid(True); ax2.grid(True)

    lines1, lines2 = {}, {}

    def update(_):
        with lock:
            for label in list(times.keys()):
                if label not in lines1:
                    l1, = ax1.plot([], [], marker=".", label=label)
                    l2, = ax2.plot([], [], marker=".", color=l1.get_color(), label=label)
                    lines1[label], lines2[label] = l1, l2
                    ax1.legend(loc="upper left", ncol=4, fontsize=8)
                x = list(times[label])
                lines1[label].set_data(x, list(rssis[label]))
                lines2[label].set_data(x, list(dists[label]))
            if times:
                latest = max(d[-1] for d in times.values() if d)
                ax1.set_xlim(max(0, latest - WINDOW_SEC), max(WINDOW_SEC, latest) + 1)
        ax1.relim(); ax1.autoscale_view(scalex=False)
        ax2.relim(); ax2.autoscale_view(scalex=False)
        ax1.set_ylim(-120,-40)
        ax2.set_ylim(0,5)
        return list(lines1.values()) + list(lines2.values())

    ani = FuncAnimation(fig, update, interval=500, cache_frame_data=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n스캔을 종료합니다.")
