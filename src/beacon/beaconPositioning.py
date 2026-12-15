# 삼변측량 (trilateration) 기반 iBeacon 위치 추정과 시각화
import asyncio
import threading
import time
from collections import defaultdict, deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from scipy.optimize import least_squares
from bleak import BleakScanner
from bleak.backends.device import BLEDevice
from bleak.backends.scanner import AdvertisementData

try:
    from beacon.beacon import TARGET_MAJOR, BEACONS, ROOM_W, ROOM_H
except ImportError:
    from beacon import TARGET_MAJOR, BEACONS, ROOM_W, ROOM_H

DEFAULT_N = 2.5
DEFAULT_TX_POWER = -65
USE_BEACON_TXPOWER = True     # p1m 미지정 비콘에만 패킷 TxPower 사용

DUPLICATE_INTERVAL = 1.0
SMOOTH_N = 5
STALE_SEC = 5.0
MIN_BEACONS = 3
TRAIL_LEN = 50
WINDOW_SEC = 60
SCAN_SECONDS = 3600
DIST_YMAX = 7.0               # 거리 그래프 y 상한(m)

# ================= 공유 데이터 =================
lock = threading.Lock()
last_seen = {}
t0 = time.time()
recent = defaultdict(lambda: deque(maxlen=SMOOTH_N))
latest_dist = {}
t_hist = defaultdict(lambda: deque(maxlen=3000))
d_hist = defaultdict(lambda: deque(maxlen=3000))
unknown_labels = set()


def beacon_pos(lb):
    return (BEACONS[lb]["x"], BEACONS[lb]["y"])


def rssi_to_distance(rssi, p1m, n):
    return 10 ** ((p1m - rssi) / (10 * n))


def callback(device: BLEDevice, adv: AdvertisementData):
    md = adv.manufacturer_data
    if 0x004C not in md:
        return
    payload = md[0x004C]
    if not (len(payload) >= 23 and payload[0] == 0x02 and payload[1] == 0x15):
        return
    if int.from_bytes(payload[18:20], "big") != TARGET_MAJOR:
        return

    now = time.time()
    mac = device.address
    if mac in last_seen and now - last_seen[mac] < DUPLICATE_INTERVAL:
        return
    last_seen[mac] = now

    label = mac[-5:].upper()
    rssi = adv.rssi

    with lock:
        if label not in BEACONS:
            if label not in unknown_labels:
                unknown_labels.add(label)
                print(f"[알림] 설정에 없는 비콘: {label} (BEACONS에 추가하세요)")
            return

        cfg = BEACONS[label]
        n = cfg.get("n", DEFAULT_N)
        if "p1m" in cfg:
            p1m = cfg["p1m"]
        else:
            p1m = DEFAULT_TX_POWER
            if USE_BEACON_TXPOWER:
                pkt = int.from_bytes(payload[22:23], "big", signed=True)
                if -100 < pkt < 0:
                    p1m = pkt

        recent[label].append(rssi)
        avg = sum(recent[label]) / len(recent[label])
        d = rssi_to_distance(avg, p1m, n)
        latest_dist[label] = (now, d)
        t_hist[label].append(now - t0)
        d_hist[label].append(d)
    print(f"{label} | RSSI {rssi} dBm | n={n} P1m={p1m} | 거리≈{d:.2f} m")


def scan_thread():
    async def run():
        scanner = BleakScanner(detection_callback=callback)
        await scanner.start()
        await asyncio.sleep(SCAN_SECONDS)
        await scanner.stop()
    asyncio.run(run())


def estimate_position():
    now = time.time()
    with lock:
        items = [(lb, beacon_pos(lb), d) for lb, (ts, d) in latest_dist.items()
                 if now - ts <= STALE_SEC]
    if len(items) < MIN_BEACONS:
        return None

    labels = [i[0] for i in items]
    P = np.array([i[1] for i in items], dtype=float)
    d = np.maximum(np.array([i[2] for i in items], dtype=float), 0.1)
    w = 1.0 / d ** 2
    w /= w.sum()

    x0 = (P * w[:, None]).sum(axis=0)

    def resid(p):
        return np.sqrt(((P - p) ** 2).sum(axis=1)) - d

    sol = least_squares(lambda p: np.sqrt(w) * resid(p), x0)
    x, y = sol.x
    x = float(np.clip(x, 0, ROOM_W))
    y = float(np.clip(y, 0, ROOM_H))
    return x, y, labels, dict(zip(labels, d))


def main():
    print(f"iBeacon Major {TARGET_MAJOR} 스캔 중... (그래프 창을 닫으면 종료)")
    threading.Thread(target=scan_thread, daemon=True).start()

    plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (axm, axd) = plt.subplots(1, 2, figsize=(14, 6),
                                   gridspec_kw={"width_ratios": [1.2, 1]})

    margin = 1.0
    axm.set_xlim(-margin, ROOM_W + margin)
    axm.set_ylim(-margin, ROOM_H + margin)
    axm.set_aspect("equal")
    axm.set_xlabel("X (m)"); axm.set_ylabel("Y (m)")
    axm.set_title("스캐너 위치 추정")
    axm.grid(True, alpha=0.3)
    axm.plot([0, ROOM_W, ROOM_W, 0, 0], [0, 0, ROOM_H, ROOM_H, 0], "k-", lw=2)

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    bcolor = {lb: colors[i % len(colors)] for i, lb in enumerate(BEACONS)}
    for lb in BEACONS:
        bx, by = beacon_pos(lb)
        axm.plot(bx, by, "^", ms=12, color=bcolor[lb])
        axm.annotate(lb, (bx, by), textcoords="offset points", xytext=(6, 6), fontsize=9)

    circles = {lb: Circle(beacon_pos(lb), 0, fill=False, ls="--", color=bcolor[lb], alpha=0.6)
               for lb in BEACONS}
    for c in circles.values():
        c.set_visible(False)
        axm.add_patch(c)

    pos_dot, = axm.plot([], [], "o", ms=14, color="red", label="추정 위치")
    trail_line, = axm.plot([], [], "-", color="red", alpha=0.4, lw=1.5)
    txt = axm.text(0.02, 0.97, "", transform=axm.transAxes, va="top", fontsize=10,
                   bbox=dict(facecolor="white", alpha=0.7))
    axm.legend(loc="lower right")

    axd.set_xlabel("경과 시간 (s)"); axd.set_ylabel("추정 거리 (m)")
    axd.set_title("비콘별 거리")
    axd.grid(True)
    dlines = {lb: axd.plot([], [], marker=".", color=bcolor[lb], label=lb)[0] for lb in BEACONS}
    axd.legend(loc="upper left", fontsize=8)

    trail = deque(maxlen=TRAIL_LEN)

    def update(_):
        res = estimate_position()
        now = time.time()
        with lock:
            for lb, (ts, d) in latest_dist.items():
                c = circles[lb]
                c.set_radius(d)
                c.set_visible(now - ts <= STALE_SEC)
            for lb in BEACONS:
                if t_hist[lb]:
                    dlines[lb].set_data(list(t_hist[lb]), list(d_hist[lb]))
            all_t = [t[-1] for t in t_hist.values() if t]
            if all_t:
                latest = max(all_t)
                axd.set_xlim(max(0, latest - WINDOW_SEC), max(WINDOW_SEC, latest) + 1)
        axd.set_ylim(0, DIST_YMAX)

        if res:
            x, y, used, dd = res
            trail.append((x, y))
            pos_dot.set_data([x], [y])
            tx, ty = zip(*trail)
            trail_line.set_data(tx, ty)
            txt.set_text(f"위치: ({x:.2f}, {y:.2f}) m\n사용 비콘: {len(used)}개")
        else:
            txt.set_text(f"신호 대기 중 (비콘 {MIN_BEACONS}개 이상 필요)")
        return []

    ani = FuncAnimation(fig, update, interval=500, cache_frame_data=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n스캔을 종료합니다.")
