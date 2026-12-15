import asyncio
from bleak import BleakScanner
from bleak.backends.device import BLEDevice
from bleak.backends.scanner import AdvertisementData
import time

# 최근 수신 기록을 저장할 딕셔너리 {MAC주소: 마지막 수신 timestamp}
last_seen = {}
DUPLICATE_INTERVAL = 1.0  # 1초 이내 중복 수신 무시

TARGET_MAJOR = 40011


def callback(device: BLEDevice, advertisement_data: AdvertisementData):
    # Apple Manufacturer Data (0x004C) 확인
    manufacturer_data = advertisement_data.manufacturer_data
    if 0x004C not in manufacturer_data:
        return

    payload = manufacturer_data[0x004C]

    # iBeacon 데이터 구조: Header (0x02, 0x15) + UUID (16B) + Major (2B) + Minor (2B) + TxPower (1B)
    if len(payload) >= 23 and payload[0] == 0x02 and payload[1] == 0x15:
        # Major Number extraction (Big-endian 2-byte integer)
        major = int.from_bytes(payload[18:20], byteorder="big")

        if major == TARGET_MAJOR:
            current_time = time.time()
            mac = device.address

            # 지정한 시간 이내에 이미 수신된 적이 있다면 출력 생략
            if mac in last_seen and (current_time - last_seen[mac]) < DUPLICATE_INTERVAL:
                return

            # RSSI verification
            last_seen[mac] = current_time
            rssi = advertisement_data.rssi
            print(f"MAC : {device.address[12:]} | RSSI: {rssi} dBm")

async def main():
    print(f"iBeacon Major Number {TARGET_MAJOR} 필터링 스캔 중... (Ctrl+C 로 종료)")
    scanner = BleakScanner(detection_callback=callback)
    await scanner.start()

    # 스캔 유지 시간 (초)
    await asyncio.sleep(120)
    await scanner.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n스캔을 종료합니다.")