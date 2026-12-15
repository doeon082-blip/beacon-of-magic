# active / passive 스캔 중 어느 쪽이 비콘을 더 자주 잡는지 같은 자리에서 비교한다
import asyncio
import queue

from bleak import BleakScanner

import BeaconCollect as collect

SECONDS = 60  # 방식마다 측정하는 시간(초)


async def measure(mode: str) -> dict[str, int]:
    """비콘별로 신호가 잡힌 '초'의 개수를 돌려줍니다."""
    while not collect.log_queue.empty():
        collect.log_queue.get_nowait()

    seconds: dict[str, set[str]] = {}
    async with BleakScanner(detection_callback=collect.callback, scanning_mode=mode):
        collect.logging_active.set()
        try:
            await asyncio.sleep(SECONDS)
        finally:
            collect.logging_active.clear()

    while True:
        try:
            ts_str, beacon_id, *_ = collect.log_queue.get_nowait()
        except queue.Empty:
            break
        seconds.setdefault(beacon_id, set()).add(ts_str)
    return {beacon_id: len(v) for beacon_id, v in seconds.items()}


async def main():
    print(f"스캐너와 비콘을 움직이지 마세요. 총 {SECONDS * 2}초 걸립니다.")
    totals = {}
    for mode in ("active", "passive"):
        print(f"\n{mode} 방식 측정 중...")
        result = await measure(mode)
        for beacon_id in collect.BEACON_LABELS or sorted(result):
            print(f"  {beacon_id}: 수신율 {result.get(beacon_id, 0) / SECONDS:.0%}")
        totals[mode] = sum(result.values())

    if not any(totals.values()):
        print("\n비콘이 하나도 안 잡혔습니다. 전원과 블루투스를 확인하세요.")
        return
    best = max(totals, key=totals.get)
    print(f"\n더 많이 잡은 방식: {best} ({totals})")
    print(f'BeaconCollect.py의 SCANNING_MODE = "{best}" 로 설정하세요.')


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n비교를 중단합니다.")
