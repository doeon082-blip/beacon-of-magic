# 수집한 CSV를 모아 중앙값 표와 좌표별 신호 히트맵(HTML)을 만든다
import csv
import glob
import os
import statistics
import webbrowser
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "report"))
MIN_SAMPLES = 20  # 지점·비콘당 표본이 이보다 적으면 다시 수집 추천


def data_dirs(out_dir: str) -> list[str]:
    """실행 위치의 수집 폴더, 이 파일 옆 폴더, 프로젝트 최상위 폴더를 중복 없이 돌려줍니다."""
    candidates = [
        out_dir,
        os.path.join(HERE, "train_data"),
        os.path.join(HERE, "..", "..", "train_data"),
    ]
    return list(dict.fromkeys(os.path.realpath(d) for d in candidates))


def load_rows(out_dir: str = "train_data") -> list[tuple[float, float, str, float]]:
    """모든 수집 CSV에서 (x, y, beacon_id, rssi)를 읽습니다. 원본은 바꾸지 않습니다."""
    rows = []
    for folder in data_dirs(out_dir):
        for path in glob.glob(os.path.join(glob.escape(folder), "*.csv")):
            with open(path, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    try:
                        rows.append((float(row["x"]), float(row["y"]), row["beacon_id"], float(row["rssi"])))
                    except (KeyError, TypeError, ValueError):
                        continue  # 형식이 다르거나 덜 써진 행은 건너뜀
    return rows


def visited_points(out_dir: str = "train_data") -> set[tuple[float, float]]:
    """지금까지 데이터를 수집한 좌표 목록."""
    return {(x, y) for x, y, _, _ in load_rows(out_dir)}


def median_table(rows) -> dict:
    """{(x, y, beacon_id): (중앙값, 표본 수)}"""
    groups: dict = {}
    for x, y, beacon_id, rssi in rows:
        groups.setdefault((x, y, beacon_id), []).append(rssi)
    return {k: (statistics.median(v), len(v)) for k, v in groups.items()}


def weak_points(table: dict) -> list[tuple[float, float, str, int]]:
    """표본이 부족한 (x, y, beacon_id, 표본 수) 목록. 적은 순서대로 정렬합니다."""
    beacons = sorted({b for _, _, b in table})
    points = sorted({(x, y) for x, y, _ in table})
    weak = []
    for x, y in points:
        for beacon_id in beacons:
            count = table.get((x, y, beacon_id), (0, 0))[1]
            if count < MIN_SAMPLES:
                weak.append((x, y, beacon_id, count))
    return sorted(weak, key=lambda w: w[3])


def log_round(row: dict):
    """회차별 등급과 방향을 report/session_log.csv에 덧붙입니다."""
    os.makedirs(REPORT_DIR, exist_ok=True)
    path = os.path.join(REPORT_DIR, "session_log.csv")
    is_new = not os.path.exists(path)
    try:
        with open(path, "a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if is_new:
                w.writeheader()
            w.writerow(row)
    except OSError as e:
        print(f"  (기록 파일 저장 실패: {e})")  # 엑셀로 열어 둔 경우 등. 수집은 계속


def heatmap_html(table: dict) -> str:
    xs = sorted({x for x, _, _ in table}, reverse=True)  # (0, 0)이 오른쪽 맨 위
    ys = sorted({y for _, y, _ in table})
    parts = [
        "<!doctype html><meta charset='utf-8'><title>비콘 신호 히트맵</title>",
        "<style>body{font-family:'Malgun Gothic',sans-serif;background:#fff;color:#111}",
        "table{border-collapse:collapse;margin-bottom:24px}",
        "td,th{border:1px solid #ccc;width:72px;height:48px;text-align:center}</style>",
        "<h1>좌표별 RSSI 중앙값 (dBm)</h1><p>붉을수록 신호가 셉니다. 괄호는 표본 수입니다.</p>",
    ]
    for beacon_id in sorted({b for _, _, b in table}):
        parts.append(f"<h2>{escape(beacon_id)}</h2><table>")
        for y in ys:
            parts.append(f"<tr><th>y={y:g}</th>")
            for x in xs:
                if (x, y, beacon_id) not in table:
                    parts.append("<td>-</td>")
                    continue
                value, count = table[(x, y, beacon_id)]
                strength = (min(-40.0, max(-75.0, value)) + 75.0) / 35.0  # 0(약함) ~ 1(강함)
                hue = int(220 * (1 - strength))
                parts.append(f"<td style='background:hsl({hue},80%,75%)'>{value:g}<br><small>({count})</small></td>")
            parts.append("</tr>")
        parts.append("<tr><th></th>" + "".join(f"<th>x={x:g}</th>" for x in xs) + "</tr></table>")
    return "".join(parts)


def make_report(out_dir: str = "train_data", open_browser: bool = False) -> str | None:
    """report 폴더에 median.csv와 heatmap.html을 만들고 HTML 경로를 돌려줍니다."""
    table = median_table(load_rows(out_dir))
    if not table:
        print("리포트를 만들 데이터가 없습니다.")
        return None

    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "median.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "beacon_id", "rssi_median", "samples"])
        for (x, y, beacon_id), (value, count) in sorted(table.items()):
            w.writerow([x, y, beacon_id, value, count])

    path = os.path.abspath(os.path.join(REPORT_DIR, "heatmap.html"))
    with open(path, "w", encoding="utf-8") as f:
        f.write(heatmap_html(table))
    print(f"리포트 저장: {path}")
    weak = weak_points(table)
    if weak:
        print(f"다시 수집하면 좋은 곳 (표본 {MIN_SAMPLES}개 미만):")
        for x, y, beacon_id, count in weak[:10]:
            print(f"  ({x:g}, {y:g}) {beacon_id}: {count}개")
    if open_browser:
        webbrowser.open(f"file:///{path}")
    return path


if __name__ == "__main__":
    make_report(open_browser=True)
