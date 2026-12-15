# 모든 CSV를 모아 통합 엑셀 파일 하나를 만든다
# 시트: 현황 / 6비콘 실측·중앙값 / 4비콘 실측·중앙값 / 합성
# 추가 설치 없이 xlsx를 직접 만든다. 원본 CSV는 읽기만 한다
import csv
import glob
import os
import zipfile
from datetime import datetime
from xml.sax.saxutils import escape

import beaconReport

try:
    from beacon.beacon import ROOM_W, ROOM_H
except ImportError:
    from beacon import ROOM_W, ROOM_H

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXCEL_PATH = os.path.join(ROOT, "excel", "beacon_data.xlsx")
SYNTHETIC_6_PATH = os.path.join(ROOT, "synthetic_data", "synthetic_6beacon.csv")
SYNTHETIC_4_PATH = os.path.join(ROOT, "synthetic_data", "synthetic_4beacon.csv")
FILLED_PATH = os.path.join(ROOT, "synthetic_data", "filled_4beacon.csv")
OLD_DIR = os.path.join(ROOT, "train_data_4beacon")  # 4비콘으로 모은 옛 데이터

COLUMNS = ["timestamp", "scanner_id", "beacon_id", "rssi", "x", "y"]
NUMERIC = {"rssi", "x", "y"}
ENOUGH = 40  # 지점·비콘당 표본이 이 이상이면 초록, MIN_SAMPLES 미만이면 빨강

# 셀 모양 번호 (styles.xml의 cellXfs 순서)
DATE, HEADER, RED, YELLOW, GREEN, TITLE = 1, 2, 3, 4, 5, 6


def read_csv(path: str) -> list[list]:
    """CSV 한 개를 읽어 숫자와 시각은 엑셀에서 계산할 수 있는 형태로 바꿉니다."""
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for record in csv.DictReader(f):
            try:
                row = [float(record[c]) if c in NUMERIC else record[c] for c in COLUMNS]
                row[0] = datetime.strptime(row[0], "%Y-%m-%d %H:%M:%S")
            except (KeyError, TypeError, ValueError):
                continue  # 덜 써졌거나 형식이 다른 행은 건너뜀
            rows.append(row)
    return rows


def read_generated(path: str) -> list[list]:
    """합성·추정 CSV. 마지막 열 basis는 값이 어디서 나왔는지 나타냅니다."""
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        basis = [record.get("basis", "") for record in csv.DictReader(f)]
    # 6비콘 데이터로 추정한 행은 노란색으로 칠해 실측과 구분
    return [
        [v if isinstance(v, datetime) else (v, YELLOW) for v in row + [b]] if b == "6비콘추정" else row + [b]
        for row, b in zip(read_csv(path), basis)
    ]


def folder_rows(folders: list[str]) -> tuple[list[list], list[str]]:
    """폴더들의 모든 CSV 행과, 한 행도 못 읽은 파일 이름. 행 마지막 열은 파일 이름."""
    rows, unreadable = [], []
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(glob.escape(folder), "*.csv"))):
            try:
                found = read_csv(path)
            except (csv.Error, UnicodeError):
                found = []
            if not found and os.path.getsize(path) > 100:
                unreadable.append(os.path.basename(path))
            rows += [row + [os.path.basename(path)] for row in found]
    return sorted(rows, key=lambda r: r[0]), unreadable


def medians(rows: list[list]) -> dict:
    """{(x, y, beacon_id): (중앙값, 표본 수)}"""
    return beaconReport.median_table([(r[4], r[5], r[2], r[3]) for r in rows])


def level(count: int) -> int:
    return RED if count < beaconReport.MIN_SAMPLES else YELLOW if count < ENOUGH else GREEN


def status_block(title: str, rows: list[list]) -> list[list]:
    """한 데이터 묶음의 현황: 좌표별 표본 수 표와 방 지도."""
    table = medians(rows)
    points = sorted({(x, y) for x, y, _ in table})
    beacons = sorted({b for _, _, b in table})
    files = len({r[6] for r in rows})
    out = [[(f"{title}  |  파일 {files}개 · {len(rows)}행 · 좌표 {len(points)}곳", TITLE)]]
    if not points:
        return out + [["아직 데이터가 없습니다."], []]

    out.append([(h, HEADER) for h in ["x", "y", *beacons, "합계", "상태"]])
    weakest = {}
    for x, y in points:
        counts = [table.get((x, y, b), (0, 0))[1] for b in beacons]
        short = sum(c < beaconReport.MIN_SAMPLES for c in counts)
        weakest[(x, y)] = min(counts)
        status = (f"부족 {short}개", RED) if short else ("수집 완료", level(min(counts)))
        out.append([x, y, *[(c, level(c)) for c in counts], sum(counts), status])

    # 방 지도: (0, 0)이 오른쪽 맨 위
    xs = sorted({float(i) for i in range(int(ROOM_W) + 1)} | {x for x, _ in points}, reverse=True)
    ys = sorted({float(i) for i in range(int(ROOM_H) + 1)} | {y for _, y in points})
    out += [[], ["방 지도 (숫자 = 표본 합계, 빈칸 = 미수집, 오른쪽 위가 0,0)"]]
    out.append([("y ＼ x", HEADER), *[(x, HEADER) for x in xs]])
    for y in ys:
        line = [(y, HEADER)]
        for x in xs:
            if (x, y) in weakest:
                total = sum(table.get((x, y, b), (0, 0))[1] for b in beacons)
                line.append((total, level(weakest[(x, y)])))
            else:
                line.append("")
        out.append(line)
    return out + [[], []]


def cell(value) -> str:
    style = 0
    if isinstance(value, tuple):
        value, style = value
    if isinstance(value, datetime):
        serial = (value - datetime(1899, 12, 30)).total_seconds() / 86400  # 엑셀 날짜 값
        return f'<c s="{DATE}"><v>{serial:.8f}</v></c>'
    if isinstance(value, (int, float)):
        return f'<c s="{style}"><v>{value:g}</v></c>'
    return f'<c s="{style}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'


def sheet_xml(header: list[str] | None, rows: list[list]) -> str:
    """header가 있으면 첫 줄 고정과 필터가 있는 데이터 시트, 없으면 자유 배치 시트."""
    if header:
        widths = [34 if n == "source_file" else 21 if n == "timestamp" else 13 for n in header]
        rows = [[(h, HEADER) for h in header], *rows]
    else:
        widths = [9] * 2 + [11] * 9
    cols = "".join(f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>' for i, w in enumerate(widths, 1))
    body = "".join("<row>" + "".join(map(cell, row)) + "</row>" for row in rows)
    view = pane = filtering = ""
    if header:
        pane = '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        filtering = f'<autoFilter ref="A1:{chr(ord("A") + len(header) - 1)}{len(rows)}"/>'
    view = f'<sheetViews><sheetView workbookViewId="0">{pane}</sheetView></sheetViews>'
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{view}<cols>{cols}</cols><sheetData>{body}</sheetData>{filtering}</worksheet>"
    )


def styles_xml() -> str:
    def fill(color):
        return f'<fill><patternFill patternType="solid"><fgColor rgb="FF{color}"/></patternFill></fill>'

    xfs = ['<xf/>', '<xf numFmtId="164" applyNumberFormat="1"/>']
    xfs += [f'<xf fontId="{font}" fillId="{fid}" applyFont="1" applyFill="1"/>'
            for font, fid in ((1, 2), (0, 3), (0, 4), (0, 5), (2, 0))]
    return (
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<numFmts count="1"><numFmt numFmtId="164" formatCode="yyyy-mm-dd hh:mm:ss"/></numFmts>'
        '<fonts count="3"><font><sz val="11"/><name val="맑은 고딕"/></font>'
        '<font><b/><sz val="11"/><name val="맑은 고딕"/></font>'
        '<font><b/><sz val="14"/><name val="맑은 고딕"/></font></fonts>'
        '<fills count="6"><fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        + fill("D9E1F2") + fill("FFC7CE") + fill("FFEB9C") + fill("C6EFCE")
        + '</fills><borders count="1"><border/></borders>'
        '<cellStyleXfs count="1"><xf/></cellStyleXfs>'
        f'<cellXfs count="{len(xfs)}">{"".join(xfs)}</cellXfs></styleSheet>'
    )


def write_xlsx(path: str, sheets: list[tuple[str, list[str] | None, list[list]]]):
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package = "http://schemas.openxmlformats.org/package/2006"
    kind = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    numbers = range(1, len(sheets) + 1)

    parts = {
        "[Content_Types].xml": f'<Types xmlns="{package}/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f'<Override PartName="/xl/workbook.xml" ContentType="{kind}.sheet.main+xml"/>'
        f'<Override PartName="/xl/styles.xml" ContentType="{kind}.styles+xml"/>'
        + "".join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="{kind}.worksheet+xml"/>' for i in numbers)
        + "</Types>",
        "_rels/.rels": f'<Relationships xmlns="{package}/relationships">'
        f'<Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        "xl/workbook.xml": f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
        + "".join(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>' for i, (name, _, _) in enumerate(sheets, 1))
        + "</sheets></workbook>",
        "xl/_rels/workbook.xml.rels": f'<Relationships xmlns="{package}/relationships">'
        + "".join(f'<Relationship Id="rId{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in numbers)
        + f'<Relationship Id="rId{len(sheets) + 1}" Type="{rel}/styles" Target="styles.xml"/></Relationships>',
        "xl/styles.xml": styles_xml(),
    }
    for i, (_, header, rows) in enumerate(sheets, 1):
        parts[f"xl/worksheets/sheet{i}.xml"] = sheet_xml(header, rows)

    # 임시 파일에 다 쓴 뒤 바꿔치기해서, 중간에 끊겨도 기존 엑셀이 깨지지 않게 함
    temp = path + ".tmp"
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in parts.items():
            z.writestr(name, content)
    try:
        os.replace(temp, path)
    except OSError:  # 대상 파일이 열려 있으면 임시 파일을 남기지 않음
        os.remove(temp)
        raise


def make_excel(out_dir: str = "train_data") -> str | None:
    """통합 엑셀을 새로 만듭니다. 실패해도 CSV는 그대로이고 수집은 계속됩니다."""
    try:
        six, bad_six = folder_rows(beaconReport.data_dirs(out_dir))
        four, bad_four = folder_rows([OLD_DIR])
        synthetic6 = read_generated(SYNTHETIC_6_PATH)
        synthetic4 = read_generated(SYNTHETIC_4_PATH)
        filled = read_generated(FILLED_PATH)

        status = [[(f"수집 현황  (마지막 갱신 {datetime.now():%Y-%m-%d %H:%M:%S})", TITLE)],
                  [("부족", RED), ("보통", YELLOW), ("충분", GREEN),
                   f"비콘당 표본 {beaconReport.MIN_SAMPLES}개 미만 / {ENOUGH}개 미만 / 이상"], []]
        status += [[(f"읽지 못한 파일: {name}", RED)] for name in bad_six + bad_four]
        status += status_block("6비콘", six) + status_block("4비콘", four)
        status.append([f"합성 6비콘 {len(synthetic6)}행 · 합성 4비콘 {len(synthetic4)}행 · "
                       f"4비콘 채움 {len(filled)}행 (실측 현황에는 포함하지 않음)"])

        def median_rows(rows):
            return [[x, y, b, value, count] for (x, y, b), (value, count) in sorted(medians(rows).items())]

        median_header = ["x", "y", "beacon_id", "rssi_median", "samples"]
        sheets = [
            ("현황", None, status),
            ("6비콘_실측", COLUMNS + ["source_file"], six),
            ("6비콘_중앙값", median_header, median_rows(six)),
            ("4비콘_실측", COLUMNS + ["source_file"], four),
            ("4비콘_중앙값", median_header, median_rows(four)),
            ("합성_6비콘", COLUMNS + ["basis"], synthetic6),
            ("합성_4비콘", COLUMNS + ["basis"], synthetic4),
            ("4비콘_채움", COLUMNS + ["basis"], filled),
        ]
        os.makedirs(os.path.dirname(EXCEL_PATH), exist_ok=True)
        write_xlsx(EXCEL_PATH, sheets)
    except PermissionError:
        print("\n  통합 엑셀이 열려 있어 갱신하지 못했어요. 닫으면 다음 갱신 때 모두 반영됩니다.")
        return None
    except (OSError, csv.Error, UnicodeError) as e:
        print(f"\n  통합 엑셀 저장 실패: {e}")
        return None
    print(f"  통합 엑셀 갱신: 6비콘 {len(six)}행, 4비콘 {len(four)}행, 합성 {len(synthetic6) + len(synthetic4)}행")
    return EXCEL_PATH


if __name__ == "__main__":
    make_excel()
