# seaborn으로 수집 현황과 신호 분포를 그려 plots 폴더에 PNG로 저장한다
# 필요 라이브러리: seaborn (uv pip install seaborn)
import os

import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로 저장

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import beaconExcel
import beaconReport

PLOT_DIR = os.path.join(beaconExcel.ROOT, "plots")


def load(folders: list[str]) -> pd.DataFrame:
    rows, _ = beaconExcel.folder_rows(folders)
    return pd.DataFrame(rows, columns=beaconExcel.COLUMNS + ["source_file"])


def save(fig, name: str):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"저장: {path}")


def plot_counts(df: pd.DataFrame, title: str, name: str):
    """좌표 x 비콘별 표본 수. 어디가 얼마나 모였는지 확인합니다."""
    table = df.pivot_table(index=["x", "y"], columns="beacon_id", values="rssi", aggfunc="count", fill_value=0)
    table.index = [f"({x:g}, {y:g})" for x, y in table.index]
    fig, ax = plt.subplots(figsize=(1.3 * len(table.columns) + 2, 0.5 * len(table) + 2))
    sns.heatmap(table, annot=True, fmt="d", cmap="RdYlGn", vmin=0, vmax=2 * beaconReport.MIN_SAMPLES,
                linewidths=0.5, cbar_kws={"label": "표본 수"}, ax=ax)
    ax.set_title(f"{title}: 좌표·비콘별 표본 수")
    ax.set_xlabel("비콘")
    ax.set_ylabel("좌표 (x, y)")
    save(fig, name)


def plot_rssi_map(df: pd.DataFrame, title: str, name: str):
    """방 배치 그대로 본 비콘별 RSSI 중앙값. (0, 0)은 오른쪽 맨 위."""
    beacons = sorted(df["beacon_id"].unique())
    # 수집하지 않은 칸도 비워서 보여 줘야 실제 거리감이 맞음
    room_x = {float(i) for i in range(int(beaconExcel.ROOM_W) + 1)}
    room_y = {float(i) for i in range(int(beaconExcel.ROOM_H) + 1)}
    xs = sorted(room_x | set(df["x"]), reverse=True)  # x는 가로: 0이 오른쪽
    ys = sorted(room_y | set(df["y"]))                # y는 세로: 0이 위
    cols = min(3, len(beacons))
    rows = -(-len(beacons) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
    low, high = df["rssi"].quantile(0.05), df["rssi"].quantile(0.95)
    for ax, beacon_id in zip(axes.flat, beacons):
        table = (df[df["beacon_id"] == beacon_id]
                 .pivot_table(index="y", columns="x", values="rssi", aggfunc="median")
                 .reindex(index=ys, columns=xs))
        sns.heatmap(table, annot=True, fmt=".0f", cmap="coolwarm", vmin=low, vmax=high,
                    linewidths=0.5, cbar=False, ax=ax)
        ax.set_title(beacon_id)
        ax.set_xticklabels([f"{x:g}" for x in xs])
        ax.set_yticklabels([f"{y:g}" for y in ys], rotation=0)
    for ax in axes.flat[len(beacons):]:
        ax.axis("off")
    fig.suptitle(f"{title}: 좌표별 RSSI 중앙값 (dBm, 붉을수록 셈)")
    fig.tight_layout()
    save(fig, name)


def plot_distribution(df: pd.DataFrame):
    """비콘별 신호 분포를 4비콘 / 6비콘으로 비교합니다."""
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=df, x="beacon_id", y="rssi", hue="dataset", order=sorted(df["beacon_id"].unique()), ax=ax)
    ax.set_title("비콘별 RSSI 분포")
    ax.set_xlabel("비콘")
    ax.set_ylabel("RSSI (dBm)")
    ax.legend(title="")
    save(fig, "rssi_distribution.png")


def main():
    sns.set_theme(style="whitegrid", font="Malgun Gothic", rc={"axes.unicode_minus": False})
    datasets = {
        "6비콘": load(beaconReport.data_dirs("train_data")),
        "4비콘": load([beaconExcel.OLD_DIR]),
    }
    datasets = {label: df for label, df in datasets.items() if not df.empty}
    if not datasets:
        print("그릴 데이터가 없습니다.")
        return

    os.makedirs(PLOT_DIR, exist_ok=True)
    for label, df in datasets.items():
        key = label.replace("비콘", "beacon")
        plot_counts(df, label, f"{key}_counts.png")
        plot_rssi_map(df, label, f"{key}_rssi_map.png")
    # 좌표가 다른 두 데이터라 분포 비교는 참고용
    plot_distribution(pd.concat([df.assign(dataset=label) for label, df in datasets.items()], ignore_index=True))


if __name__ == "__main__":
    main()
