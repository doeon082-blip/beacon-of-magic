# [1번 모델] 여러 방식의 모델을 '하나씩 따로' 전체 데이터로 학습해 output/zoo/<데이터>/<모드>/<id>/ 에 저장합니다.
# 모델끼리, 그리고 내 데이터로 학습한 것과 통합 데이터로 학습한 것끼리 가중치도 파일도 공유하지 않습니다.
# 시험 결과(좌표 교차 검증)는 model_zoo.py가 만든 표에서 가져와 meta.json에 적습니다.
# 사용: python train_zoo.py                          내 데이터로 모든 모드(정확·균형·빠름) x 모든 모델
#       python train_zoo.py combined                 통합 데이터로 (통합 원본 all_data가 있어야 함)
#       python train_zoo.py balanced gru knn         모드와 모델을 골라서 (모드: preprocess.MODES, 모델 id: zoo.py의 SPECS)
import csv
import statistics
import sys
import time

import numpy as np

import kfold
import model_zoo
import preprocess as pre
import zoo
from zoo import SPECS

NETS = {"dnn_64_32": None, "dnn_128_64_32": (128, 64, 32)}


def cv_scores(mode: str, data: str = "mine") -> dict[str, dict]:
    """model_compare(_combined)(_모드).csv에서 모델 이름별 시험 결과."""
    path = pre.OUTPUT / f"model_compare{model_zoo.result_suffix(mode, data)}.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig") as f:
        return {row["model"]: {k: float(v) for k, v in row.items() if k not in ("model", "family")} for row in csv.DictReader(f)}


def measure_latency(model_id: str, mode: str, one: zoo.Inputs, data: str = "mine") -> dict:
    """저장한 모델을 다시 불러 (불러오는 시간, 묶음 1개를 예측하는 데 걸리는 시간)을 잽니다. 이 컴퓨터(CPU) 기준."""
    start = time.perf_counter()
    loaded = zoo.Loaded(model_id, mode, data)
    load_s = time.perf_counter() - start
    loaded.predict(one)  # 처음 한 번은 준비 때문에 느려서 뺌
    times = []
    for _ in range(30):
        start = time.perf_counter()
        zoo.served(loaded.predict(one), one)
        times.append((time.perf_counter() - start) * 1000)
    return {"load_s": round(load_s, 2), "latency_ms": round(statistics.median(times), 2)}


def training_arrays(mode: str, data: str):
    """(평탄화 특징, 시간 순서 특징, 좌표, 함께 쓴 다른 수집자 수, 데이터 이름). 통합 데이터는 직선 보정을 한 뒤 좌표마다 묶음 수를 제한합니다."""
    if data == "combined":
        import combined
        smooth, seq, coords, collectors = combined.zoo_training_set(mode)
        return smooth, seq, coords, collectors, "통합 데이터 (내 기기와 다른 수집자, 직선 보정)"
    smooth, seq, coords = model_zoo.load(mode)
    return smooth, seq, coords, 0, "내 데이터만"


def main(mode: str, ids: list[str], data: str = "mine"):
    smooth, seq, coords, collectors, label = training_arrays(mode, data)
    images = zoo.grid_images(smooth)
    picked = pre.balance(np.arange(len(smooth), dtype=np.float32).reshape(-1, 1), coords)[0][:, 0].astype(int)  # 구역별 표본 수를 맞춤
    x, y = smooth[picked], coords[picked]
    pos = x[:, 12:14]
    scores = cv_scores(mode, data)
    base = {"data": label, "data_kind": data, "collectors": collectors, "points": int(len(np.unique(coords, axis=0))),
            "windows": int(len(smooth)), "train_samples": int(len(picked))}

    for model_id in ids:
        spec = SPECS[model_id]
        meta = {**base, "cv": scores.get(spec.name)}
        if spec.kind == "dnn":
            members = [kfold.train(x, y, seed, NETS[model_id]) for seed in kfold.SEEDS]
            meta["settings"] = {"seeds": len(members), "epochs": kfold.EPOCHS, "lr": kfold.LR, "weight_decay": kfold.WEIGHT_DECAY, "noise": kfold.NOISE}
            zoo.save_net(model_id, members, meta, mode, data)
        elif spec.kind in ("seq", "grid"):
            inputs = seq[picked] if spec.kind == "seq" else images[picked]
            members = [model_zoo.train_net(lambda: zoo.make_net(model_id), inputs, pos, y, seed) for seed in kfold.SEEDS]
            meta["settings"] = {"seeds": len(members), "epochs": kfold.EPOCHS, "lr": kfold.LR, "weight_decay": kfold.WEIGHT_DECAY, "noise": kfold.NOISE}
            zoo.save_net(model_id, members, meta, mode, data)
        else:
            meta["settings"] = {"model": repr(zoo.build_estimator(model_id)).replace("\n", " ")}
            zoo.save_sklearn(model_id, x, y, meta, mode, data)
        meta.update(measure_latency(model_id, mode, zoo.Inputs(smooth[:1], seq[:1], images[:1], [("", 0)]), data))
        zoo.write_meta(model_id, meta, mode, data)
        score = (meta["cv"] or {}).get("error_m")
        print(f"[{data}/{mode}] {spec.name:34s} 저장: {zoo.model_dir(model_id, mode, data)}" + (f"  (좌표 교차 검증 오차 {score:.3f}m)" if score else "")
              + f"  계산 {meta['latency_ms']}ms, 불러오기 {meta['load_s']}s", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    unknown = [w for w in args if w not in SPECS and w not in pre.MODES and w not in zoo.DATA]
    if unknown:
        raise SystemExit(f"모르는 이름: {unknown}\n데이터: {list(zoo.DATA)}\n모드: {list(pre.MODES)}\n모델 id: {list(SPECS)}")
    for source in [w for w in args if w in zoo.DATA] or ["mine"]:
        for chosen in [w for w in args if w in pre.MODES] or list(pre.MODES):
            main(chosen, [w for w in args if w in SPECS] or list(SPECS), source)
