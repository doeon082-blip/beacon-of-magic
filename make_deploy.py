# 서버에 올릴 파일만 deploy 폴더에 모읍니다. 올리지는 않습니다.
#   python make_deploy.py               수집자 이름과 파일 이름을 가림 (기본)
#   python make_deploy.py --keep-names  이름 그대로
import csv
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPLOY = HERE / "deploy"
THEME = HERE / ".streamlit" / "config.toml"
OUT = "model1_simple_dnn/output"
FILES = {  # 원본 -> 배포 폴더 안의 위치
    **{name: name for name in (
        "datatools.py", "src/beacon/beacon.py",
        "model1_simple_dnn/preprocess.py", "model1_simple_dnn/model.py", "model1_simple_dnn/predict.py", "model1_simple_dnn/kfold.py",
        "model1_simple_dnn/zoo.py", "model1_simple_dnn/tracker.py", "model1_simple_dnn/train_demo.py",
        f"{OUT}/model1_full.pt", f"{OUT}/model1_combined.pt")},
    "app/deploy_pyproject.toml": "pyproject.toml",
    "app/deploy_uv.lock": "uv.lock",
    "app/DEPLOY.md": "README.md",
}
FOLDERS = {  # 폴더째 복사: (원본 폴더, 패턴)
    "app": ("*.py", "app_pages/*.py", "static/*"),
    OUT: ("*.csv",),
}
# 통합 데이터 모델 중 다른 사람의 데이터에서 만든 학습 묶음(fit.npz)은 올리지 않습니다. (수집자 데이터 보호)
SKIP = ("combined/*/*/fit.npz",)


def copy_zoo(deploy: Path) -> int:
    source = HERE / OUT / "zoo"
    count = 0
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if path.is_dir() or any(relative.match(pattern) for pattern in SKIP):
            continue
        target = deploy / OUT / "zoo" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        count += 1
    return count


def copy_data(source: Path, target: Path, keep_names: bool) -> int:
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob("*.csv"):  # 이 스크립트가 전에 만든 복사본
        old.unlink()
    collectors: dict = {}
    files = sorted(source.glob("*.csv"))
    for number, path in enumerate(files, 1):
        if keep_names:
            shutil.copy2(path, target / path.name)
            continue
        with path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            columns, records = reader.fieldnames, list(reader)
        for record in records:
            record["scanner_id"] = collectors.setdefault(record["scanner_id"], f"collector-{len(collectors) + 1}")
        with (target / f"data_{number:03d}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
    return len(files)


def build(deploy: Path = DEPLOY, keep_names: bool = False) -> int:
    missing = [name for name in FILES if not (HERE / name).exists()]
    if missing:
        raise SystemExit(f"없는 파일: {', '.join(missing)}\n먼저 학습(train_full.py, train_zoo.py)을 실행하세요.")
    for source, target in FILES.items():
        (deploy / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / source, deploy / target)
    for folder, patterns in FOLDERS.items():
        for pattern in patterns:
            for path in sorted((HERE / folder).glob(pattern)):
                target = deploy / folder / path.relative_to(HERE / folder)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    copy_zoo(deploy)
    (deploy / "requirements.txt").unlink(missing_ok=True)  # 예전 방식의 파일
    if THEME.exists():
        (deploy / ".streamlit").mkdir(exist_ok=True)
        shutil.copy2(THEME, deploy / ".streamlit" / "config.toml")
    return copy_data(HERE / "train_data", deploy / "train_data", keep_names)


if __name__ == "__main__":
    count = build(keep_names="--keep-names" in sys.argv)
    print(f"배포 폴더 생성: {DEPLOY} (데이터 파일 {count}개)")
