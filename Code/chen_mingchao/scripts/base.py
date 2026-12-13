"""【AI 辅助生成 | Codex GPT-6】只读输入与通用核验。"""

from pathlib import Path
from hashlib import sha256
from datetime import datetime
import csv
import json
import os
import re
import subprocess

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# 独立复跑只在项目 local 目录下建新批次，公用已固定的公开文档。
BATCH = os.environ.get("ST_REPLAY_BATCH", "")
if BATCH and not re.fullmatch(r"verify_\d{8}_\d{6}_\d{6}", BATCH):
    raise ValueError("批次名不合法")
RESULT = ROOT / "local" / BATCH if BATCH else ROOT
RAW = RESULT / "data/raw"
MID = RESULT / "data/processed"
OUT = RESULT / "outputs"
REF = ROOT / "references"
MAIN = "6542c8f464002a0db4822221e8fb736864fdf983"
OWN = "18cbd5d3bd6c351e1b8d7cbf670cbeff12c2827a"
SOURCES = {
    "bs": (MAIN, "data/processed/fs_combas_annual.parquet"),
    "inc": (MAIN, "data/processed/fs_comins_annual.parquet"),
    "cf": (MAIN, "data/processed/fs_comscfd_annual.parquet"),
    "events": (MAIN, "data/raw/STK_ITEMCHANGE.xlsx"),
    "roster": (MAIN, "data/raw/STK_LISTEDCOINFOANL.xlsx"),
    "schema": (MAIN, "docs/字段字典.csv"),
    "history": (OWN, "data/raw/STK_ITEMCHANGE.xlsx"),
    "dates": (OWN, "data/raw/IAR_Rept.xlsx"),
    "firms": (OWN, "data/raw/CG_Co.xlsx"),
    "market": (OWN, "data/raw/TRDNEW_Co.xlsx"),
}
KEY = ["symbol", "year"]


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def raw(key):
    return RAW / (key + Path(SOURCES[key][1]).suffix)


def table(name):
    return pd.read_parquet(MID / (name + ".parquet"))


def save(frame, name):
    path = MID / (name + ".parquet")
    data = frame.reset_index(drop=True)
    data.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(
        data, pd.read_parquet(path), check_exact=True
    )


def report(frame, name):
    path = OUT / (name + ".csv")
    frame.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")
    old = frame.astype("string").fillna("").reset_index(drop=True)
    new = pd.read_csv(path, dtype="string", keep_default_na=False)
    require(old.shape == new.shape and list(old) == list(new), name)
    for col in old:
        require(old[col].eq(new[col]).all(), name + "/" + col)


def log_json(data, name):
    path = OUT / (name + ".json")
    val = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    path.write_text(val + "\n", encoding="utf-8")
    require(
        json.loads(path.read_text(encoding="utf-8")) == json.loads(val), name
    )


def check_sources():
    manifest = REF / "inputs.csv"
    with manifest.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(SOURCES), "输入项数不符")
    require(set(r["name"] for r in rows) == set(SOURCES), "清单不符")
    for row in rows:
        key = row["name"]
        require(SOURCES[key] == (row["revision"], row["source"]), key)
        require(digest(raw(key)) == row["sha256"], key + " 校验失败")


def inputs():
    for folder in [RAW, MID, OUT, REF]:
        folder.mkdir(parents=True, exist_ok=True)
    manifest = REF / "inputs.csv"
    result = []
    for key, (rev, path) in SOURCES.items():
        if not raw(key).exists():
            payload = subprocess.check_output(
                ["git", "show", f"{rev}:{path}"], cwd=ROOT
            )
            with raw(key).open("xb") as file:
                file.write(payload)
        result.append(
            {
                "name": key,
                "source": path,
                "revision": rev,
                "role": "主库" if rev == MAIN else "个人补证",
                "first_seen": "2026-12-12",
                "bytes": raw(key).stat().st_size,
                "sha256": digest(raw(key)),
            }
        )
    if not manifest.exists():
        with manifest.open("x", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=result[0])
            writer.writeheader()
            writer.writerows(result)
    check_sources()
    print("只读输入校验通过", len(result), datetime.now().astimezone())


if __name__ == "__main__":
    inputs()
