"""【AI 辅助生成｜Codex · GPT-6】第一阶段共同输入、输出与可追溯性检查。"""

from __future__ import annotations
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
BASE = CODE.parent
REPO = BASE.parents[1]
MID = BASE / "data/processed"
OUT = BASE / "outputs"
PDF = BASE / "evidence/pdf"
RUN = os.environ.get("ST_PHASE_RUN", "phase1")
if not re.fullmatch(r"phase1(?:_[a-zA-Z0-9]+)?", RUN):
    raise ValueError("批次须为 phase1 或 phase1_加字母数字")
DEST = BASE / "local" / RUN
SUMMARY = DEST / "tables"
DETAIL = DEST / "audit"
CURRENT = "a139ce6d7629157158bfd3ea786d1a0c1a7b2672"
EVENT = "eea5cac61f95d5aece548b09aef0cd18527fea4c"
DELIVERY = "d78a683bc47f8720173b71e470c0e6a582bfea22"
KEY = ["symbol", "year"]
ID = ["company_id", "year"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique(t, k):
    check(
        not t[k].isna().any().any()
        and not t[k].astype(str).eq("").any().any()
        and not t.duplicated(k).any(),
        f"空键或重复 {k}",
    )


def digest(b):
    return hashlib.sha256(b).hexdigest()


def gitbytes(rev, path):
    return subprocess.check_output(["git", "show", rev + ":" + path], cwd=REPO)


def text_csv(source):
    return pd.read_csv(source, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def gitcsv(rev, path):
    return text_csv(io.BytesIO(gitbytes(rev, path)))


def original(n):
    return text_csv(OUT / (n + ".csv"))


def mid(n):
    return pd.read_parquet(MID / (n + ".parquet"))


def package():
    raw = gitbytes(DELIVERY, "Code/chen_mingchao/handoff/week1_20261213.zip")
    check(
        digest(raw) == "db4190dfde8d5551e51c9a890a3d125665377dfb1c1d4c985a3654e8a92fda92",
        "交接版本不符",
    )
    with ZipFile(io.BytesIO(raw)) as outer:
        z = outer.read(next(n for n in outer.namelist() if n.endswith(".zip")))
    with ZipFile(io.BytesIO(z)) as inner:
        return {name: inner.read(name) for name in inner.namelist()}


def prior():
    info = json.loads((OUT / "last_run.json").read_text("utf8"))
    check(len(info["hashes"]) == 124, "应先运行个人试做并检查版本")
    for f, h in info["hashes"].items():
        check(digest((BASE / f).read_bytes()) == h, f + " 已改变")
    for r in text_csv(BASE / "references/inputs.csv").itertuples():
        check(digest(gitbytes(r.revision, r.source)) == r.sha256, r.name + " 输入不匹配")
    print("原始10份及个人试做124项校验通过")


def emit(t, name, public=True):
    """内部逐行证据与可交付汇总隔离。以文本读回避免前导零丢失。"""
    root = SUMMARY if public else DETAIL
    root.mkdir(parents=True, exist_ok=True)
    f = root / (name + ".csv")
    check(t.columns.is_unique, name + " 重复列")
    raw = t.to_csv(index=False, lineterminator="\n", float_format="%.15g")
    f.write_bytes(raw.encode("utf-8-sig"))
    check(f.read_text("utf-8-sig") == raw and text_csv(f).shape == t.shape, name + " 读回差异")


def save(t, name):
    DETAIL.mkdir(parents=True, exist_ok=True)
    f = DETAIL / (name + ".parquet")
    t = t.reset_index(drop=True)
    # 合并不同 pandas 文本类型时可能退回 object。只对已证实为纯文本的列显式定型。
    for col in t.select_dtypes("object"):
        check(
            t[col].dropna().map(lambda x: isinstance(x, str)).all(), "混合列未声明类型 " + col
        )
        t[col] = t[col].astype("string")
    t.to_parquet(f, index=False)
    pd.testing.assert_frame_equal(t, pd.read_parquet(f), check_exact=True)


def get(name):
    return pd.read_parquet(DETAIL / (name + ".parquet"))


def summary(name):
    return text_csv(SUMMARY / (name + ".csv"))


def count(t, by, fields):
    return t.groupby(by, dropna=False, sort=True)[fields].sum().reset_index()


def evidence(name, d):
    DETAIL.mkdir(parents=True, exist_ok=True)
    f = DETAIL / (name + ".json")
    f.write_text(
        json.dumps(d, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf8"
    )
    check(json.loads(f.read_text("utf8")) == json.loads(json.dumps(d, default=str)), name)
