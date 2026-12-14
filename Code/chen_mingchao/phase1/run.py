"""【AI 辅助生成｜Codex · GPT-6】06 统一入口。核验在新目录重建，以首轮结果为对照。"""

import argparse
import json
import os
from datetime import datetime
from importlib.metadata import version
import platform
import subprocess
import sys
from common import (
    BASE,
    CODE,
    CURRENT,
    DELIVERY,
    EVENT,
    DEST,
    check,
    digest,
    gitbytes,
    pd,
    prior,
)

STEPS = ("dates", "editions", "scope", "labels", "features")
PACK = "phase1_20261214.zip"
SOURCES = [
    (CURRENT, "Code/机器学习-lpc-预测分数.csv"),
    (CURRENT, "Code/机器学习-lpc-宽口径测试预测.csv"),
    (EVENT, "data/processed/st_first_events.csv"),
    (DELIVERY, "Code/chen_mingchao/handoff/week1_20261213.zip"),
]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=BASE).decode("utf8").strip()


def inventory(root):
    hashes = {}
    for folder in ["audit", "tables"]:
        for f in sorted((root / folder).glob("*")):
            # 可选联网更新与本次使用的固定索引分开存放。
            if f.is_file() and f.name != "02_catalog_refresh.csv":
                hashes[f.relative_to(root).as_posix()] = digest(f.read_bytes())
    return hashes


def compare(root, before, after):
    check(before.keys() == after.keys(), "文件清单差异 " + str(before.keys() ^ after.keys()))
    different = []
    for name in before:
        if before[name] == after[name]:
            continue
        check(name.endswith(".parquet"), "字节不符 " + name)
        pd.testing.assert_frame_equal(
            pd.read_parquet(DEST / name), pd.read_parquet(root / name), check_exact=True
        )
        different.append(name)
    check(inventory(DEST) == before, "对照结果发生变化")
    return different


def run(verify=False, data_only=False):
    check(
        not os.getenv("ST_PHASE_RUN") and not os.getenv("ST_REPLAY_BATCH"),
        "从个人项目目录独立启动",
    )
    now = datetime.now().astimezone()
    stamp = now.strftime("%Y%m%d%H%M%S%f")
    logs = BASE / "local/phase1_logs"
    logs.mkdir(exist_ok=True, parents=True)
    root = DEST if not verify else BASE / "local" / ("phase1_" + stamp)
    before = inventory(DEST)
    if verify:
        check(len(before) == 66, "先完成一次基准运行")
        root.mkdir(exist_ok=False)
    elif before or (DEST / PACK).exists():
        raise RuntimeError(
            "本地已有阶段产物，请使用 --verify。在完整的新副本中可重新建立基准。"
        )
    env = os.environ.copy()
    env["ST_PHASE_RUN"] = root.name
    env["PYTHONHASHSEED"] = "0"
    info = dict(
        start=now.isoformat(),
        run=root.name,
        verify=verify,
        python=platform.python_version(),
        commit=git("rev-parse", "HEAD"),
        branch=git("branch", "--show-current"),
        dirty=bool(git("status", "--porcelain", "--", ".")),
        dependencies={
            p: version(p)
            for p in [
                "pandas",
                "numpy",
                "pyarrow",
                "openpyxl",
                "XlsxWriter",
                "lxml",
                "PyMuPDF",
                "tzdata",
                "python-docx",
            ]
        },
        code={
            p.name: digest(p.read_bytes().replace(b"\r\n", b"\n"))
            for p in sorted(CODE.glob("*.py"))
        },
        input_manifest=digest(
            (BASE / "references/inputs.csv").read_bytes().replace(b"\r\n", b"\n")
        ),
        frozen_catalog=digest(
            (CODE / "sources/annual_catalog.csv").read_bytes().replace(b"\r\n", b"\n")
        ),
        versions=[
            dict(revision=rev, path=path, sha256=digest(gitbytes(rev, path)))
            for rev, path in SOURCES
        ],
        steps=[],
        passed=False,
    )
    try:
        with (logs / (stamp + ".log")).open("x", encoding="utf8") as log:
            for name in STEPS + (() if data_only else ("deliver",)):
                print(name, flush=True)
                cmd = [sys.executable, "-B", "-X", "utf8", "phase1/" + name + ".py"]
                print("python", *cmd[1:], file=log, flush=True)
                result = subprocess.run(
                    cmd, cwd=BASE, env=env, stdout=log, stderr=subprocess.STDOUT
                )
                info["steps"].append(
                    dict(command="python " + " ".join(cmd[1:]), exit=result.returncode)
                )
                check(
                    result.returncode == 0,
                    name + " 未通过，见 local/phase1_logs/" + stamp + ".log",
                )
        after = inventory(root)
        check(
            len(after) == 66 and len(list((root / "tables").glob("*.csv"))) == 23,
            "核查产物清单变化",
        )
        info["hashes"] = after
        if verify:
            info["equal_values_different_bytes"] = compare(root, before, after)
        if not data_only:
            sha = digest((root / PACK).read_bytes())
            info["pack_sha256"] = sha
            for target in (CODE / PACK, DEST / PACK):
                if target.exists():
                    check(sha == digest(target.read_bytes()), "交付包不同 " + str(target))
            print("交付包 SHA-256", sha)
        prior()
        info["passed"] = True
    finally:
        info["finish"] = datetime.now().astimezone().isoformat()
        record = logs / (stamp + ".json")
        with record.open("x", encoding="utf8", newline="\n") as out:
            out.write(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
        check(json.loads(record.read_text("utf8")) == info, "日志读回")
        print(record.relative_to(BASE), flush=True)
    print(
        "核验通过",
        len(after),
        "项",
        root.name,
        "重编码",
        len(info.get("equal_values_different_bytes", [])),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="在空目录复建并比较")
    parser.add_argument("--data-only", action="store_true", help="仅数据，免生成阅读材料")
    opt = parser.parse_args()
    run(opt.verify, opt.data_only)
