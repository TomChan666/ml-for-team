"""【AI 辅助生成｜Codex · GPT-6】全流程入口和独立复跑。"""

import argparse
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import pandas as pd
from base import ROOT, OUT, MAIN, OWN, digest, require

STEPS = (
    "base inspect_inputs clean join_panel features documents "
    "public_index amounts identity trial dictionary workbook"
).split()


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()


def inventory(root):
    return {
        p.relative_to(root).as_posix(): digest(p)
        for folder in ("data/raw", "data/processed", "outputs")
        for p in sorted((root / folder).glob("*"))
        if p.is_file()
        and p.name != "last_run.json"
        and p.suffix in (".parquet", ".xlsx", ".json", ".csv", ".sha256")
    }


def compare(root, baseline, new):
    require(
        baseline.keys() == new.keys(),
        "文件集变化 " + str(baseline.keys() ^ new.keys()),
    )
    equal = []
    for name in new:
        if new[name] == baseline[name]:
            continue
        # 跨库版本可能改变 Parquet 编码；仍须逐项比对数值、类型与顺序。
        require(
            name.endswith(".parquet") and name.startswith("data/processed/"),
            name + " 字节变化",
        )
        pd.testing.assert_frame_equal(
            pd.read_parquet(root / name),
            pd.read_parquet(ROOT / name),
            check_exact=True,
        )
        equal.append(name)
    require(baseline == inventory(ROOT), "复跑期间原结果发生变化")
    print("复跑核验通过", len(new), "项，逐字节相同", len(new) - len(equal))
    return equal


def run(verify):
    require(not os.environ.get("ST_REPLAY_BATCH"), "请从项目主目录单独启动")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    env = os.environ.copy()
    if verify:
        require((OUT / "trial_20.csv").is_file(), "先完成基准运行")
        before = inventory(ROOT)
        root = ROOT / "local" / ("verify_" + stamp)
        root.mkdir(parents=True, exist_ok=False)
        env["ST_REPLAY_BATCH"] = root.name
    else:
        root = ROOT
    logs = ROOT / "local" / "runs"
    logs.mkdir(parents=True, exist_ok=True)
    req = (ROOT / "requirements.txt").read_text(encoding="utf8").splitlines()
    packages = [x.split("==")[0] for x in req if "==" in x]
    info = dict(
        started=now(),
        python=platform.python_version(),
        dependencies={p: version(p) for p in packages},
        main=MAIN,
        personal=OWN,
        commit=git("rev-parse", "HEAD"),
        branch=git("branch", "--show-current"),
        dirty=bool(git("status", "--porcelain", "--", ".")),
        replay=verify,
        relative_folder=root.relative_to(ROOT).as_posix(),
        code={
            p.name: digest(p)
            for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        references={
            p.name: digest(p)
            for p in sorted((ROOT / "references").glob("*.csv"))
        },
        steps=[],
    )
    with (logs / (stamp + ".log")).open("x", encoding="utf8") as logfile:
        for step in STEPS:
            print(now(), step, flush=True)
            t = time.perf_counter()
            cmd = [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                "scripts/" + step + ".py",
            ]
            proc = subprocess.run(
                cmd,
                cwd=ROOT,
                env=env,
                text=True,
                encoding="utf8",
                stdout=logfile,
                stderr=subprocess.STDOUT,
            )
            info["steps"].append(
                dict(
                    script=step,
                    exit=proc.returncode,
                    seconds=round(time.perf_counter() - t, 2),
                )
            )
            if proc.returncode:
                raise RuntimeError(f"{step} 失败，见 local/runs/{stamp}.log")
    after = inventory(root)
    info["hashes"] = after
    if verify:
        info["same_values_different_bytes"] = compare(root, before, after)
    info["finished"] = now()
    content = json.dumps(info, ensure_ascii=False, indent=2) + "\n"
    (logs / (stamp + ".json")).write_text(content, encoding="utf8")
    (OUT / "last_run.json").write_text(content, encoding="utf8")
    require(
        json.loads((OUT / "last_run.json").read_text(encoding="utf8")) == info,
        "记录",
    )
    print("完成", len(after), "项，记录见 outputs/last_run.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--verify",
        action="store_true",
        help="从固定版本另建空目录复跑并核对原有结果",
    )
    run(p.parse_args().verify)
