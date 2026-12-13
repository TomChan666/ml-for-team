"""【AI 辅助生成｜Codex · GPT-6】仅封装明确列出的文件，独立解压核验。"""

import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from prepare import SOURCE, WORK, TEAM

PACKAGE = WORK / "陈铭超_第一周联调_20261213_仅限授权组内.zip"
LOG = WORK / "records"
MANIFEST = "manifest.csv"
FILES = [
    "check_handoff.py",
    "交接确认表.xlsx",
    "先读我.md",
    "01_公告核查/陈铭超_第一周试做与核查.xlsx",
    "01_公告核查/STK_ITEMCHANGE[DES][xlsx].txt",
    "01_公告核查/trial_event_audit.csv",
    "01_公告核查/reason_review.csv",
    "02_日期与特征/IAR_Rept[DES][xlsx].txt",
    "02_日期与特征/annual_dates.csv",
    "02_日期与特征/trial_20.csv",
    "02_日期与特征/trial_features_20.csv",
    "03_模型对账/event_delta_34.csv",
    "03_模型对账/timing_review.csv",
    "03_模型对账/summary.csv",
]


def ok(test, reason):
    if not test:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def package():
    files = {
        p.relative_to(TEAM).as_posix() for p in TEAM.rglob("*") if p.is_file()
    }
    ok(files - {MANIFEST} == set(FILES), "请检查包内是否多了文件或漏项")
    manifest = io.StringIO(newline="")
    writer = csv.writer(manifest, lineterminator="\n")
    writer.writerow(["file", "sha256", "bytes"])
    contents = {}
    for name in FILES:
        path = TEAM / name
        ok(path.resolve().is_relative_to(TEAM), "目录以外文件")
        data = path.read_bytes()
        contents[name] = data
        writer.writerow([name, digest(data), len(data)])
    contents[MANIFEST] = manifest.getvalue().encode("utf-8-sig")
    zipped = io.BytesIO()
    with ZipFile(zipped, "w", ZIP_DEFLATED, compresslevel=9) as z:
        for k, v in contents.items():
            z.writestr(k, v)
    return contents, zipped.getvalue()


def readback(root, blob, contents):
    with ZipFile(io.BytesIO(blob)) as z:
        ok(
            z.testzip() is None and z.namelist() == FILES + [MANIFEST],
            "压缩列表",
        )
        for name in z.namelist():
            path = root / name
            ok(
                path.resolve().is_relative_to(root) and not path.exists(),
                "独立读回路径",
            )
            path.parent.mkdir(exist_ok=True, parents=True)
            data = z.read(name)
            ok(data == contents[name], name)
            path.write_bytes(data)
    with (root / MANIFEST).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            raw = (root / row["file"]).read_bytes()
            ok(
                digest(raw) == row["sha256"] and len(raw) == int(row["bytes"]),
                "哈希复核",
            )


def execute(root, args, expected=""):
    test = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "check_handoff.py", *args],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf8",
    )
    if expected:
        ok(
            test.returncode != 0 and expected in test.stderr,
            "本应拦截 " + expected,
        )
        return "通过，已拦截 " + test.stderr.strip().splitlines()[-1]
    ok(test.returncode == 0, test.stderr)
    return test.stdout.strip()


def roundtrip(root):
    stats = {"原包": execute(root, [])}
    with (root / "02_日期与特征" / "trial_features_20.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))
    tgt = root.parent / "仅供本机测试.csv"
    for name, field, value, fail in [
        ("合成回传倒序", None, None, ""),
        ("篡改规模", "size", "0", "size 数值不符"),
        ("偷填标签", "w1_label", "0", "正式标签应空"),
        ("错误准入", "approved_for_model", "True", "准入标记应为False"),
        (
            "丢失前导零",
            "symbol",
            rows[0]["symbol"].lstrip("0"),
            "symbol 与接口不一致",
        ),
        ("重复案例", "case_id", rows[1]["case_id"], "键缺失或重复"),
    ]:
        copy = [r.copy() for r in rows]
        if field:
            copy[0][field] = value
        with tgt.open("w", encoding="utf-8-sig", newline="") as f:
            out = csv.DictWriter(f, fieldnames=rows[0].keys())
            out.writeheader()
            out.writerows(reversed(copy))
        stats[name] = execute(root, ["--trial", str(tgt)], fail)
    p = root / "先读我.md"
    p.write_bytes(p.read_bytes() + b"\n")
    stats["独立副本文件改动"] = execute(root, [], "有改动")
    return stats


def build():
    LOG.mkdir(exist_ok=True)
    ok(not PACKAGE.exists(), "本批已有交接包。需要再运行时请选择新批次。")
    contents, blob = package()
    with TemporaryDirectory(dir=WORK, prefix="独立读回_") as tmp:
        root = Path(tmp) / "组内联调"
        root.mkdir()
        readback(root, blob, contents)
        result = roundtrip(root)
    (TEAM / MANIFEST).write_bytes(contents[MANIFEST])
    PACKAGE.write_bytes(blob)
    ok(PACKAGE.read_bytes() == blob, "压缩包落盘")
    result.update(
        {
            "压缩包": PACKAGE.name,
            "总文件数": len(contents),
            "SHA-256": digest(blob),
            "字节": len(blob),
            "Python": platform.python_version(),
            "程序SHA-256": {
                p.name: digest(p.read_bytes())
                for p in [
                    SOURCE / "prepare.py",
                    SOURCE / "desk.py",
                    SOURCE / "pack.py",
                    TEAM / "check_handoff.py",
                ]
            },
        }
    )
    report = json.dumps(result, ensure_ascii=False, indent=2)
    (LOG / "联调包验证.json").write_text(report + "\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    build()
