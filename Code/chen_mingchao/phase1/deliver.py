"""【AI 辅助生成｜Codex · GPT-6】06 明确列入交付清单的资料才可进入未加密 ZIP。"""

from io import BytesIO
import json, re
from xml.etree import ElementTree
from zipfile import ZipFile
from common import CODE, BASE, DEST, SUMMARY, check, digest, gitbytes, text_csv
from run import PACK, SOURCES, inventory
from chapter import produce as chapter, stable
from workbook import produce as workbook, SHEETS

DOCS = ["数据章节初稿", "勘误建议", "首版核查", "筛选说明", "事件口径", "特征复核", "README"]
PREFIX = "https://github.com/TomChan666/ml-for-team/blob/dev/TomChan666/Code/chen_mingchao/"
README = """陈铭超 · 财报指标与首次风险警示研究
第一阶段个人核查　2026-12-14　AI 辅助生成，待组内验收

请先打开《第一阶段核查.xlsx》。首页有两窗待核数量、5 条晚报测试行和各页跳转。蓝色链接指向公开原件。悬停表头可查看字段键。
《数据章节初稿.docx》可用于合稿，正式数据及实证结论待补。未替他人作出确认。
说明目录中的 README.md 给出方法、固定版本、命令与权限边界。tables 目录含 23 份 UTF-8 CSV，证券代码与公告编号请按文本导入。
版本清单列出脚本与输入校验值，SHA256SUMS.txt 逐项校验本包内其他文件。核查代码提交 812dd8a，完整运行入口与本次包在相同的个人分支提交中。
原始报表、完整逐行审计、个人凭证及互评未放入本包。汇总材料可直接浏览。重建需完整仓库历史、相应使用权限及固定原件。
项目入口 https://github.com/TomChan666/ml-for-team/tree/dev/TomChan666/Code/chen_mingchao/phase1

第一窗 274 条和第二窗 290 条均为严格时点下的候选。未知标签留空。请勿把此包作为模型正式输入或期末完整提交。
"""


def norm(f):
    return f.read_bytes().replace(b"\r\n", b"\n")


def public_note(name):
    text = (CODE / (name + ".md")).read_text("utf8")
    text = text.replace("](../", "](" + PREFIX)
    text = text.replace("](requirements.txt)", "](" + PREFIX + "phase1/requirements.txt)")
    if name == "README":
        text = text.replace("](" + PACK + ")", "](" + PREFIX + "phase1/" + PACK + ")")
    return text.encode("utf8")


def verify_bundle(raw, parts):
    with ZipFile(BytesIO(raw)) as z:
        check(
            z.testzip() is None
            and len(z.namelist()) == len(parts)
            and set(z.namelist()) == set(parts),
            "文件集合变化",
        )
        for item in z.infolist():
            name = item.filename
            check(
                not (item.flag_bits & 1)
                and not name.startswith(("/", "."))
                and ".." not in name,
                "路径或加密",
            )
            b = z.read(name)
            check(b == parts[name], "归档数据变化")
            if name.endswith((".xlsx", ".docx")):
                with ZipFile(BytesIO(b)) as office:
                    check(office.testzip() is None, "Office 文档损坏")
                    check(
                        not any(
                            "vbaProject" in part
                            or "/externalLinks/" in part
                            or "/embeddings/" in part
                            for part in office.namelist()
                        ),
                        "存在宏、嵌入附件或外部工作簿",
                    )
                    for p in office.namelist():
                        if p.endswith(".rels"):
                            for rel in ElementTree.fromstring(office.read(p)):
                                if rel.get("TargetMode") == "External":
                                    target = rel.get("Target", "")
                                    check(
                                        name.endswith(".xlsx")
                                        and target.startswith(
                                            "https://static.cninfo.com.cn/finalpage/"
                                        ),
                                        "异常外链",
                                    )
            else:
                value = b.decode("utf-8-sig")
                check(
                    not re.search(
                        r"(?:[A-Za-z]:[\\/](?!/)|github_pat_|gh[pousr]_|BEGIN [A-Z ]*PRIVATE KEY|Authorization:\s*Bearer)",
                        value,
                    ),
                    "本地路径或凭据 " + name,
                )
                if name.endswith(".csv"):
                    df = text_csv(BytesIO(b))
                    check(
                        not any(
                            k in df
                            for k in [
                                "company_id",
                                "security_id",
                                "comments",
                                "net_profit",
                                "total_assets",
                                "db",
                                "pdf",
                                "password",
                            ]
                        ),
                        "发现不可发布的列 " + name,
                    )
                    for c in df:
                        check(
                            not df[c].str.match(r"^\s*[=+@-](?![0-9])").any(),
                            "潜在表格公式 " + name,
                        )
    check(
        set(n for n in parts if n.startswith("tables/"))
        == {"tables/" + s + ".csv" for s in SHEETS},
        "汇总范围",
    )
    return True


def make():
    check(len(inventory(DEST)) == 66, "应先完成所有核查")
    w = workbook()
    doc = chapter()
    parts = {
        "第一阶段核查.xlsx": w,
        "数据章节初稿.docx": doc,
        "先读我.txt": README.encode("utf-8-sig"),
    }
    for k in SHEETS:
        f = SUMMARY / (k + ".csv")
        parts["tables/" + f.name] = f.read_bytes()
    for name in DOCS:
        parts["说明/" + name + ".md"] = public_note(name)
    parts["说明/sources/annual_catalog.csv"] = norm(CODE / "sources/annual_catalog.csv")
    meta = dict(
        mark="AI 辅助核查，个人独立阶段",
        date="2026-12-14",
        scripts={f.name: digest(norm(f)) for f in sorted(CODE.glob("*.py"))},
        input_reference=digest(norm(BASE / "references/inputs.csv")),
        raw_sources=text_csv(BASE / "references/inputs.csv").to_dict("records"),
        git_inputs=[
            dict(revision=rev, source=path, sha256=digest(gitbytes(rev, path)))
            for rev, path in SOURCES
        ],
        public_files=text_csv(BASE / "references/public_hashes.csv").to_dict("records"),
        correction=json.loads((DEST / "audit/02_checks.json").read_text("utf8")),
        aggregation="23 份汇总及复核表，43 份本地核查文件不随包发布",
    )
    parts["版本清单.json"] = (json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode(
        "utf8"
    )
    parts["SHA256SUMS.txt"] = "".join(
        digest(b) + "  " + name + "\n" for name, b in sorted(parts.items())
    ).encode("utf8")
    raw = stable(parts)
    verify_bundle(raw, parts)
    for key, blob in [("第一阶段核查.xlsx", w), ("数据章节初稿.docx", doc), (PACK, raw)]:
        target = DEST / key
        if target.exists():
            check(target.read_bytes() == blob, key + " 已存在且不同，保留原件，改用独立复跑")
        else:
            with target.open("xb") as handle:
                handle.write(blob)
        check(target.read_bytes() == blob, "写出差异")
    print(PACK, len(parts), "份", len(raw), "字节", digest(raw))


if __name__ == "__main__":
    make()
