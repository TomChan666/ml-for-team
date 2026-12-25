# -*- coding: utf-8 -*-
"""
P0 数据入库（v1.5 基础数据）：
1) 从新下载的三张 CSMAR 原始报表 zip 中抽取 2011 年合并年报数据，按
   scripts/00_extract_financials.py 的同一字段映射清洗后，追加到旧 2012—2025
   processed parquet 之前，输出 data/processed_v15/（不覆盖 v1.4 的 data/processed）。
2) 对新导出 2012—2025 与旧 processed 逐键逐值核对，生成差异清单 docs/audit/。
3) 清洗 P0-C 上市公司基本信息年度表（2012—2025），保存 2012 干净表，
   并与模型表 2012 行业（2013 前向填充）比对，输出差异清单。

只读原始 zip；输出仅写入 data/processed_v15 与 docs/audit。
"""
import ast
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed_v15"
AUD = ROOT / "docs" / "audit"
OUT.mkdir(parents=True, exist_ok=True)
AUD.mkdir(parents=True, exist_ok=True)

FIN_DIR = Path(r"D:/微信文件存放/WeChat Files/wxid_mbakhp7929gj22/FileStorage/File/2026-12")
INFO_ZIP = Path(r"D:/浏览器文件存放/上市公司基本信息年度表093327966(仅供中山大学使用).zip")

# parse maps from 00_extract_financials.py
src = (ROOT / "scripts" / "00_extract_financials.py").read_text(encoding="utf-8")
tree = ast.parse(src)
MAPS = {}
for node in tree.body:
    if (isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("BS_MAP", "IS_MAP", "CF_MAP")):
        MAPS[node.targets[0].id] = ast.literal_eval(node.value)

TASKS = [
    ("资产负债表.zip", "FS_Combas.xlsx", "BS_MAP", "fs_combas_annual.parquet"),
    ("利润表.zip", "FS_Comins.xlsx", "IS_MAP", "fs_comins_annual.parquet"),
    ("现金流量表.zip", "FS_Comscfd.xlsx", "CF_MAP", "fs_comscfd_annual.parquet"),
]


def norm_date_str(s):
    if pd.isna(s):
        return ""
    s = str(s).strip()
    if not s or s.lower() == "nan":
        return ""
    parts = []
    for x in s.split(","):
        x = x.strip().split(" ")[0]
        if x:
            parts.append(x)
    return ",".join(parts)


def load_raw_statement(zfn, xfn, mname):
    z = zipfile.ZipFile(FIN_DIR / zfn)
    name = [n for n in z.namelist() if n.endswith(xfn)][0]
    data = z.read(name)
    hdr = pd.read_excel(io.BytesIO(data), header=None, nrows=2)
    codes = [str(x) for x in hdr.iloc[0].tolist()]
    cn = [str(x).strip() if x is not None else "" for x in hdr.iloc[1].tolist()]
    code2cn = dict(zip(codes, cn))
    d = pd.read_excel(io.BytesIO(data), skiprows=[1, 2])
    d["stkcd"] = d["Stkcd"].astype(str).str.strip().str.zfill(6)
    d["accper"] = pd.to_datetime(d["Accper"]).dt.strftime("%Y-%m-%d")
    d["short_name"] = d["ShortName"].astype("string")
    d["typrep"] = d["Typrep"].astype("string")
    ic = pd.to_numeric(d["IfCorrect"], errors="coerce")
    d["if_correct"] = ic.map(lambda x: "" if pd.isna(x) else f"{float(x):.1f}").astype("string")
    d["declare_date"] = d["DeclareDate"].map(norm_date_str).astype("string")
    d["year"] = d["accper"].str[:4].astype(int)
    m = MAPS[mname]
    colmap = {c: m[code2cn[c]] for c in d.columns if code2cn.get(c, "") in m}
    d = d.rename(columns=colmap)
    keep = ["stkcd", "short_name", "accper", "typrep", "if_correct", "declare_date"] + list(m.values())
    d = d[(d["typrep"] == "A") & (d["accper"].str.endswith("12-31")) &
          (d["year"].between(2011, 2025))][keep].copy()
    for c in m.values():
        d[c] = pd.to_numeric(d[c], errors="coerce").astype("float64")
    for c in ["stkcd", "short_name", "accper", "typrep", "if_correct", "declare_date"]:
        d[c] = d[c].astype("string")
    return d.drop(columns=["year"], errors="ignore")


def main():
    audit_rows = []
    summary = []
    for zfn, xfn, mname, oldfn in TASKS:
        print(f"\n=== {oldfn} ===", flush=True)
        old = pd.read_parquet(ROOT / "data" / "processed" / oldfn)
        old["stkcd"] = old["stkcd"].astype(str).str.zfill(6)
        old["accper"] = old["accper"].astype(str).str[:10]
        new = load_raw_statement(zfn, xfn, mname)
        if list(new.columns) != list(old.columns):
            raise ValueError(f"{oldfn} 列顺序不一致: {set(new.columns) ^ set(old.columns)}")
        if new.duplicated(["stkcd", "accper"]).any():
            raise ValueError(f"{oldfn} 2011—2025 存在重复键")
        new_2011 = new[new["accper"].str[:4] == "2011"].copy()
        new_2012plus = new[new["accper"] >= "2012-01-01"].copy()
        print(f"raw={len(new)} 2011={len(new_2011)} 2012+={len(new_2012plus)} old={len(old)}", flush=True)

        # compare new 2012+ vs old
        key_old = old[["stkcd", "accper"]].drop_duplicates()
        key_new = new_2012plus[["stkcd", "accper"]].drop_duplicates()
        key_m = key_old.merge(key_new, on=["stkcd", "accper"], how="left", indicator=True)
        missing_keys = int((key_m["_merge"] == "left_only").sum())
        merged = old.merge(new_2012plus, on=["stkcd", "accper"], how="left",
                           suffixes=("_old", "_new"))
        num_cols = [c for c in old.columns if c not in
                    ["stkcd", "short_name", "accper", "typrep", "if_correct", "declare_date"]]
        n_cells = 0
        n_rows_mismatch = set()
        col_counts = {}
        for c in num_cols:
            x = pd.to_numeric(merged[c + "_old"], errors="coerce")
            y = pd.to_numeric(merged[c + "_new"], errors="coerce")
            mask = ~np.isclose(x, y, rtol=1e-8, atol=1e-6, equal_nan=True)
            if mask.any():
                col_counts[c] = int(mask.sum())
                n_cells += int(mask.sum())
                idxs = merged.loc[mask, ["stkcd", "accper"]].itertuples(index=False, name=None)
                n_rows_mismatch.update(idxs)
                for i in merged.index[mask]:
                    audit_rows.append({
                        "table": oldfn.replace("_annual.parquet", ""), "dtype": "numeric",
                        "stkcd": merged.at[i, "stkcd"], "accper": merged.at[i, "accper"],
                        "field": c, "old_value": merged.at[i, c + "_old"],
                        "new_value": merged.at[i, c + "_new"],
                        "old_if_correct": merged.at[i, "if_correct_old"],
                        "new_if_correct": merged.at[i, "if_correct_new"],
                    })
        # if_correct mismatch
        ic_old = pd.to_numeric(merged["if_correct_old"], errors="coerce").fillna(-1)
        ic_new = pd.to_numeric(merged["if_correct_new"], errors="coerce").fillna(-1)
        ic_mask = ic_old != ic_new
        for i in merged.index[ic_mask]:
            audit_rows.append({
                "table": oldfn.replace("_annual.parquet", ""), "dtype": "meta",
                "stkcd": merged.at[i, "stkcd"], "accper": merged.at[i, "accper"],
                "field": "if_correct", "old_value": merged.at[i, "if_correct_old"],
                "new_value": merged.at[i, "if_correct_new"],
                "old_if_correct": merged.at[i, "if_correct_old"],
                "new_if_correct": merged.at[i, "if_correct_new"],
            })
        # 2011 missing
        kf = [c for c in ["total_assets", "total_liabilities", "total_equity", "revenue",
                          "net_profit", "cfo_net", "total_current_assets", "total_current_liabilities"]
              if c in new_2011.columns]
        miss11 = new_2011[kf].isna().sum().to_dict()
        summary.append({
            "table": oldfn, "raw_rows_2011_2025": len(new), "rows_2011": len(new_2011),
            "rows_2012_2025": len(new_2012plus), "old_rows": len(old),
            "old_keys_unmatched": missing_keys,
            "numeric_mismatch_cells": n_cells,
            "numeric_mismatch_rows": len(n_rows_mismatch),
            "if_correct_mismatch_rows": int(ic_mask.sum()),
            "mismatch_cols": "; ".join(f"{k}:{v}" for k, v in sorted(col_counts.items(), key=lambda x: -x[1])),
            "missing_2011_keys": "; ".join(f"{k}:{v}" for k, v in miss11.items() if v),
        })
        print(f"unmatched={missing_keys} numeric_cells={n_cells} rows={len(n_rows_mismatch)} "
              f"if_correct_diff={int(ic_mask.sum())}", flush=True)

        # v1.5 = old 2012-2025 + new 2011 (keep old values for overlap; no overwrite)
        v15 = pd.concat([new_2011, old], ignore_index=True)
        v15 = v15.drop_duplicates(["stkcd", "accper"], keep="first")
        v15 = v15.sort_values(["stkcd", "accper"]).reset_index(drop=True)
        # enforce old dtypes for string columns
        for c in ["stkcd", "short_name", "accper", "typrep", "if_correct", "declare_date"]:
            v15[c] = v15[c].astype("string")
        out = OUT / oldfn
        v15.to_parquet(out, index=False)
        print(f"wrote {out} shape={v15.shape} years={sorted(v15['accper'].str[:4].unique())}", flush=True)

    pd.DataFrame(audit_rows).to_csv(AUD / "新导出_vs_旧处理_差异清单.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(AUD / "新导出_vs_旧处理_核对汇总.csv", index=False, encoding="utf-8-sig")
    print("\n差异清单行数", len(audit_rows), flush=True)

    # ---- P0-C ----
    print("\n=== P0-C STK_LISTEDCOINFOANL ===", flush=True)
    z = zipfile.ZipFile(INFO_ZIP)
    xname = [n for n in z.namelist() if n.endswith("STK_LISTEDCOINFOANL.xlsx")][0]
    info = pd.read_excel(io.BytesIO(z.read(xname)), dtype=str)
    info["symbol"] = info["Symbol"].astype(str).str.strip().str.zfill(6)
    info = info[info["symbol"].str.match(r"^\d{6}$")].copy()
    info["EndDate"] = pd.to_datetime(info["EndDate"]).dt.strftime("%Y-%m-%d")
    info["year"] = info["EndDate"].str[:4].astype(int)
    info = info[info["year"].between(2012, 2025)].drop(columns=["year"])
    if info.duplicated(["symbol", "EndDate"]).any():
        raise ValueError("P0-C 存在重复 (symbol, EndDate)")
    info.to_parquet(OUT / "stk_listedcoinfoanl_annual_2012_2025.parquet", index=False)
    info12 = info[info["EndDate"].str[:4] == "2012"].copy()
    info12.to_csv(OUT / "stk_listedcoinfoanl_2012.csv", index=False, encoding="utf-8-sig")
    print("P0-C cleaned rows", len(info), "2012", len(info12), flush=True)

    model = pd.read_csv(ROOT / "Code" / "机器学习-lpc-建模表_带标签.csv",
                        dtype={"symbol": str}, low_memory=False)
    model = model[model["in_main_sample"].astype(bool)].copy()
    model["symbol"] = model["symbol"].str.zfill(6)
    m12 = model[model["year"] == 2012][["symbol", "short_name", "board",
                                         "IndustryCode", "IndustryName"]].copy()
    d12 = info12[["symbol", "ShortName", "EndDate", "ListedCoID", "IndustryCode",
                  "IndustryName", "IndustryCodeC", "IndustryNameC", "IndustryCodeD",
                  "IndustryNameD", "LISTINGSTATE", "LISTINGDATE"]].copy()
    cmp = m12.merge(d12, on="symbol", how="left", suffixes=("_old", "_new"))
    cmp["industry_diff"] = cmp["IndustryCode_old"].astype(str) != cmp["IndustryCode_new"].astype(str)
    diff = cmp[cmp["industry_diff"]].copy()
    diff_out = pd.DataFrame({
        "symbol": diff["symbol"], "short_name": diff["short_name"], "board": diff["board"],
        "old_2013fill_IndustryCode": diff["IndustryCode_old"],
        "old_2013fill_IndustryName": diff["IndustryName_old"],
        "new_2012_IndustryCode": diff["IndustryCode_new"],
        "new_2012_IndustryName": diff["IndustryName_new"],
        "new_2012_IndustryCodeC": diff["IndustryCodeC"],
        "new_2012_IndustryNameC": diff["IndustryNameC"],
        "new_2012_IndustryCodeD": diff["IndustryCodeD"],
        "new_2012_IndustryNameD": diff["IndustryNameD"],
        "LISTINGSTATE": diff["LISTINGSTATE"], "LISTINGDATE": diff["LISTINGDATE"],
    })
    diff_out.to_csv(AUD / "2012年行业差异_20行.csv", index=False, encoding="utf-8-sig")
    print("2012 main", len(m12), "matched", int(cmp["IndustryCode_new"].notna().sum()),
          "industry_diff", len(diff_out), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
