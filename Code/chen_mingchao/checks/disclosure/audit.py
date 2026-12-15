"""【AI 辅助生成｜陈铭超项目】固定版本的披露日与财报版本审计。仅写入独立本地批次。"""
import sys
import io
import json
import re
import argparse
import subprocess
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile
import os
import hashlib
import pandas as pd
import numpy as np

base = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(base / 'phase1'), str(base / 'checks')]
from common import (prior, mid, text_csv, check, unique, CURRENT, KEY, ID,
                    package, gitbytes, digest, get, DETAIL, SUMMARY, emit)
from completeness import TASKS, iter_rows, cells, ROW, DATE
import dates

args = argparse.ArgumentParser()
args.add_argument("folder", type=Path, help="四个原始 ZIP 所在目录")
args.add_argument("mode", choices=['dates','versions'])
opt = args.parse_args()
start = datetime.now().astimezone()
dest = base/'local'/'disclosure'/start.strftime('%Y%m%d%H%M%S%f')
dest.mkdir(parents=True, exist_ok=False)
print(dest,flush=True)
import common
common.SUMMARY = common.DETAIL = dest
# 本轮输出与第一阶段缓存完全隔离，旧版证据从基准目录显式读取。
source = {}
def register(key, data):
    source[key] = digest(data)
def put(df, filename):
    check(df.columns.is_unique, filename)
    target = dest/(filename+'.csv')
    s = df.to_csv(index=False,lineterminator='\n',date_format='%Y-%m-%d',encoding='utf8')
    target.write_text(s,encoding='utf-8-sig',newline='')
    check(target.read_text('utf-8-sig') == s and text_csv(target).shape == df.shape,filename)
def pkg(tag):
    title,batch,xl = (TASKS[tag][:3] if tag in TASKS else
                       ('年、中、季报基本情况文件','194849499','IAR_Rept.xlsx'))
    return opt.folder/(title+batch+'(仅供中山大学使用).zip'),xl

def inputs():
    prior()
    for r in text_csv(base/'references/inputs.csv').itertuples():
        data = (base/'data/raw'/(r.name+Path(r.source).suffix)).read_bytes()
        register(r.name,data)
        check(source[r.name]==r.sha256,r.name)
    for n in ['预测分数.csv','宽口径测试预测.csv','步骤1-构建建模表.py']:
        register(n,gitbytes(CURRENT,'Code/机器学习-lpc-'+n))
    register('extract',gitbytes('6542c8f','scripts/00_extract_financials.py'))
    for name in ['financial','review_panel','input_dates','clean_roster','clean_firms','clean_market']:
        register(name,(base/'data/processed'/(name+'.parquet')).read_bytes())
    for tag in [*TASKS,'dates']:
        p,xl=pkg(tag)
        with ZipFile(p) as z:
            register(p.name,p.read_bytes())
            register(xl,z.read(xl))
            register(tag+'_description',z.read(xl[:-5]+'[DES][xlsx].txt'))
            if tag=='dates': check(source[xl]==source[tag],'日期表与原包不一致')
            else:
                row=text_csv(base/'checks/source_check.csv')
                check(source[xl]==row.loc[row.table==tag,'xlsx_sha256'].item(),xl)
    for p in [Path(__file__),base/'phase1/dates.py',base/'phase1/common.py',base/'checks/completeness.py']:
        register(p.name,p.read_bytes())
    print('固定输入与原包哈希一致',flush=True)

def finish():
    meta={'start':start.isoformat(),'end':datetime.now().astimezone().isoformat(),
          'mode':opt.mode,'source':source,'python':sys.version,'pandas':pd.__version__,
          'numpy':np.__version__,'prediction_revision':CURRENT,
          'files':{x.name:digest(x.read_bytes()) for x in sorted(dest.iterdir())}}
    path=dest/'run.json'
    path.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
    check(json.loads(path.read_text('utf8'))==meta,'日志')
    print('批次通过',len(meta['files']),flush=True)

def raw_headers():
    # 不改动三张超大工作簿。与原行的键、标记和完整日期串逐行对照。
    result=[]
    for tag in TASKS:
        p,xl=pkg(tag)
        data=mid('input_'+tag)
        with ZipFile(p) as outer:
            des=outer.read(xl[:-5]+'[DES][xlsx].txt').decode('utf-8-sig')
            z=ZipFile(io.BytesIO(outer.read(xl)))
        with z,z.open("xl/worksheets/sheet1.xml") as src:
            rows=[]
            for i,block in enumerate(iter_rows(src),1):
                if i<=3:
                    match=ROW.search(block)
                    line=cells(block[match.start():],i)
                    if i==1:
                        en=line
                        check([en[k] for k in 'ABCDEF']==['Stkcd','ShortName','Accper','Typrep','IfCorrect','DeclareDate'],'前六列')
                    if i==2:
                        cn=line
                        put(pd.DataFrame([(x,en[x],cn[x]) for x in en],columns=['column','code','name']),tag+'_header')
                    continue
                m=DATE.search(block,0,700)
                check(m is not None,'日期或类型未识别')
                day,kind=m.groups()
                if kind==b'A' and day.endswith(b'-12-31') and b'2012'<=day[:4]<=b'2025':
                    pos=block.index(b'<c r="G')
                    row=cells(block[:pos],i)
                    rows.append((row['A'],row['C'],row['D'],float(row['E']),row['F'],i))
        q=pd.DataFrame(rows,columns=['stkcd','accper','typrep','if_correct','declare_date','xlsx_row'])
        unique(q,['stkcd','accper','typrep'])
        for k in q.columns[:-1]:
            ref=pd.to_numeric(data[k]) if k=='if_correct' else data[k].astype('string').fillna('')
            check(q[k].eq(ref).fillna(False).all(),tag+k)
        check(len(data)==len(q),tag+'长度')
        check('差错更正披露日期' in des and 'IfCorrect' in des,tag+'说明')
        print(tag,len(en),len(q),'更正字段原件核对通过',flush=True)
        put(q,tag+'_meta')
        result.append([xl,len(en),len(data.columns)-1,i-3,len(q),0,0])
    put(pd.DataFrame(result,columns=['原表','原列数','精简列数','原行数','合并年末行','重复键','更正字段差异']),'metadata_check')

inputs()
if opt.mode=='dates':
    dates.main()
else:
    raw_headers()
finish()
