"""【AI 辅助生成】只打包核对所需字段，明细和测试都保存在个人本地目录。"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json, sys, hashlib, subprocess, datetime
from apply_dates import read, require

src=Path(__file__).resolve().parent
root=src.parents[1]/'local/disclosure'
run=root/sys.argv[1]
info=json.loads((run/'manifest.json').read_text('utf8'))
def digest(b):
    return hashlib.sha256(b).hexdigest()
for k,h in info['files'].items():
    require(digest((run/k).read_bytes())==h,k)
for k,h in info['scripts'].items():
    require(digest((src/k).read_bytes())==h,k)
names=['timing_rules','team_calendar','panel_calendar','late_183','same_day_2565','test_late','date_splits']
files={k+'.csv':(run/(k+'.csv')).read_bytes() for k in names}
for filename in ['apply_dates.py','给队友的建议.txt','交接说明.md']:
    files[filename]=(src/filename).read_bytes()
files['SHA256.txt']=''.join(f'{digest(b)}  {k}\n' for k,b in files.items()).encode()
target=root/('陈铭超_时点交接_f0b6759_'+sys.argv[1].split('_')[-1]+'_v2.zip')
if not target.exists():
    with ZipFile(target,'x',compression=ZIP_DEFLATED) as z:
        for k,b in files.items():
            z.writestr(k,b)
with ZipFile(target) as z:
    tmp=root/('verify_'+datetime.datetime.now().strftime('%Y%m%d%H%M%S%f'))
    tmp.mkdir(exist_ok=False)
    require(z.testzip() is None and set(z.namelist())==set(files),'压缩包异常')
    for k,b in files.items():
        require(z.read(k)==b,k)
        (tmp/k).write_bytes(b)
    orig=subprocess.check_output(['git','show',info['rev']+':Code/机器学习-lpc-预测分数.csv'],cwd=src)
    (tmp/'in.csv').write_bytes(orig)
    for mode,filename in [('pred','in.csv'),('panel','panel_calendar.csv'),('team','team_calendar.csv')]:
        subprocess.run([sys.executable,'-B','-X','utf8','apply_dates.py',mode,filename,mode+'.csv'],cwd=tmp,check=True,stdout=subprocess.PIPE)
    a=read(tmp/'pred.csv')
    require((len(a),a.check_screen_strict.eq('True').sum(),a.check_screen_day_end.eq('True').sum())==(61343,56683,59188),'交接标记')
    rules=read(tmp/'timing_rules.csv')
    for name,keep in [('late_183',rules.timing.eq('晚于')),('same_day_2565',rules.timing.eq('当日')),
                      ('test_late',rules.timing.eq('晚于')&rules.split.eq('test'))]:
        require(rules[keep].reset_index(drop=True).equals(read(tmp/(name+'.csv'))),name)
print('压缩、核对及读回通过',target.name,len(files),digest(target.read_bytes()))
