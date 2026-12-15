"""【AI 辅助生成】按快照核对日期，原始输入只读。依赖 pandas 2.x 或以上。"""
from pathlib import Path
import argparse
import hashlib
import pandas as pd

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)

def attach(x, rules, kind):
    keys = ['listed_co_id', 'year', 'dt']
    if kind == 'pred':
        keys += ['window', 'split']
    else:
        keys += ['symbol']
    for frame in [x, rules]:
        require(set(keys) <= set(frame), '缺少主键列')
        require(not frame.duplicated(keys).any(), '重复键')
        require(frame[keys].ne('').all().all(), '空键')
        require(frame.year.str.fullmatch(r'\d{4}').all(), '年份异常')
        require(frame.dt.eq((frame.year.astype(int)+1).astype(str)+'-04-30').all(), '截面异常')
        if 'symbol' in frame:
            require(frame.symbol.str.fullmatch(r'\d{6}').all(), '请保留代码的前导零')
    require(len(x)==len(rules), '必须核对完整快照')
    require(not any(k.startswith('check_') for k in x.columns), '已存在核查列')
    day = pd.to_datetime(rules.dt,format='%Y-%m-%d')
    pub = pd.to_datetime(rules.published_on,format='%Y-%m-%d')
    for name,flag in [('strict',pub.lt(day)),('day_end',pub.le(day))]:
        require(rules[name].eq(flag.astype(str)).all(), '日期分类错误')
        require(rules['screen_'+name].eq((flag & rules.id_check.eq('False')).astype(str)).all(),'待查标志错误')
    result=x.merge(rules.rename(columns={c:'check_'+c for c in rules if c not in keys}),
                   on=keys, how='left', validate='1:1',sort=False)
    require(result.check_timing.notna().all() and x.equals(result[list(x)]),'键不符或原列变动')
    if kind=='pred' and 'symbol' in x:
        require(x.symbol.eq(result.check_symbol).all(),'证券代码不符')
    return result

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['pred','team','panel'])
    p.add_argument('source',type=Path)
    p.add_argument('target',type=Path)
    args=p.parse_args()
    home=Path(__file__).resolve().parent
    name={'pred':'timing_rules.csv','team':'team_calendar.csv','panel':'panel_calendar.csv'}[args.kind]
    sums={line[66:]:line[:64] for line in (home/'SHA256.txt').read_text('utf8').splitlines()}
    require(hashlib.sha256((home/name).read_bytes()).hexdigest()==sums[name], '核查表校验失败')
    result=attach(read(args.source),read(home/name),args.kind)
    with args.target.open('x',encoding='utf-8-sig',newline='') as dest:
        result.to_csv(dest,index=False,lineterminator='\n')
    require(read(args.target).equals(result),'写出后读回差异')
    print(result.groupby(['check_timing','check_id_check']).size())
