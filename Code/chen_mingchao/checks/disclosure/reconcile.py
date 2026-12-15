"""【AI 辅助生成】两步核查及逐行交接。读取两个已通过的本地批次，禁止写回原件。"""
from pathlib import Path
import hashlib,sys,io,json,datetime
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'phase1'))
from common import mid,KEY,ID,unique,check,text_csv,digest,gitbytes,CURRENT,prior
rev='f0b675970657904e5f96a287f7969df4d6b2f010'
root=base/'local/disclosure'
def batch(name,mode):
    p=root/name
    m=json.loads((p/'run.json').read_text('utf8'))
    check(m['mode']==mode,'批次错误')
    for k,h in m['files'].items():check(digest((p/k).read_bytes())==h,k)
    for k in ['input_dates','financial','review_panel','clean_roster','clean_market','clean_firms']:
        check(digest((base/'data/processed'/(k+'.parquet')).read_bytes())==m['source'][k],k)
    return p
prior()
dt=batch(sys.argv[1],'dates')
mt=batch(sys.argv[2],'versions')
now=datetime.datetime.now().astimezone()
out=root/('result_'+now.strftime('%Y%m%d%H%M%S%f'))
out.mkdir(exist_ok=False)
print(out.name,flush=True)
inputs={}
def save(x,name):
    path=out/(name+'.csv')
    data=x.to_csv(index=False,date_format='%Y-%m-%d',lineterminator='\n')
    path.write_text(data,encoding='utf-8-sig',newline='')
    check(path.read_text('utf-8-sig')==data and text_csv(path).shape==x.shape,name)
def gitfile(ver,name):
    data=gitbytes(ver,'Code/机器学习-lpc-'+name+'.csv')
    inputs[ver[:7]+name]=digest(data)
    x=text_csv(io.BytesIO(data)).rename(columns={'listed_co_id':'company_id','dt':'score_date'})
    x['year']=x.year.astype(int)
    x['score_date']=pd.to_datetime(x.score_date)
    return x
K=['window','split','company_id','year','score_date']
old=pd.read_parquet(dt/'01_predictions.parquet')
old=old.merge(gitfile(CURRENT,'预测分数')[K+['label']],on=K,validate='1:1')
new=gitfile(rev,'预测分数')[K+['label']]
new['new_row']=np.arange(len(new))+2
compare=old.merge(new,on=K,how='outer',validate='1:1',indicator=True,suffixes=('','_new'))
check(not compare._merge.eq('right_only').any(),'新键')
lost=compare[compare._merge=='left_only'].copy()
q=compare[compare._merge=='both'].sort_values('new_row').copy()
check(len(old)==61388 and len(q)==61343 and q.label.eq(q.label_new).all(),'分组或标签发生其他变化')
bad=gitfile(rev,'样本异常清单')
r=lost.merge(bad[K+['symbol','timing_status','listing_date','delist_date']],on=K+['symbol'],
             how='outer',indicator='match',validate='1:1')
check(len(r)==45 and r.match.eq('both').all(),'异常表不符')
check(((pd.to_datetime(r.listing_date)>r.score_date)|(pd.to_datetime(r.delist_date)<=r.score_date)).all(),'异常时点')
save(r,'removed_45')
wide=gitfile(rev,'宽口径测试预测')
wk=['window','company_id','score_date','symbol','year','label']
check(wide.groupby(wk).model.nunique().eq(6).all() and wide.model.nunique()==6,'模型集合')
unique(wide,wk+['model'])
check(wide.merge(q[q.split=='test'][wk],on=wk,how='outer',validate='m:1',indicator=True)._merge.eq('both').all(),'宽表')
raw=mid('input_dates')
ann=raw[pd.to_numeric(raw.Reptyp)==4].copy()
check(ann.Accper.str.endswith('12-31').all() and ann.Stkcd.str.fullmatch(r'\d{6}').all(),'原日期')
ann['symbol']=ann.Stkcd
ann['year']=pd.to_datetime(ann.Accper).dt.year
ann['ann']=pd.to_datetime(ann.Annodt)
check((ann.ann.dt.year==ann.year+1).all(),'跨期')
unique(ann,KEY)
anti=text_csv(dt/'01_date_unmatched.csv')
check(anti[anti._merge=='right_only'].report_date.str[:4].astype(int).lt(2012).all(),'右差集')
f=mid('financial').sort_values('bs_row')
p=mid('review_panel')
all3=f[f.inc_matched & f.cf_matched].copy()
roster=mid('input_roster').sort_values('EndDate')
roster['symbol']=roster.Symbol.str.zfill(6)
roster['company_id']=roster.ListedCoID.astype(str)
mapping=roster[['symbol','company_id']].drop_duplicates()
unique(mapping,['symbol'])
model=f.drop(columns='company_id').merge(mapping,on='symbol',validate='m:1')
model['multi']=model.duplicated(ID,keep=False)
model=model.drop_duplicates(ID).merge(roster.drop_duplicates('company_id',keep='last')[
    ['company_id','symbol','IndustryCode']].rename(columns={'symbol':'latest'}),on='company_id',validate='m:1')
def board(s):
    return np.select([s.str.startswith(('600','601','603','605','000','001','002','003')),
                       s.str.startswith(('300','301')),s.str.startswith('688')],['主板','创业板','科创板'],'其他')
model['board']=board(model.latest)
team=model[(model.board!='其他')&~model.IndustryCode.fillna('').str.startswith('J')].copy()
print('建模表',len(team),team.company_id.nunique(),team.groupby('board').size().to_dict())
scope=team.merge(p[ID+['symbol']],on=ID,how='outer',indicator=True,validate='1:1',suffixes=('','_panel'))
save(scope.groupby(['_merge','board'],observed=True,dropna=False).size().reset_index(name='rows'),'scope_compare')
save(team.groupby(['board','year']).size().reset_index(name='rows'),'team_by_year')
f['multi']=f.company_id.notna() & f.duplicated(ID,False)
firms=mid('clean_firms')[['symbol','listed_on','exit_on','firms_row']]
market=mid('clean_market')[['symbol','market_listed_on','market_exit_on','market_row']]
q['new_row']=q.new_row.astype(int)
q['split']=q.split.astype(str)
frames=[]
for label,x in [('三表交集',all3),('个人底表',p),('修复前',old),('修复后',q),('队友建模表',team)]:
    pred=label in ['修复前','修复后']
    byid=pred or label=='队友建模表'
    cols=['bs_row','inc_row','cf_row','dates_row','symbol','year','company_id','published_on','timing','score_date']
    extra=['split','window','pred_row'] if pred else []
    if label=='修复后':extra+=['new_row']
    a=x[cols+extra].copy()
    if not pred:a['split']=a['window']='无'
    a=a.merge(ann[KEY+['ann','Sctcd']],how='left',on=KEY,validate='m:1')
    check(a.ann.fillna('1900-01-01').eq(a.published_on.fillna('1900-01-01')).all(),'原始公布日')
    a['scope']=label
    a['score_year']=a.score_date.dt.year
    a['market']=a.Sctcd.map({'1':'沪','2':'深','3':'北'}).fillna('地区码缺失')
    a['gap_days']=(a.published_on-a.score_date).dt.days.astype('Int64')
    a['strict']=a.published_on.lt(a.score_date)
    a['day_end']=a.published_on.le(a.score_date)
    check(a.timing.eq(np.select([a.strict,a.day_end,a.ann.isna()],['早于','当日','未匹配'],'晚于')).all(),'分类')
    a=a.merge(f[KEY+['listed_on','roster_row','total_assets']],on=KEY,how='left',validate='m:1')
    src=model if byid else f
    keys=ID if byid else KEY
    a=a.merge(src[KEY+['company_id','multi','bs_row']],on=KEY+['company_id','bs_row'],how='left',validate='m:1')
    check(a.multi.notna().all(),'主体代码重建')
    before=a.total_assets.sum()
    a=a.merge(firms,on=['symbol','listed_on'],how='left',validate='m:1').merge(market,on='symbol',how='left',validate='m:1')
    a['no_roster']=a.roster_row.isna()
    a['no_firm_match']=a.firms_row.isna()
    a['no_market']=a.market_row.isna()
    a['listed_diff']=a.listed_on.notna() & a.market_listed_on.notna() & a.listed_on.ne(a.market_listed_on)
    a['not_listed']=a.listed_on.gt(a.score_date)|a.market_listed_on.gt(a.score_date)
    a['exited']=a.exit_on.le(a.score_date)|a.market_exit_on.le(a.score_date)
    a['id_check']=a.multi|a.no_roster|a.listed_diff|a.not_listed|a.exited|a.no_firm_match
    a['joint']=a.timing.mask(a.id_check,'身份区间待查')
    prev=src[KEY+['company_id','published_on','timing','roster_row','multi','bs_row']].copy()
    prev.year+=1
    prev=prev.rename(columns={k:'prev_'+k for k in prev if k not in keys})
    a=a.merge(prev,on=keys,how='left',validate='m:1')
    a['prev_timing']=a.prev_timing.fillna('缺期')
    a['prev_issue']=a.prev_bs_row.notna() & (a.prev_roster_row.isna()|a.no_roster|a.prev_multi.eq(True))
    if byid:
        a['changed']=a.prev_symbol.ne(a.symbol).fillna(False) & a.prev_bs_row.notna()
    else:
        a['changed']=False
        a['prev_issue']|=a.prev_company_id.ne(a.company_id).fillna(False)
    a['prev_late_now']=a.prev_published_on.ge(a.score_date)
    check(len(a)==len(x) and before==a.total_assets.sum(),'金额合计或行数')
    for name in cols:
        pd.testing.assert_series_equal(a[name],x[name].reset_index(drop=True),check_dtype=False,check_exact=True)
    frames.append(a.drop(columns=['ann','total_assets']))
full=pd.concat(frames,ignore_index=True)
for c in [c for c in full if c.endswith('_row')]:full[c]=full[c].astype('Int64')
flags=['strict','day_end','multi','no_roster','listed_diff','no_firm_match','no_market','not_listed','exited','id_check','prev_issue','changed','prev_late_now']
flags+=['n']
full['n']=1
for col in ['timing','joint','prev_timing']:
    for state in full[col].unique():
        v=col+'_'+state
        flags.append(v)
        full[v]=full[col].eq(state).astype(int)
for fields,title in [(['scope'],'date_totals'),(['scope','window','split'],'date_splits'),
                     (['scope','window','split','score_year','market'],'date_coverage')]:
    t=full.groupby(fields,dropna=False)[flags].sum().reset_index()
    for col in ['timing','joint','prev_timing']:
        check((t.filter(regex='^'+col+'_').sum(axis=1)==t.n).all(),col)
    save(t,title)
    if title=='date_totals':print(t.to_string(index=False))
save(full[~full.strict | full.id_check | full.prev_timing.ne('早于') | full.prev_issue | full.changed],'date_exceptions')
save(full[full.timing.eq('未匹配')].groupby(['scope',full.symbol.str[:3].rename('prefix'),'not_listed','no_roster','multi']).size().reset_index(name='n'),'missing_breakdown')
private=base/'local/phase1'
def localfile(name):
    file=private/name
    inputs[name]=digest(file.read_bytes())
    return pd.read_parquet(file) if name.endswith('parquet') else text_csv(file)
docs=localfile('tables/02_doc_evidence.csv')
docs.year=docs.year.astype(int)
trail=localfile('audit/02_amount_trail.csv')
unique(docs,KEY)
unique(trail,['doc_id','variable'])
check(set(trail.doc_id)==set(docs.doc_id) and trail.groupby('doc_id').size().eq(8).all(),'八项证据')
diff=trail.result.eq('差异待核')
check(trail[diff].groupby('doc_id').size().reindex(docs.doc_id,fill_value=0).tolist()==docs.differences.astype(int).tolist(),'差异定位')
check((len(trail),diff.sum(),trail.loc[diff,'doc_id'].nunique(),trail.loc[diff,'symbol'].nunique())==(272,24,5,4),'原件对比')
save(trail.groupby(['table','result']).size().reset_index(name='cells'),'amount_check')
pd0=localfile('audit/02_panel.parquet')
pending=p[p.strict_time].merge(pd0[KEY+['doc_id']],on=KEY,validate='1:1')
pending=pending[pending.doc_id.fillna('').eq('')]
check(len(pending)==26156,'未查首版')
events=[]
evidence=[]
for tag,table in [('bs','FS_Combas'),('inc','FS_Comins'),('cf','FS_Comscfd')]:
    z=text_csv(mt/(tag+'_meta.csv')).rename(columns={'stkcd':'symbol'})
    z['year']=pd.to_datetime(z.accper).dt.year
    unique(z,KEY)
    z['table']=table
    z['marked']=pd.to_numeric(z.if_correct).eq(1)
    z['conflict']=z.marked.ne(z.declare_date.ne(''))|~pd.to_numeric(z.if_correct).isin([0,1])
    z['date_text']=z.declare_date.str.split(',')
    z=z.explode('date_text').merge(ann[KEY+['ann']],on=KEY,how='left',validate='m:1')
    z['date']=pd.to_datetime(z.date_text,format='%Y-%m-%d',errors='coerce')
    z['score_date']=pd.to_datetime((z.year+1).astype(str)+'-04-30')
    z['invalid']=z.date_text.ne('') & z.date.isna()
    z['before_ann']=z.date.lt(z.ann)
    z['unknown_ann']=z.date.notna() & z.ann.isna()
    z['unknown']=z.date.isna() & (z.marked|z.invalid)
    for col,cond in [('pre',z.date.lt(z.score_date)),('on_day',z.date.eq(z.score_date)),('post',z.date.gt(z.score_date))]:
        z[col]=cond
    events.append(z)
    a=trail[trail.table.eq(tag)]
    evidence.append([table,z.xlsx_row.nunique(),z.conflict.sum(),z.invalid.sum(),a.result.eq('金额相符').sum(),
        a.result.eq('差异待核').sum(),a.result.eq('同额但未编合并表').sum(),
        '年末 A 键、更正标记和日期与精简表一致，年末 A 每键一行，未见版本编号或首发金额列',
        '2023 产品手册 3.1、3.50 未证实此表覆盖更新、保留旧值或能按时点回取',
        '2012—2025；首版和评分日金额均不能仅凭本批次识别。学校子表权限未核实'])
save(pd.DataFrame(evidence,columns=['table','annual_A','flag_date_conflicts_expanded','invalid_dates','matched','different','no_consolidation','export','documentation','verdict']),'version_evidence')
ev=pd.concat(events,ignore_index=True)
ev['repeat']=ev.duplicated(KEY+['table','date']) & ev.date.notna()
save(ev[ev.marked|ev.date_text.ne('')|ev.conflict],'revision_timing')
marks=['marked','conflict','invalid','before_ann','unknown_ann','unknown','pre','on_day','post','repeat']
c=ev.groupby(KEY)[marks].max()
c['latest']=ev.groupby(KEY).date.max()
c['occurrences']=ev.groupby(KEY).date.count()
c['distinct_dates']=ev.groupby(KEY).date.nunique()
c['latest_before_ann']=c.latest.lt(ev.groupby(KEY).ann.max())
c['latest_post']=c.latest.gt(ev.groupby(KEY).score_date.max())
c['latest_same']=c.latest.eq(ev.groupby(KEY).score_date.max())
save(c.reset_index(),'revision_union')
for table,sub in ev.groupby('table'):
    temp=sub.groupby(KEY)[marks].max()
    temp['distinct_dates']=sub.groupby(KEY).date.nunique()
    temp['occurrences']=sub.groupby(KEY).date.count()
    save(temp.sum().to_frame().T.assign(table=table,annual=len(temp)),'counts_'+table)
summary=[]
version=[]
pred=None
for label,filename in [('三表交集','all_calendar'),('个人底表','panel_calendar'),('队友建模表','team_calendar'),('修复后','timing_rules'),('严格待查','')]:
    part=full[full.scope.eq(label)] if filename else pending
    u=part.merge(c.reset_index(),on=KEY,validate='m:1',how='left')
    check(u.marked.notna().all(),'更正键')
    totals=u[marks+['latest_before_ann','latest_post','latest_same','occurrences','distinct_dates']].sum().to_dict()
    summary.append(dict(scope=label,n=len(u),**totals))
    if not filename:
        check([totals[i] for i in ['marked','before_ann','latest_before_ann']]==[7224,177,86],'既有核查')
        continue
    u=u.merge(docs[KEY+['doc_id','indexed_on','catalog_first','consolidated','differences']],how='left',on=KEY,validate='m:1')
    traced=u.catalog_first.eq('True') & u.consolidated.eq('True') & pd.to_datetime(u.indexed_on).eq(u.published_on)
    for test in ['strict','day_end']:
        passed=u[test]
        verified=passed & traced
        same=verified & u.differences.eq('0')
        version.append([label,test,len(u),passed.sum(),verified.sum(),same.sum(),(verified&~same).sum(),
                        (passed&~traced).sum(),(~passed).sum(),(passed&u.id_check).sum(),(passed&u.post).sum()])
    keep=['symbol','year','company_id','score_date','published_on','timing','gap_days','strict','day_end','dates_row',
        'id_check','multi','no_roster','listed_diff','no_firm_match','no_market','not_listed','exited',
        'prev_published_on','prev_timing','prev_issue','changed','prev_late_now']
    if label=='修复后':keep=['window','split','pred_row','new_row']+keep
    data=u[keep].rename(columns={'company_id':'listed_co_id','score_date':'dt'})
    for test in ['strict','day_end']:
        data['screen_'+test]=data[test]&~data.id_check
    save(data,filename)
    if label=='修复后':
        pred=data
        for status,name,n in [('晚于','late_183',183),('当日','same_day_2565',2565)]:
            v=data[data.timing==status]
            check(len(v)==n,name)
            save(v,name)
            print(status,len(v.drop_duplicates(['listed_co_id','year'])),v.gap_days.min(),v.gap_days.max())
        save(data[data.split.eq('test')&data.timing.eq('晚于')],'test_late')
for items,cols,name in [(summary,None,'revision_counts'),(version,['scope','rule','n','date_ok','first_consolidated','same_8','diff_8','unverified','date_fail','date_ok_id_warning','date_ok_post'],'version_cross')]:
    t=pd.DataFrame(items,columns=cols)
    save(t,name)
    print(t.to_string(index=False))
w=localfile('audit/04_windows.parquet')
a=w[w.before_risk & w.day_end_time & w.w2_end.le('2025-12-30')].copy()
check(not (a.w1_hit & a.w2_hit).any(),'首次互斥')
a['score_year']=a.score_date.dt.year
t=a.groupby('score_year').agg(start=('symbol','size'),first=('w1_hit','sum'),second=('w2_hit','sum'),exit_flag=('exit_documented','sum'),dispute=('disputed','sum')).reset_index()
t['minus_first_only']=t.start-t['first']
save(t,'w2_illustration')
print(t.tail(2))
from apply_dates import attach
for kind,file,x in [('pred','timing_rules',text_csv(io.BytesIO(gitbytes(rev,'Code/机器学习-lpc-预测分数.csv')))),
                    ('team','team_calendar',team),('panel','panel_calendar',p)]:
    if kind!='pred':
        x=x[ID+['symbol','score_date']].rename(columns={'company_id':'listed_co_id','score_date':'dt'}).astype(str).reset_index(drop=True)
    rule=text_csv(out/(file+'.csv'))
    linked=attach(x,rule,kind)
    print(kind,len(linked),'键与原列通过')
    for col in ['year','listed_co_id']:
        bad=x.copy()
        bad.loc[0,col]='9999'
        try:attach(bad,rule,kind)
        except ValueError:pass
        else:raise AssertionError('错误键未检出')
m={'time':now.isoformat(),'rev':rev,'prior':CURRENT,'inputs':inputs,'dates':dt.name,'versions':mt.name,
   'scripts':{i.name:digest(i.read_bytes()) for i in Path(__file__).parent.glob('*.py')},
   'files':{i.name:digest(i.read_bytes()) for i in sorted(out.glob('*.csv'))}}
(out/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf8')
print('完成',len(m['files']))
