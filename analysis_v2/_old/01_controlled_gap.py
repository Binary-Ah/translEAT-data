"""RatingLens 재분석: 같은 가게 안에서의 한국어-영어 평점 격차 (가게 고정효과, 군집 표준오차)
실행: python3 analysis_v2/01_controlled_gap.py  (프로젝트 폴더에서)"""
import duckdb, numpy as np, pandas as pd, json
c=duckdb.connect(); c.execute("set memory_limit='1500MB'; set temp_directory='/tmp/duck'")
df=c.sql("""
select r.gmap_id gp, user_id uu,
 rating::double y, (lang_group='ko')::int ko, year(to_timestamp(time/1000)) yr,
 coalesce(m.primary_category,'') cat, length(text_orig) len
from 'reviews_final_th03.parquet' r left join read_csv_auto('place_stats_th03.csv') m using(gmap_id)
where is_restaurant and lang_group in('ko','en') and rating is not null
""").df()
df['p']=pd.factorize(df.gp)[0]; df['u']=pd.factorize(df.uu)[0]; df=df.drop(columns=['gp','uu'])
df['kcat']=df.cat.str.contains('Korean').astype(int)
out={}
out['n']=dict(reviews=len(df),ko=int(df.ko.sum()),places=int(df.p.nunique()),
  places_with_ko=int(df[df.ko==1].p.nunique()),korean_cuisine_places=int(df[df.kcat==1].p.nunique()),
  ko_in_korean=int((df.ko&df.kcat).sum()),ko_in_other=int((df.ko&(1-df.kcat)).sum()))
def demean(v,g):
    s=np.bincount(g,weights=v); n=np.bincount(g); return v-(s/n)[g]
def fe_ols(d,xcols,groups,cluster):
    y=d.y.values.astype(float); X=d[xcols].values.astype(float)
    for _ in range(30 if len(groups)>1 else 1):
        for g in groups:
            gi=d[g].values; y=demean(y,gi); X=np.column_stack([demean(X[:,j],gi) for j in range(X.shape[1])])
    XtX=np.linalg.inv(X.T@X); b=XtX@X.T@y; e=y-X@b
    cl=d[cluster].values; G=cl.max()+1
    S=np.column_stack([np.bincount(cl,weights=X[:,j]*e,minlength=G) for j in range(X.shape[1])])
    V=XtX@(S.T@S)@XtX; se=np.sqrt(np.diag(V))
    return {k:dict(b=round(float(bb),4),se=round(float(s),4),ci=[round(float(bb-1.96*s),4),round(float(bb+1.96*s),4)]) for k,bb,s in zip(xcols,b,se)}
# M0 pooled
m_ko=df[df.ko==1].y.mean(); m_en=df[df.ko==0].y.mean(); out['M0_pooled_gap']=round(m_ko-m_en,4)
# M1 place FE
out['M1_placeFE']=fe_ols(df,['ko'],['p'],'p')
# M2 place FE + year FE
df['yrc']=(df.yr-df.yr.min()).astype(int)
out['M2_placeFE_yearFE']=fe_ols(df,['ko'],['p','yrc'],'p')
# M3 interaction: insider (Korean cuisine)
df['ko_k']=df.ko*df.kcat
out['M3_placeFE_yearFE_interaction']=fe_ols(df,['ko','ko_k'],['p','yrc'],'p')
# M4 user FE + place FE (bilingual identification), cluster by user
out['M4_userFE_placeFE']=fe_ols(df,['ko'],['u','p'],'u')
out['M5_userFE_placeFE_interaction']=fe_ols(df,['ko','ko_k'],['u','p'],'u')
# JSD of rating distributions
def jsd(a,b):
    a=a/a.sum(); b=b/b.sum(); m=(a+b)/2
    kl=lambda p,q: np.sum(np.where(p>0,p*np.log2(p/q),0)); return float((kl(a,m)+kl(b,m))/2)
dist=lambda d: np.bincount(d.y.astype(int),minlength=6)[1:].astype(float)
for nm,k in [('korean_cuisine',1),('other_cuisine',0)]:
    s=df[df.kcat==k]; a,b=dist(s[s.ko==1]),dist(s[s.ko==0])
    out['dist_'+nm]=dict(ko=(a/a.sum()).round(3).tolist(),en=(b/b.sum()).round(3).tolist(),jsd=round(jsd(a,b),4),
       ko_mean=round(s[s.ko==1].y.mean(),3),en_mean=round(s[s.ko==0].y.mean(),3))
# bootstrap JSD difference by place
rng=np.random.default_rng(0)
cnt=df.groupby(['p','kcat','ko','y']).size().unstack(fill_value=0).reindex(columns=[1.,2.,3.,4.,5.],fill_value=0)
def jd(k,ps):
    sub=cnt.xs(k,level='kcat'); A=sub.xs(1,level='ko').reindex(ps).fillna(0).values.sum(0); B=sub.xs(0,level='ko').reindex(ps).fillna(0).values.sum(0); return jsd(A,B)
pk=df[df.kcat==1].p.unique(); po=df[df.kcat==0].p.unique(); diffs=[]
for _ in range(300):
    diffs.append(jd(1,rng.choice(pk,len(pk)))-jd(0,rng.choice(po,len(po))))
out['jsd_diff_boot_ci']=[round(float(np.percentile(diffs,2.5)),4),round(float(np.percentile(diffs,97.5)),4)]
# bilingual users
bi=df.groupby('u').ko.agg(['min','max']); out['bilingual_users']=int(((bi['min']==0)&(bi['max']==1)).sum())
# text length
out['median_len']={'ko':float(df[df.ko==1].len.median()),'en':float(df[df.ko==0].len.median())}
json.dump(out,open('analysis_v2/results_controlled_gap.json','w'),ensure_ascii=False,indent=1); print(json.dumps(out,ensure_ascii=False,indent=1))
