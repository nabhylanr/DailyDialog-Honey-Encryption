import pandas as pd, numpy as np
from scipy.stats import rankdata
U='outputs/'  # run from the repo root
t1=pd.read_csv(U+'security/scores.csv'); t1['T']='T=1'
ts=pd.concat([pd.read_csv(U+'temperature/security/scores.csv'),pd.read_csv(U+'temperature/security_a1a3/scores.csv')]); ts['T']='T*'
d=pd.concat([t1,ts]); rng=np.random.default_rng(0); B=2000
def auc(y,s):
    r=rankdata(s); n1=y.sum(); n0=len(y)-n1
    return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
def metrics(y,s):
    p=(s>=0.5).astype(int)
    tpr=p[y==1].mean(); fpr=p[y==0].mean()
    ba=(tpr+(1-fpr))/2
    # max Youden (upper bound, threshold chosen on test)
    o=np.argsort(-s); ys=y[o]; tp=np.cumsum(ys)/ys.sum(); fp=np.cumsum(1-ys)/(1-ys).sum()
    return auc(y,s), ba, tpr-fpr, np.max(tp-fp)
rows=[]
for (T,turns,scheme),g in d.groupby(['T','turns','scheme']):
    y=(g.kind!='real').astype(int).values
    for a in ['S1','S2','S4']:
        s=g[a].values; m=metrics(y,s)
        i1=np.where(y==1)[0]; i0=np.where(y==0)[0]; bs=[]
        for b in range(B):
            idx=np.concatenate([rng.choice(i1,len(i1)),rng.choice(i0,len(i0))])
            bs.append(metrics(y[idx],s[idx]))
        bs=np.array(bs); lo=np.percentile(bs,2.5,0); hi=np.percentile(bs,97.5,0)
        rows.append(dict(T=T,turns=turns,scheme=scheme,attacker=a,auc=m[0],auc_lo=lo[0],auc_hi=hi[0],ba=m[1],ba_lo=lo[1],ba_hi=hi[1],adv=m[2],adv_lo=lo[2],adv_hi=hi[2],adv_max=m[3]))
r=pd.DataFrame(rows); r.to_csv('outputs/security/adversarial_advantage.csv',index=False)
pd.set_option('display.width',250)
for (T,turns),g in r.groupby(['T','turns']):
    print('=====',T,turns)
    for _,x in g.iterrows():
        print(f"{x.scheme} {x.attacker} AUC {x.auc:.3f} [{x.auc_lo:.3f},{x.auc_hi:.3f}]  BA {x.ba:.3f} [{x.ba_lo:.3f},{x.ba_hi:.3f}]  Adv {x.adv:.3f} [{x.adv_lo:.3f},{x.adv_hi:.3f}]  maxAdv {x.adv_max:.3f}")
