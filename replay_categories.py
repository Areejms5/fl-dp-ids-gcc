"""Replays FedAvg (no DP) and local-only runs with the original seeds to recover
per-attack-category recall. Checks that F1 matches the saved CSVs exactly."""
import numpy as np, pandas as pd, torch, types
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from run_experiments import load_data, dirichlet_partition, run_federated, Client, make_model, evaluate
import run_experiments as RE
from cat_coverage import load_cat, P
D=""
F=pd.read_csv(D+'results_final.csv'); L=pd.read_csv(D+'results_local_only.csv')
args=types.SimpleNamespace(lr=1.0,lr_dp=None,batch=256,local_epochs=1,rounds=20,clip=1.0,delta=1e-5)
X,y=load_data(P,'label',20000); cat=load_cat(P)
cats=sorted(set(cat)-{'Normal'})
# capture global model from run_federated
cap={}
orig_eval=RE.evaluate
def ev(model,X_,y_):
    cap['m']=model; return orig_eval(model,X_,y_)
RE.evaluate=ev
def preds(m,X_):
    m.eval()
    with torch.no_grad(): return m(X_).argmax(1).numpy()
rows=[]; checks=[]
for seed in range(5):
    itr,ite=train_test_split(np.arange(len(y)),test_size=0.2,stratify=y,random_state=seed)
    Xtr,Xte,ytr,yte=X[itr],X[ite],y[itr],y[ite]
    sc=StandardScaler().fit(Xtr)
    Xtr_t=torch.tensor(sc.transform(Xtr),dtype=torch.float32); Xte_t=torch.tensor(sc.transform(Xte),dtype=torch.float32)
    ytr_t=torch.tensor(ytr,dtype=torch.long); yte_t=torch.tensor(yte,dtype=torch.long)
    cte=cat[ite]; ctr=cat[itr]
    for alpha in (100.0,1.0,0.1):
        parts=dirichlet_partition(ytr,5,alpha,np.random.RandomState(seed))
        res,_=run_federated(parts,Xtr_t,ytr_t,Xte_t,yte_t,args,None,set(),0.0,seed)
        f_csv=F[(F.exp=='fedavg')&(F.seed==seed)&(F.alpha==alpha)].f1.iloc[0]
        checks.append(('fedavg',seed,alpha,None,res['f1'],f_csv))
        pg=preds(cap['m'],Xte_t)
        for i,idx in enumerate(parts):
            torch.manual_seed(seed*1000+i)
            c=Client(Xtr_t[idx],ytr_t[idx],Xtr_t.shape[1],args,None); c.fit(20)
            r=orig_eval(c.model,Xte_t,yte_t)
            l_csv=L[(L.seed==seed)&(L.alpha==alpha)&(L.node==i)].f1.iloc[0]
            checks.append(('local',seed,alpha,i,r['f1'],l_csv))
            pl=preds(c.model,Xte_t)
            have=pd.Series(ctr[idx]).value_counts()
            for k in cats:
                m=cte==k
                rows.append(dict(seed=seed,alpha=alpha,node=i,category=k,in_local_train=int(have.get(k,0)),
                                 n_test=int(m.sum()),local_recall=float(pl[m].mean()) if m.any() else np.nan,
                                 fedavg_recall=float(pg[m].mean()) if m.any() else np.nan,
                                 local_attacks=int((ytr[idx]==1).sum())))
ck=pd.DataFrame(checks,columns=['arm','seed','alpha','node','f1_replay','f1_csv'])
ck['diff']=(ck.f1_replay-ck.f1_csv).abs()
print('max |F1 diff| fedavg',ck[ck.arm=='fedavg']['diff'].max(),' local',ck[ck.arm=='local']['diff'].max())
pd.DataFrame(rows).to_csv('category_recall_replay.csv',index=False); ck.to_csv('replay_checks.csv',index=False)

# ---- summary (nodes missing a category other than Worms)
r=pd.read_csv('category_recall_replay.csv'); r=r[(r.n_test>0)&(r.category!='Worms')]
key=['seed','alpha','node']; r['miss']=r.in_local_train==0
nd=r.groupby(key).agg(miss=('miss','sum'),att=('local_attacks','first'))
A=nd[(nd.miss>0)&(nd.att>0)].index; Z=nd[nd.att==0].index
wa=lambda d,c:(d[c]*d.n_test).sum()/d.n_test.sum()
a=r.set_index(key).loc[A].reset_index(); z=r.set_index(key).loc[Z].reset_index()
print('nodes with attacks but missing a category:',len(A),' nodes with no attacks:',len(Z))
print('missing categories: local %.3f fedavg %.3f' % (wa(a[a.miss],'local_recall'),wa(a[a.miss],'fedavg_recall')))
print('seen categories:    local %.3f fedavg %.3f' % (wa(a[~a.miss],'local_recall'),wa(a[~a.miss],'fedavg_recall')))
print('no-attack nodes:    local %.3f fedavg %.3f' % (wa(z,'local_recall'),wa(z,'fedavg_recall')))
