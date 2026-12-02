import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from run_experiments import load_data, dirichlet_partition, DROP_COLS
import sys
P=sys.argv[1] if len(sys.argv)>1 else r'.\data\UNSW_NB15_training-set.csv'
def load_cat(path,max_rows=20000,seed=0):
    df=pd.read_csv(path,low_memory=False); df.columns=[c.strip() for c in df.columns]
    df=df.sample(max_rows,random_state=seed).reset_index(drop=True)
    X=df.drop(columns=['label']+[c for c in DROP_COLS if c in df.columns])
    X=pd.get_dummies(X,dtype=float).replace([np.inf,-np.inf],np.nan)
    keep=X.notna().all(axis=1).values
    return df['attack_cat'].astype(str).str.strip().values[keep]
if __name__=='__main__':
  X,y=load_data(P,'label',20000); cat=load_cat(P)
  assert len(cat)==len(y) and ((cat!='Normal')==(y==1)).all()
  cats=sorted(set(cat)-{'Normal'})
  print('subset counts',pd.Series(cat).value_counts().to_dict())
  rows=[]
  for seed in range(5):
      itr,ite=train_test_split(np.arange(len(y)),test_size=0.2,stratify=y,random_state=seed)
      ytr=y[itr]
      for alpha in (100.0,1.0,0.1):
          parts=dirichlet_partition(ytr,5,alpha,np.random.RandomState(seed))
          for i,p in enumerate(parts):
              c=pd.Series(cat[itr][p]).value_counts()
              missing=[k for k in cats if c.get(k,0)==0]
              rows.append(dict(seed=seed,alpha=alpha,node=i,n=len(p),attacks=int((ytr[p]==1).sum()),n_missing=len(missing),missing=';'.join(missing)))
  r=pd.DataFrame(rows); r.to_csv('node_category_coverage.csv',index=False)
  print(r.groupby('alpha').agg(nodes=('node','size'),nodes_missing_any=('n_missing',lambda s:(s>0).sum()),mean_missing=('n_missing','mean')))
  print(r[r.alpha==0.1].sort_values('attacks').head(12).to_string())
