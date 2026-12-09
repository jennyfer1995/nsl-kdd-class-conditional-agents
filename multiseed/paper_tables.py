import json, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
o="out/"; S=[42,1,2,3,4]
def mets(y,p,pr,task):
    r=dict(acc=accuracy_score(y,p),mf1=f1_score(y,p,average="macro"),wf1=f1_score(y,p,average="weighted"),mcc=matthews_corrcoef(y,p),fpr=np.sum((y==0)&(p!=0))/np.sum(y==0))
    if task==2: r["dr"]=np.sum((y==1)&(p==1))/np.sum(y==1); r["auc"]=roc_auc_score(y,pr[:,1])
    return r
rows=[]
for task in (5,2):
  for s in S:
    z=np.load(f"{o}proba_t{task}_s{s}.npz")
    for sp in ("test","21"):
        y=z["y_test" if sp=="test" else "y_21"]
        P={m.split("__")[0]:z[m] for m in z.files if m.endswith("__"+sp)}
        P["Flat ensemble"]=np.mean([P[m] for m in ("DecisionTree","RandomForest","XGBoost")],0)
        if task==5:
            ks=json.load(open(f"{o}ksel_s{s}.json"))["k_selected"]
            zk=np.load(f"{o}proba_k{ks}_s{s}.npz"); P["Hybrid val-k"]=zk["hyb_"+sp]
            za=np.load(f"{o}proba_k122_s{s}.npz"); P["Hybrid k=all"]=za["hyb_"+sp]; P["Agentic k=all"]=za["v1_"+sp]
        for m,pr in P.items():
            rows.append(dict(task=task,seed=s,split=sp,model=m,**mets(y,pr.argmax(1),pr,task)))
df=pd.DataFrame(rows); df.to_csv(o+"PAPER_all_metrics_per_seed.csv",index=False)
g=df.groupby(["task","split","model"]); m=g.mean(numeric_only=True).drop(columns="seed"); sd=g.std(numeric_only=True).drop(columns="seed")
m.round(4).to_csv(o+"PAPER_mean.csv"); sd.round(4).to_csv(o+"PAPER_sd.csv")
pd.set_option("display.width",250)
print(pd.concat([m.round(4),sd.round(4).add_suffix("_sd")],axis=1).to_string())
