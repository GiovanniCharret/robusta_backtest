import os,pickle,time,warnings,numpy as np,pandas as pd
warnings.filterwarnings("ignore")
import grade_run as g
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
b=pickle.load(open(os.path.join(g.AQUI,"cem_ate2021.pkl"),"rb")); closes={t:v[0] for t,v in b.items()}; aprov={t:{tuple(x) for x in v[1]} for t,v in b.items()}
CAL=pd.DatetimeIndex(sorted(set().union(*[c.index for c in closes.values()])))
# captura (treino, teste) na função de votos, que recebe a cauda ordenada
cap=[]; orig=g.votos
def esp(a,ac,x,k):
    if k==5: cap.append((a.copy(),np.diff(ac),x.copy()))
    return orig(a,ac,x,k)
g.votos=esp
M={"logistica":lambda:LogisticRegression(random_state=0),"bayes":lambda:GaussianNB(),"arvore":lambda:DecisionTreeClassifier(criterion="entropy",random_state=0),
   "floresta":lambda:RandomForestClassifier(10,criterion="entropy",random_state=0),"svm_rbf":lambda:SVC(kernel="rbf",random_state=0),"svm_linear":lambda:SVC(kernel="linear",random_state=0)}
for s in (99001,99002):
    cap.clear(); g.roda(g.falsos(closes,CAL,s),aprov); rng=np.random.default_rng(0)
    print("ajustes por série",len(cap),"treino de",min(len(c[0]) for c in cap),"a",max(len(c[0]) for c in cap))
    for n,f in M.items():
        L=cap if n in("logistica","bayes","arvore") else [cap[i] for i in sorted(rng.choice(len(cap),24,replace=False))]
        t0=time.time(); fala=[];emp=[]
        for a,y,x in L:
            mu,sd=a.mean(),a.std(); m=f().fit(((a-mu)/sd)[:,None],y>.5); fala.append(m.predict(((x-mu)/sd)[:,None]).mean() if len(x) else np.nan)
        dt=(time.time()-t0)/len(L); fala=np.array(fala)
        print(s,n,f"{dt*len(cap):.1f}s por série, {dt*len(cap)*500/3600:.1f} h em 500","| fala média",fala.mean().round(2),"| sempre sobe",(fala>.999).mean().round(2),"| nunca",(fala<.001).mean().round(2),flush=True)
print("alta na cauda de treino >50%:",np.mean([c[1].mean()>.5 for c in cap]).round(2))
