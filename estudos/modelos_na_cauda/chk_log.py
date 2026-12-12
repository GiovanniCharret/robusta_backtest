import pickle,os,numpy as np,ibov
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
close=pickle.load(open(os.path.join(ibov.AQUI,"bvsp.pkl"),"rb"))
z=ibov.escores(close,ibov.JAN,252); import pandas as pd
Z=pd.concat([z[w] for w in ibov.JAN],axis=1).to_numpy(); v=close.to_numpy(); h=20
r=np.full(len(v),np.nan); r[:-h]=v[h:]/v[:-h]-1; ok=~np.isnan(Z).any(1)&~np.isnan(r); idx,X,y=close.index[ok],Z[ok],r[ok]>0
for i,d in enumerate(ibov.DIV):
    tr,te=ibov.divide_por_janela_calendario(idx,d[0],d[1],embargo=h); mu,sd=X[tr].mean(0),X[tr].std(0)
    m=LogisticRegression(random_state=0).fit((X[tr]-mu)/sd,y[tr]); p=m.predict_proba((X[te]-mu)/sd)[:,1]
    f=RandomForestClassifier(10,criterion="entropy",random_state=0).fit((X[tr]-mu)/sd,y[tr])
    print(i,"base treino",y[tr].mean().round(3),"coef (20,50,90,200)",m.coef_.round(2),"prob teste mín/máx",p.min().round(2),p.max().round(2),"avisa",(p>.5).mean().round(2),
          "| floresta acurácia treino",(f.predict((X[tr]-mu)/sd)==y[tr]).mean().round(3),"teste",(f.predict((X[te]-mu)/sd)==y[te]).mean().round(3))
