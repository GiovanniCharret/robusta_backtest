import os, pickle, numpy as np
A=os.path.dirname(os.path.abspath(__file__))
d=pickle.load(open(os.path.join(A,"grade_out.pkl"),"rb")); S,M,C=d["S"],d["M"],d["comb"]
mu,sd=S["dif"].mean(0),S["dif"].std(0,ddof=1)
print("sd min",sd.min(),"nan",np.isnan(S["dif"]).sum())
z=(M["dif"]-mu)/sd; Z=(S["dif"]-mu)/sd
p=(1+(S["dif"]>=M["dif"]).sum(0))/501
for nome,ok,OK in (("exige",M["fala"]>=.5,S["fala"]>=.5),("livre",np.ones(630,bool),np.ones_like(S["fala"],bool))):
    mx=np.where(OK,Z,-9).max(1); o=np.argsort(-np.where(ok,z,-9))[:10]
    print(nome,ok.sum(),"max acaso mediana",np.median(mx).round(2),"p95",np.percentile(mx,95).round(2))
    for c in o: print(C[c],"z",z[c].round(2),"dif",(100*M["dif"][c]).round(1),"p",p[c].round(4),"pdesc",((1+(mx>=z[c]).sum())/501).round(3),"fala",M["fala"][c].round(2),"divs",(100*M["difdiv"][c]).round(1),"acu",(100*M["acu"][c]).round(1),"v3exc",(100*M["vexc"][c]).round(1),"kexc",(100*M["kexc"][c]).round(1),"acaso",(100*mu[c]).round(1))
print("z por k/h/q/w: média")
a=np.array([x for x in C],float)
for i,n in enumerate(("h","q","w","k")): print(n,{v:(z[a[:,i]==v].mean().round(2),(100*M["dif"][a[:,i]==v]).mean().round(2)) for v in np.unique(a[:,i])})
for q in (.025,.05): c=C.index((15,q,90,5)); print("90/15/5",q,(100*M["dif"][c]).round(2),p[c],z[c].round(2))
k5=a[:,3]==5; print("k5 dentro de 2:",(np.abs(M["dif"][k5])<.02).mean(),"p<5%:",(p<.05).sum(),"esperado 31.5; acaso dist:",np.percentile([((Z>=np.percentile(Z,95,axis=0)).sum(1))],[50,95]),"acu>0",(M["acu"]>0).sum(),"dif>0",(M["dif"]>0).sum())
print("CAP v3>KNN",(M["vraz"]>M["kraz"]).sum(), "kraz p<5%",(((1+(S["kraz"]>=M["kraz"]).sum(0))/501)<.05).sum(),"vraz",(((1+(S["vraz"]>=M["vraz"]).sum(0))/501)<.05).sum()//7)
v=(1+(S["vexc"]>=M["vexc"]).sum(0))/501; print("v3 exc p<5%",(v[::7]<.05).sum(),"de 90")
