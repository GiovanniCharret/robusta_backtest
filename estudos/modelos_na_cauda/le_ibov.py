import os,pickle,numpy as np
A=os.path.dirname(os.path.abspath(__file__)); d=pickle.load(open(os.path.join(A,"ibov_out.pkl"),"rb")); S,L,real=d["S"],d["L"],d["real"]
ks=list(L); V=np.array([[s[k] for k in ks] for s in S]); r=np.array([L[k] for k in ks])
mu,sd=np.nanmean(V,0),np.nanstd(V,0,ddof=1); z=(r-mu)/sd; Z=(V-mu)/sd
mod=[i for i,k in enumerate(ks) if k[1] not in("regua",) and k[2]!="acu"]
mx=np.nanmax(Z[:,mod],1)
for i,k in enumerate(ks):
    p=(1+(V[:,i]>=r[i]).sum())/(1+(~np.isnan(V[:,i])).sum())
    pd_=(1+(mx>=z[i]).sum())/501 if i in mod else None
    print(k,"real",round(100*r[i],1),"acaso",round(100*mu[i],1),"dp",round(100*sd[i],1),"p",round(p,3),"desc",pd_ and round(pd_,3))
for h in (20,45):
    for i in range(5):
        R=real[h,i]; print(h,i,"dias",len(R["y"]),"base",R["y"].mean().round(3),{g:(int(R[g].sum()),round(float(R["y"][R[g]].mean()),3) if R[g].any() else None) for g in ("d0","d1","d2","zona")})
