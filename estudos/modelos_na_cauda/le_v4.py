import os, pickle, numpy as np
A=os.path.dirname(os.path.abspath(__file__)); d=pickle.load(open(os.path.join(A,"v4_out.pkl"),"rb")); S,M,C=d["S"],d["M"],d["comb"]
mu,sd=S["dif"].mean(0),S["dif"].std(0,ddof=1); z=(M["dif"]-mu)/sd; Z=(S["dif"]-mu)/sd
p={n:(1+(S[n]>=M[n]).sum(0))/501 for n in ("dif","acu","vexc","kexc","kraz","vraz")}
mxe=np.where(S["fala"]>=.5,Z,-99).max(1); mxl=Z.max(1)
print("fala",M["fala"].min().round(3),M["fala"].max().round(3),"exige n",(M["fala"]>=.5).sum())
for c in np.argsort(-z)[:8]: print(C[c],"z",z[c].round(2),"dif",(100*M["dif"][c]).round(1),"acaso",(100*mu[c]).round(1),"p",p["dif"][c].round(3),"pdesc l",((1+(mxl>=z[c]).sum())/501).round(3),"e",((1+(mxe>=z[c]).sum())/501).round(3) if M["fala"][c]>=.5 else None,"fala",M["fala"][c].round(2),"divs",(100*M["difdiv"][c]).round(1),"acu",(100*M["acu"][c]).round(1),"p",p["acu"][c].round(3))
print("dif: média",(100*M["dif"]).mean().round(2),"0 a +1:",((M["dif"]>=0)&(M["dif"]<=.01)).sum(),">+3:",(M["dif"]>.03).sum(),"positivas",(M["dif"]>0).sum(),"mín",(100*M["dif"].min()).round(1),"máx",(100*M["dif"].max()).round(1))
print("acu abaixo da v4:",(M["acu"]<0).sum(),"p dif<5%:",(p["dif"]<.05).sum(),"p mín",p["dif"].min().round(3),"p acu<5%",(p["acu"]<.05).sum())
print("ordem livre = exige?", [int(x) for x in np.argsort(-z) if M["fala"][x]>=.5]==[int(x) for x in np.argsort(-z)])
for w in range(9):
    c=w*7; R=d["real"][C[c][0],C[c][1],C[c][2]]
    print("média",C[c][2],"v4 exc",(100*M["vexc"][c]).round(1),"acaso",(100*S["vexc"][:,c].mean()).round(1),"p",p["vexc"][c].round(3),"precisão v4",(100*R["y"].mean()).round(1),"dias",len(R["y"]),"raz v4",M["vraz"][c].round(3),"p",p["vraz"][c].round(3),"papéis por div",[x["papeis"] for x in R["inf"]])
print("raz KNN>v4",(M["kraz"]>M["vraz"]).sum())
