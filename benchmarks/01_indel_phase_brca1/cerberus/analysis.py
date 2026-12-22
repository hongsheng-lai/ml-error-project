"""Cerberus BRCA1 phase: period test on E10 (56 variants x 128 offsets, stitched; f0 and f1 replicate at offsets 0-63).
Score as Borzoi study: mean over kept RNA tracks of logSED/MAD (MAD over offset-0 Pathogenic calls), /MAD of scalar."""
import glob, json, numpy as np, pandas as pd
D="data"; M=pd.concat([pd.read_csv(f"{D}/manifest_core.tsv",sep="\t"),pd.read_csv(f"{D}/manifest_reps.tsv",sep="\t")]).set_index("call_id"); V=pd.read_csv(f"{D}/bench_variants.tsv",sep="\t").set_index("var_idx")
def load(d):
    z=[np.load(f) for f in sorted(glob.glob(f"{d}/shard_*/part_*.npz"))]; return np.concatenate([x["call_id"] for x in z]),np.concatenate([x["logsed"] for x in z]),np.concatenate([x["refsum"] for x in z])
a=[load(f"results/{s}") for s in("core","reps")]; ids,LS,RS=[np.concatenate(x) for x in zip(*a)]; M=M.loc[ids]; tr=pd.read_csv(glob.glob("results/core/shard_*/tracks.tsv")[0],sep="\t").identifier.astype(str).to_numpy()
core=(M.exp=="core")&(M.condition=="offset0")&(M.stitch==1); med=np.median(RS[core.values],0); st=np.array([t[-1] if t[-1] in "+-" else "." for t in tr]); best="+" if np.median(med[st=="+"])>np.median(med[st=="-"]) else "-"
P=core.values&~M.var_idx.map(V.category.astype(str)).str.startswith("Benign").values; mad=lambda x:1.4826*np.median(np.abs(x-np.median(x,0)),0); md=mad(LS[P]); k=((st==best)|(st=="."))&(md>0); s=(LS[:,k]/md[k]).mean(1); s=s/mad(s[P]); M["s"]=s; print("tracks",k.sum(),"strand",best,"n path",P.sum())
pd.DataFrame(dict(call_id=ids,score=s)).to_csv("results/scores.tsv.gz",sep="\t",index=False)
def dy(x):   # dyadic energy: variance of class means mod 2^j not explained by mod 2^(j-1)
    n=len(x); J=int(np.log2(n)); o=np.arange(n); pv=np.full(n,x.mean()); e=[]
    for j in range(1,J+1):
        cm=np.array([x[o%2**j==r].mean() for r in range(2**j)])[o%2**j]; e.append(np.mean((cm-pv)**2)); pv=cm
    return np.array(e)
res={}
for rep,n in((0,128),(1,64)):
    m=M[(M.replicate==rep)&(M.stitch==1)&M.condition.str.match(r"offset\d+$")&(M["shift"]<n)]; W=m.pivot_table(index="var_idx",columns="shift",values="s"); W=W.dropna(); W=W[list(range(n))]; L=V.abs_len_change.reindex(W.index).astype(int); cls=L.map(lambda l:"0 (SNV/MNV)" if l==0 else "odd" if l%2 else "2 mod 4" if l%4==2 else "4 mod 8" if l%8==4 else "0 mod 8"); Es=pd.DataFrame([dy(x) for x in W.values],index=W.index,columns=[f"P{2**j}" for j in range(1,int(np.log2(n))+1)]); Es["cls"]=cls
    print(f"\nfold model {rep}: {len(W)} variants, offsets 0..{n-1}; dyadic energy by period (median, MAD^2 units)"); t=Es.groupby("cls").median(numeric_only=True); t.insert(0,"n",Es.groupby("cls").size()); print(t.round(4).to_string()); res[rep]=t.round(5).to_dict()
    print("total phase var / between-variant var of offset-mean:",{c:round(float(W[cls==c].var(axis=1).median()/W.mean(axis=1).var()),3) for c in sorted(set(cls))})
    if n==128:
        i=W[L>0]; 
        for lag in(1,2,4,8,16,32,64): print("offset o vs o+%d: pooled corr of within-variant deviations %.3f, median |diff| %.4f"%(lag,np.corrcoef((i.sub(i.mean(1),axis=0)).iloc[:,:128-lag].values.ravel(),(i.sub(i.mean(1),axis=0)).iloc[:,lag:].values.ravel())[0,1],np.median(np.abs(i.iloc[:,:128-lag].values-i.iloc[:,lag:].values))))
        from scipy.stats import spearmanr; print("Spearman across indels, offset 0 vs k:",{k2:round(spearmanr(i[0],i[k2])[0],2) for k2 in(1,2,4,8,16,31,32,33,64,96)})
        a=i
    else: 
        r=[np.corrcoef(a.loc[v,list(range(64))]-a.loc[v,list(range(64))].mean(),W.loc[v]-W.loc[v].mean())[0,1] for v in W.index if v in a.index]; print("phase profile correlation fold0 vs fold1: median %.2f"%np.median(r))
json.dump({str(k):v for k,v in res.items()},open("results/phase.json","w"),default=str)
