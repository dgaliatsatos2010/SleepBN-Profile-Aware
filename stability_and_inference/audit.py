from bn import *
from collections import Counter
rng=np.random.default_rng(20261127)
T=[C.index('Sleep Disorder'),C.index('Stress Level')]
groups=pd.factorize(pd.MultiIndex.from_frame(D.drop(columns=[C[t] for t in T])))[0]
base=learn(X,T[0],'HC'); edges=lambda p:{tuple(sorted((i,j))) for j,pa in enumerate(p) for i in pa}
e0=edges(base); freq=Counter(); sim=[]
for b in range(50):
 ids=np.concatenate([np.flatnonzero(groups==g) for g in rng.choice(np.unique(groups),len(set(groups)),replace=True)])
 e=edges(learn(X[ids],T[0],'HC'));freq.update(e);sim.append([b,len(e),len(e&e0)/len(e|e0)])
pd.DataFrame(sim,columns=['replicate','edges','jaccard']).to_csv(P/'bootstrap_structure.csv',index=False)
pd.DataFrame([(C[i],C[j],freq[i,j]/50,(i,j) in e0) for i,j in it.combinations(range(d),2)],columns=['node1','node2','frequency','reference']).to_csv(P/'bootstrap_edges.csv',index=False)
p=pd.read_csv(P/'joint_predictions.csv',keep_default_na=False);p=p[p.target=='joint']; out=[]
for mode in ['row','group']:
 q=p[p['mode']==mode].pivot(index='row',columns='method',values='predicted').sort_index(); y=p[(p['mode']==mode)&(p.method=='HC_joint')].sort_values('row').actual.to_numpy(); assert len(y)==374
 a=q.to_numpy()==y[:,None]; draws=[]
 for b in range(2000):
  ids=np.concatenate([np.flatnonzero(groups==g) for g in rng.choice(np.unique(groups),len(set(groups)),replace=True)]);draws.append(a[ids].mean(0))
 z=np.array(draws)
 for j,m in enumerate(q.columns):out.append([mode,m,a[:,j].mean(),*np.quantile(z[:,j],[.025,.975])])
 for m in ['LR_joint','RF_joint']:
  j=q.columns.get_loc('HC_joint');k=q.columns.get_loc(m);out.append([mode,'HC minus '+m,(a[:,j].astype(float)-a[:,k]).mean(),*np.quantile(z[:,j]-z[:,k],[.025,.975])])
pd.DataFrame(out,columns=['mode','method','estimate','lo','hi']).to_csv(P/'conditional_intervals.csv',index=False)
print(pd.DataFrame(sim).describe()); print(pd.DataFrame(out))
