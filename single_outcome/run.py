import numpy as np,pandas as pd,itertools as it
from scipy.special import gammaln,logsumexp
from scipy.stats import chi2_contingency
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from sklearn.metrics import accuracy_score,f1_score,log_loss,balanced_accuracy_score
from pathlib import Path
P=Path(__file__).parent
D=pd.read_csv(P/'Sleep_data_discretization1.csv',sep=';',keep_default_na=False)
C=list(D); levels=[sorted(D[c].unique()) for c in C]; X=np.column_stack([pd.Categorical(D[c],categories=l).codes for c,l in zip(C,levels)]); R=list(map(len,levels)); d=len(C)
def counts(a,j,pa):
 q=int(np.prod([R[k] for k in pa])); z=np.zeros(len(a),int)
 for k in pa:z=z*R[k]+a[:,k]
 return np.bincount(z*R[j]+a[:,j],minlength=q*R[j]).reshape(q,R[j])
def learn(a,t,m):
 cache={}
 def score(j,pa):
  pa=tuple(sorted(pa)); key=(j,pa)
  if key not in cache:
   n=counts(a,j,pa); q,r=n.shape; b=1/q; c=b/r
   cache[key]=float((gammaln(b)-gammaln(b+n.sum(1))).sum()+(gammaln(c+n)-gammaln(c)).sum())
  return cache[key]
 p=[set() for _ in C]; order=[t]+[j for j in range(d) if j!=t]
 if m in ['NB','TAN']:
  for j in order[1:]:p[j].add(t)
  if m=='TAN':
   seen={order[1]}; unseen=set(order[2:]);
   while unseen:
    # conditional mutual information (empirical)
    def cmi(i,j):
     n=counts(a,j,[t,i]).reshape(R[t],R[i],R[j]); v=n/n.sum(); den=v.sum(2,keepdims=True)*v.sum(1,keepdims=True); num=v*v.sum((1,2),keepdims=True); mask=v>0; return float((v[mask]*np.log(num[mask]/den[mask])).sum())
    i,j=max(it.product(sorted(seen),sorted(unseen)),key=lambda ij:cmi(*ij));p[j].add(i);seen.add(j);unseen.remove(j)
 elif m=='K2':
  for pos,j in enumerate(order):
   while len(p[j])<3:
    choices=[(score(j,p[j]|{i})-score(j,p[j]),i) for i in order[:pos] if i not in p[j]]
    if not choices:break
    gain,i=max(choices)
    if gain<=1e-9:break
    p[j].add(i)
 else:
  def reachable(start,end):
   seen={start}; todo=[start]
   while todo:
    k=todo.pop()
    if k==end:return True
    for j in range(d):
     if k in p[j] and j not in seen:seen.add(j);todo.append(j)
   return False
  for _ in range(150):
   best=(1e-9,None)
   for j in range(d):
    base=score(j,p[j])
    for i in range(d):
     if i==j:continue
     if i in p[j]:
      gain=score(j,p[j]-{i})-base
      if gain>best[0]:best=(gain,('del',i,j))
      if len(p[i])<3:
       p[j].remove(i); ok=not reachable(i,j);p[j].add(i)
       if ok:
        gain+=score(i,p[i]|{j})-score(i,p[i])
        if gain>best[0]:best=(gain,('rev',i,j))
     elif len(p[j])<3 and not reachable(j,i):
      gain=score(j,p[j]|{i})-base
      if gain>best[0]:best=(gain,('add',i,j))
   if best[1] is None:break
   op,i,j=best[1]
   if op=='add':p[j].add(i)
   else:
    p[j].remove(i)
    if op=='rev':p[i].add(j)
 return [sorted(x) for x in p]
def fit(a,p):
 return [(lambda n:(n+1)/(n+1).sum(1,keepdims=True))(counts(a,j,pa)) for j,pa in enumerate(p)]
def predict(a,t,p,cpt):
 out=[]
 for y in range(R[t]):
  b=a.copy();b[:,t]=y; s=np.zeros(len(b))
  for j,pa in enumerate(p):
   z=np.zeros(len(b),int)
   for k in pa:z=z*R[k]+b[:,k]
   s+=np.log(cpt[j][z,b[:,j]])
  out.append(s)
 out=np.array(out).T;return np.exp(out-logsumexp(out,axis=1,keepdims=True))
metrics=[];preds=[];edges=[];tables=[]
for target in ['Sleep Disorder','Stress Level']:
 t=C.index(target); groups=pd.factorize(pd.MultiIndex.from_frame(D.drop(columns=target)))[0]
 for mode in ['row','group']:
  cv=StratifiedKFold(5,shuffle=True,random_state=42) if mode=='row' else StratifiedGroupKFold(5,shuffle=True,random_state=42)
  for f,(tr,te) in enumerate(cv.split(X,X[:,t],groups)):
   for m in ['NB','TAN','K2','HC']:
    p=learn(X[tr],t,m); prob=predict(X[te],t,p,fit(X[tr],p)); y=X[te,t]; yh=prob.argmax(1)
    metrics.append([target,mode,f,m,len(te),accuracy_score(y,yh),f1_score(y,yh,average='macro',labels=range(R[t]),zero_division=0),balanced_accuracy_score(y,yh),log_loss(y,prob,labels=range(R[t])),len(set(groups[tr])&set(groups[te]))]);
    for k,i in enumerate(te):preds.append(dict(target=target,mode=mode,fold=f,method=m,row=int(i),actual=levels[t][y[k]],predicted=levels[t][yh[k]],**{'p_'+l:prob[k,j] for j,l in enumerate(levels[t])}))
  print(target,mode,flush=True)
 for m in ['NB','TAN','K2','HC']:
  p=learn(X,t,m); cpt=fit(X,p)
  for j,pa in enumerate(p):
   for i in pa:edges.append([target,m,C[i],C[j]])
   for idx,vals in enumerate(it.product(*[levels[k] for k in pa])):
    for k,state in enumerate(levels[j]):tables.append([target,m,C[j],str(dict(zip([C[i] for i in pa],vals))),state,cpt[j][idx,k]])
M=pd.DataFrame(metrics,columns=['target','mode','fold','method','n','accuracy','macro_f1','balanced_accuracy','log_loss','overlap_groups']);M.to_csv(P/'metrics.csv',index=False); M.groupby(['target','mode','method'])[['accuracy','macro_f1','balanced_accuracy','log_loss']].mean().to_csv(P/'summary.csv');pd.DataFrame(preds).to_csv(P/'predictions.csv',index=False);pd.DataFrame(edges,columns=['target','method','parent','child']).to_csv(P/'edges.csv',index=False);pd.DataFrame(tables,columns=['target','method','node','parents','state','probability']).to_csv(P/'cpt.csv',index=False)
V=pd.DataFrame(np.eye(d),index=C,columns=C)
for i,j in it.combinations(range(d),2):
 tab=pd.crosstab(D[C[i]],D[C[j]]);chi=chi2_contingency(tab,correction=False)[0];V.iloc[i,j]=V.iloc[j,i]=np.sqrt(chi/(len(D)*min(tab.shape[0]-1,tab.shape[1]-1)))
V.to_csv(P/'cramers_v.csv');print(pd.read_csv(P/'summary.csv').to_string(index=False))
