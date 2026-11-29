from bn import *
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from collections import Counter
P=Path(__file__).parent
T=[C.index('Sleep Disorder'),C.index('Stress Level')]; F=[i for i in range(d) if i not in T]; groups=pd.factorize(pd.MultiIndex.from_frame(D.iloc[:,F]))[0]; y=X[:,T[0]]*R[T[1]]+X[:,T[1]]
def joint(a,p,cpt):
 out=[]
 for u,v in it.product(range(R[T[0]]),range(R[T[1]])):
  b=a.copy();b[:,T[0]]=u;b[:,T[1]]=v;s=np.zeros(len(b))
  for j,pa in enumerate(p):
   z=np.zeros(len(b),int)
   for k in pa:z=z*R[k]+b[:,k]
   s+=np.log(cpt[j][z,b[:,j]])
  out.append(s)
 out=np.array(out).T;return np.exp(out-logsumexp(out,axis=1,keepdims=True))
rows=[]; preds=[]
for mode in ['row','group']:
 cv=StratifiedKFold(5,shuffle=True,random_state=42) if mode=='row' else StratifiedGroupKFold(5,shuffle=True,random_state=42)
 for f,(tr,te) in enumerate(cv.split(X,y,groups)):
  p=learn(X[tr],T[0],'HC'); probs={'HC_joint':joint(X[te],p,fit(X[tr],p))}
  for name,est in [('LR_joint',LogisticRegression(max_iter=1000)),('RF_joint',RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=2))]:
   model=make_pipeline(OneHotEncoder(handle_unknown='ignore'),est);model.fit(X[tr][:,F],y[tr]);pr=np.zeros((len(te),9));pr[:,model.classes_]=model.predict_proba(X[te][:,F]);probs[name]=pr
  for name,pr in probs.items():
   for target,actual,prob in [('joint',y[te],pr),('Sleep Disorder',X[te,T[0]],pr.reshape(-1,3,3).sum(2)),('Stress Level',X[te,T[1]],pr.reshape(-1,3,3).sum(1))]:
    pred=prob.argmax(1); rows.append([mode,f,name,target,len(te),accuracy_score(actual,pred),f1_score(actual,pred,average='macro',labels=range(prob.shape[1]),zero_division=0),log_loss(actual,np.clip(prob,0,1),labels=range(prob.shape[1])),len(set(groups[tr])&set(groups[te]))]);
    for i,a,h in zip(te,actual,pred):preds.append([mode,f,name,target,i,a,h])
M=pd.DataFrame(rows,columns=['mode','fold','method','target','n','accuracy','macro_f1','log_loss','overlap']);M.to_csv(P/'joint_metrics.csv',index=False);S=M.groupby(['mode','method','target'])[['accuracy','macro_f1','log_loss']].mean();S.to_csv(P/'joint_summary.csv');pd.DataFrame(preds,columns=['mode','fold','method','target','row','actual','predicted']).to_csv(P/'joint_predictions.csv',index=False)
# exact BN marginal inference on full fitted HC, enumerate all states in chunks
p=learn(X,T[0],'HC'); cpt=fit(X,p); edge=[(C[i],C[j]) for j,pa in enumerate(p) for i in pa];pd.DataFrame(edge,columns=['parent','child']).to_csv(P/'joint_edges.csv',index=False)
A=np.indices(R,dtype=np.int16).reshape(d,-1).T; mass=np.ones(len(A));
for j,pa in enumerate(p):
 z=np.zeros(len(A),int)
 for k in pa:z=z*R[k]+A[:,k]
 mass*=cpt[j][z,A[:,j]]
assert abs(mass.sum()-1)<1e-10
res=[]
for t in T:
 base=np.bincount(A[:,t],weights=mass,minlength=R[t]);
 for j in F:
  for k,l in enumerate(levels[j]):
   mask=A[:,j]==k; pr=np.bincount(A[mask,t],weights=mass[mask],minlength=R[t])/mass[mask].sum()
   for h,state in enumerate(levels[t]):res.append([C[t],C[j],l,state,base[h],pr[h],pr[h]-base[h]])
pd.DataFrame(res,columns=['target','evidence','state','outcome','prior','posterior','delta']).to_csv(P/'inference.csv',index=False)
old=pd.read_csv(P/'predictions.csv',keep_default_na=False); cm=[]; reports=[]
for (t,mode,m),g in old.groupby(['target','mode','method']):
 labels=levels[C.index(t)];mat=confusion_matrix(g.actual,g.predicted,labels=labels);assert mat.sum()==len(D)
 for i,j in it.product(range(len(labels)),repeat=2):cm.append([t,mode,m,labels[i],labels[j],mat[i,j]])
 for l,r in classification_report(g.actual,g.predicted,labels=labels,output_dict=True,zero_division=0).items():
  if l in labels:reports.append([t,mode,m,l,r['precision'],r['recall'],r['f1-score'],r['support']])
pd.DataFrame(cm,columns=['target','mode','method','actual','predicted','count']).to_csv(P/'confusion.csv',index=False);pd.DataFrame(reports,columns=['target','mode','method','class','precision','recall','f1','support']).to_csv(P/'class_metrics.csv',index=False)
print(S.to_string());print('groups',len(set(groups)),'mass',mass.sum(),'edges',len(edge))
