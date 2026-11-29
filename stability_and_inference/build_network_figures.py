from pathlib import Path
import itertools as it
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bn import C, D, X, R, levels, d, learn, fit, counts
P=Path(__file__).parent
S=C.index('Sleep Disorder'); T=C.index('Stress Level')
p=learn(X,S,'HC'); cp=fit(X,p)
edge=pd.DataFrame([(C[i],C[j]) for j,pa in enumerate(p) for i in pa],columns=['parent','child'])
old=pd.read_csv(P/'reference_joint_edges.csv'); assert set(map(tuple,edge.values))==set(map(tuple,old.values)); assert len(edge)==28
edge.to_csv(P/'joint_edges_verified.csv',index=False)
# Graphviz renders the exact DAG, with outcome nodes highlighted.
lines=['digraph BN {','graph [rankdir=LR, bgcolor="white", pad=0.12, nodesep=0.28, ranksep=0.23, splines=polyline, outputorder=edgesfirst];','node [shape=box, style="rounded,filled", fontname="DejaVu Sans", fontsize=14, color="#526879", fillcolor="#EFF4F7", fontcolor="#172F40", margin="0.13,0.09"];','edge [color="#697D8B", arrowsize=0.62, penwidth=1.05];']
for j,n in enumerate(C):
 label=n.replace('Sleep Disorder','Sleep\\nDisorder').replace('Stress Level','Stress\\nLevel').replace('Blood Pressure','Blood\\nPressure').replace('Sleep Duration','Sleep\\nDuration')
 style=',fillcolor="#176779",fontcolor="white",color="#176779",penwidth=1.6' if j in [S,T] else ''
 lines.append(f'n{j} [label="{label}"{style}];')
for j,pa in enumerate(p):
 for i in pa: lines.append(f'n{i} -> n{j};')
lines.append('}')
(P/'network.dot').write_text('\n'.join(lines)); subprocess.run(['dot','-Tpng','-Gdpi=600',str(P/'network.dot'),'-o',str(P/'Figure5_Joint_Bayesian_Network.png')],check=True)
subprocess.run(['dot','-Tsvg',str(P/'network.dot'),'-o',str(P/'Figure5_Joint_Bayesian_Network.svg')],check=True)
# Refit full-data CPTs, export explicit parent configurations including unobserved ones.
rows=[]
for j,pa in enumerate(p):
 n=counts(X,j,pa)
 for k,states in enumerate(it.product(*[levels[i] for i in pa])):
  for z,state in enumerate(levels[j]):
   rows.append([C[j],'; '.join(f'{C[i]}={s}' for i,s in zip(pa,states)),state,int(n[k,z]),int(n[k].sum()),float(cp[j][k,z])])
cpt=pd.DataFrame(rows,columns=['node','parent_configuration','state','state_count','configuration_count','probability']); cpt.to_csv(P/'Joint_full_CPT.csv',index=False)
assert np.allclose(cpt.groupby(['node','parent_configuration']).probability.sum(),1)
# Independent enumeration to verify the stored inference.
A=np.indices(R,dtype=np.int16).reshape(d,-1).T; mass=np.ones(len(A))
for j,pa in enumerate(p):
 z=np.zeros(len(A),int)
 for i in pa: z=z*R[i]+A[:,i]
 mass*=cp[j][z,A[:,j]]
assert abs(mass.sum()-1)<1e-10
oldinf=pd.read_csv(P/'reference_inference.csv',keep_default_na=False)
for r in oldinf.itertuples():
 t=C.index(r.target); j=C.index(r.evidence); mask=A[:,j]==levels[j].index(r.state); h=A[:,t]==levels[t].index(r.outcome)
 assert abs(mass[h].sum()-r.prior)<1e-10
 assert abs(mass[h&mask].sum()/mass[mask].sum()-r.posterior)<1e-10
scenarios=[('Sleep Disorder',[('Blood Pressure','High Stage 2'),('Blood Pressure','Normal'),('BMI','Overweight'),('Age','56+')],['None','Insomnia','Sleep Apnea']),('Stress Level',[('Quality','Low'),('Sleep Duration','Short'),('Heart Rate','Low')],['Low','Moderate','High'])]
# exact age category label may differ; choose actual if needed
print('Age labels',levels[C.index('Age')]); print('Stress parents',[C[i] for i in p[T]])
fig,axs=plt.subplots(2,1,figsize=(8.4,6.6),gridspec_kw={'height_ratios':[5,4]})
plt.rcParams.update({'font.size':10})
colors=['#2A7778','#D6A34F','#735A8E']
selected=[]
for ax,(target,ev,outcomes),letter in zip(axs,scenarios,['A','B']):
 g=oldinf[oldinf.target==target]; base=g.groupby('outcome').prior.first(); vals=[[base[o] for o in outcomes]]; labels=['No evidence']
 for j,s in ev:
  h=g[(g.evidence==j)&(g.state==s)]
  if h.empty: print('Skipped',j,s);continue
  probs=h.set_index('outcome').posterior; vals.append([probs[o] for o in outcomes]);labels.append(f'{j}: {s}');selected.append(h)
 vals=np.array(vals); assert np.allclose(vals.sum(1),1); pos=np.arange(len(vals)); left=np.zeros(len(vals))
 for i,o in enumerate(outcomes):
  w=vals[:,i]; ax.barh(pos,w,left=left,color=colors[i],height=.69,label=o)
  for row,(start,wide) in enumerate(zip(left,w)):
   if wide>=.075: ax.text(start+wide/2,row,f'{100*wide:.1f}',ha='center',va='center',fontsize=9,color='#172F40' if i==1 else 'white',fontweight='medium')
  left+=w
 ax.set_yticks(pos,labels);ax.invert_yaxis();ax.set_xlim(0,1);ax.set_xticks(np.arange(0,1.01,.2),[f'{x}%' for x in range(0,101,20)]);ax.text(0,1.20,f'{letter}  {target}',transform=ax.transAxes,ha='left',va='bottom',fontweight='bold',fontsize=12);ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=3,frameon=False,fontsize=9);ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.set_axisbelow(True)
 # move title above legend
 pass
fig.subplots_adjust(left=.32,right=.98,top=.86,bottom=.07,hspace=.68)
fig.savefig(P/'Figure6_Conditional_Probabilities.png',dpi=600,bbox_inches='tight',facecolor='white');fig.savefig(P/'Figure6_Conditional_Probabilities.svg',bbox_inches='tight',facecolor='white');plt.close(fig)
pd.concat(selected).to_csv(P/'Figure6_probability_values.csv',index=False)
print('CPT rows',len(cpt),'inference verified',len(oldinf),'mass',mass.sum())
print(cpt[(cpt.node=='Stress Level') & (cpt.configuration_count>0)].pivot(index=['parent_configuration','configuration_count'],columns='state',values='probability').sort_index(level=1,ascending=False).head(10))
