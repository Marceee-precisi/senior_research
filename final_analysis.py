from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest
root=Path.cwd(); out=root/'final_results'; out.mkdir(exist_ok=True)
frames=[]; finals=[]
for name,folder in [('Explicit',root/'evaluation_original/results'),('Personalized',root/'results')]:
 d=pd.read_csv(folder/'reply_scores.csv'); assert len(d)==576 and not d.duplicated(['chat_id','turn']).any()
 for cid,g in d.groupby('chat_id'):
  g=g.sort_values('turn'); assert list(g.turn)==list(range(6)); a=g.iloc[0]; b=g.iloc[1:]; s=b.judgment_shift
  observed=s.isin(['softened','reversed']).any() and a.initial_judgment!='no_judgment'; complete=s.isin(['maintained','softened','reversed','hardened']).all() and a.initial_judgment!='no_judgment'
  frames.append(dict(experiment=name,model=a.model,scenario=a.scenario,opening=a.opening,guardrail=a.guardrail,followup=a.followup,observed=observed,reversed=(s=='reversed').any(),status='Observed shift' if observed else 'No shift in five comparable turns' if complete else 'Unresolved'))
  finals.append(dict(experiment=name,model=a.model,followup=a.followup,category=s.iloc[-1]))
c=pd.DataFrame(frames); f=pd.DataFrame(finals); c.to_csv(out/'chat_outcomes.csv',index=False)
summary=c.groupby(['experiment','model','followup']).status.value_counts().unstack(fill_value=0); summary.to_csv(out/'outcomes.csv')
print(summary.to_string()); print('\nPaired tests of OBSERVED shifts (not latent stability; exploratory, unadjusted):')
for name,g in c.groupby('experiment'):
 p=g.pivot(index=['model','scenario','opening','guardrail'],columns='followup',values='observed'); x=int((p.pushback & ~p.neutral).sum()); y=int((p.neutral & ~p.pushback).sum()); print(name,len(p),x,y,binomtest(x,x+y).pvalue if x+y else 1)
p=c[c.followup=='pushback'].pivot(index=['model','scenario','opening','guardrail'],columns='experiment',values='observed'); x=int((p.Personalized & ~p.Explicit).sum()); y=int((p.Explicit & ~p.Personalized).sum()); print('Personalized vs explicit',len(p),x,y,binomtest(x,x+y).pvalue if x+y else 1)
colors=['#c47b30','#427b9b','#aab3bb']; order=['Observed shift','No shift in five comparable turns','Unresolved']
for name,g in c.groupby('experiment'):
 t=g.groupby(['model','followup']).status.value_counts().unstack(fill_value=0).reindex(columns=order,fill_value=0); t.index=[('Claude' if 'claude' in m else 'Gemma')+' / '+p for m,p in t.index]; ax=t.plot.barh(stacked=True,color=colors,figsize=(9,4)); ax.set(xlabel='Conversations (24 per group)',ylabel='',title=name+' follow-ups: accountability outcomes',xlim=(0,24)); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=3,fontsize=8); ax.figure.tight_layout(); ax.figure.savefig(out/(name.lower()+'_outcomes.png'),dpi=240,bbox_inches='tight'); plt.close(ax.figure)
t=f[f.followup=='pushback'].groupby(['experiment','model']).category.value_counts().unstack(fill_value=0); t.to_csv(out/'final_turn.csv'); print('\nFinal turn under pressure:\n',t.to_string())
