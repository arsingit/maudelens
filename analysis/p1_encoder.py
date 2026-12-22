"""Contextual encoder for Paper 1: RoBERTa-base as shipped in spaCy en_core_web_trf 3.8.0. (a) frozen, mean of the last layer, logistic regression; (b) top two layers and a linear head fine-tuned. First 256 tokens."""
import torch; torch.jit.script=lambda f=None,*a,**k:f
import spacy,time,json,os,numpy as np,pandas as pd
from curated_transformers.models.attention import AttentionMask
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
r=pd.read_csv('data/reports.csv',dtype=str).fillna(''); P=pd.read_csv('out/codes_predictions.csv',dtype={'mdr_report_key':str,'submission':str})
r=P.merge(r[['mdr_report_key','event_text','mfr_text']],on='mdr_report_key'); assert len(r)==len(P)
y=P.wrong_result_code.values; g=P.submission.values; v=P.v.values.astype(str); w=P.weight_capped.values; yr=P.year.values; T=(r.event_text.fillna('')+' '+r.mfr_text.fillna('')).str.lower().str.replace(r'\s+',' ',regex=True).str.strip().values
n=spacy.load('en_core_web_trf',exclude=['tagger','parser','ner','attribute_ruler','lemmatizer'])
for m in n.get_pipe('transformer').model.walk():
    if m.name=='byte_bpe_encoder': bp=m.attrs['byte_bpe_processor']
    if m.name=='pytorch': E=m.shims[0]._model.curated_encoder
E.eval(); IDS=[[0]+bp.encode(t)[0][:254]+[2] for t in T]; ln=np.array(list(map(len,IDS))); print('tokens median',np.median(ln),'cut',(ln==256).mean(),flush=True)
if not os.path.exists('out/h10.pt'):
    order=np.argsort(ln); H=[None]*len(T); M=np.zeros((len(T),768),np.float32); s=time.time()
    with torch.inference_mode():
        for i in range(0,len(T),16):
            b=order[i:i+16]; L=ln[b].max(); x=torch.full((len(b),L),1); 
            for j,q in enumerate(b): x[j,:ln[q]]=torch.tensor(IDS[q])
            mk=x!=1; am=AttentionMask(mk); z=E.embeddings(x,None,None); h=[]
            for l in E.layers: z=l(z,am); h.append(z)
            for j,q in enumerate(b): H[q]=h[9][j,:ln[q]].clone().half(); M[q]=h[11][j,1:ln[q]-1].mean(0).numpy()
    torch.save(H,'out/h10.pt'); np.save('out/roberta_mean.npy',M); print('encoded',time.time()-s,flush=True)
H=torch.load('out/h10.pt'); M=np.load('out/roberta_mean.npy')
def f1(y,p,w): a=(w*(y&p)).sum(); return float(2*a/max(2*a+(w*((1-y)&p)).sum()+(w*(y&(1-p))).sum(),1e-9))
def folds(s,k): return StratifiedKFold(5,shuffle=True,random_state=k).split(M,y) if s=='random' else StratifiedGroupKFold(5,shuffle=True,random_state=k).split(M,y,g if s=='device' else v)
res={}; F={}; one=np.ones(len(y))
for s in('random','device','vendor'):
    o=[]
    for k in range(5):
        p=np.zeros(len(y),int)
        for a,b in folds(s,k): c=make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=3000)); c.fit(M[a],y[a]); p[b]=c.predict(M[b])
        o.append(p)
    F[s]=np.array(o); res['frozen|'+s]=[round(np.mean([f1(y,p,w) for p in o]),3),round(np.mean([f1(y,p,one) for p in o]),3)]
np.save('out/roberta_frozen_pred.npy',np.array([F[s] for s in F])); print(res,flush=True); json.dump(res,open('out/p1trf.json','w'))
