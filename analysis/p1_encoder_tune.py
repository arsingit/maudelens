"""Contextual encoder for Paper 1: RoBERTa-base as shipped in spaCy en_core_web_trf 3.8.0. (a) frozen, mean of the last layer, logistic regression; (b) top two layers and a linear head fine-tuned. Tuned part: first 128 tokens."""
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
H=torch.load('out/h10.pt'); M=np.load('out/roberta_mean.npy')
def f1(y,p,w): a=(w*(y&p)).sum(); return float(2*a/max(2*a+(w*((1-y)&p)).sum()+(w*(y&(1-p))).sum(),1e-9))
def folds(s,k): return StratifiedKFold(5,shuffle=True,random_state=k).split(M,y) if s=='random' else StratifiedGroupKFold(5,shuffle=True,random_state=k).split(M,y,g if s=='device' else v)
one=np.ones(len(y)); res=json.load(open('out/p1trf.json'))
H=[h[:128].clone() for h in H]; ln=np.minimum(ln,128)
import copy
def batch(b):
    L=ln[b].max(); h=torch.zeros(len(b),L,768); mk=torch.zeros(len(b),L,dtype=torch.bool)
    for j,q in enumerate(b): h[j,:ln[q]]=H[q].float(); mk[j,:ln[q]]=True
    return h,mk
def run(a,b,seed,EP=2,BS=16):
    torch.manual_seed(seed); rng=np.random.RandomState(seed); top=copy.deepcopy(E.layers[10:]); hd=torch.nn.Linear(768,1); top.train()
    par=[{'params':top.parameters(),'lr':3e-5},{'params':hd.parameters(),'lr':1e-3}]; opt=torch.optim.AdamW(par,weight_decay=.01); pw=torch.tensor((y[a]==0).sum()/max((y[a]==1).sum(),1),dtype=torch.float32); lf=torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    steps=EP*(len(a)//BS+1); sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda t:min(1,(t+1)/(steps*.1))*max(0,1-t/steps))
    def fw(q):
        h,mk=batch(q); am=AttentionMask(mk)
        for l in top: h=l(h,am)
        z=(h*mk[...,None]).sum(1)/mk.sum(1,keepdim=True); return hd(z).squeeze(1)
    for e in range(EP):
        q=rng.permutation(a); q=np.concatenate([c[np.argsort(ln[c])] for c in np.array_split(q,max(len(q)//(BS*20),1))]); B=[q[i:i+BS] for i in range(0,len(q),BS)]; rng.shuffle(B) if False else None
        for i in rng.permutation(len(B)):
            opt.zero_grad(); l=lf(fw(B[i]),torch.tensor(y[B[i]],dtype=torch.float32)); l.backward(); torch.nn.utils.clip_grad_norm_([p for d in par for p in d['params']] if False else list(top.parameters())+list(hd.parameters()),1.0); opt.step(); sch.step()
    top.eval(); o=np.zeros(len(b)); idx=np.argsort(ln[b])
    with torch.inference_mode():
        for i in range(0,len(b),32): j=idx[i:i+32]; o[j]=torch.sigmoid(fw(b[j])).numpy()
    return o
Q={}
for s in('vendor','random','device'):
    p=np.zeros(len(y)); t=time.time()
    for f,(a,b) in enumerate(folds(s,0)): p[b]=run(a,b,f); print(s,f,round(time.time()-t),flush=True)
    Q[s]=p; np.save(f'out/roberta_ft_{s}.npy',p); d=(p>.5).astype(int); res['tuned|'+s]=[round(f1(y,d,w),3),round(f1(y,d,one),3)]; print(res,flush=True); json.dump(res,open('out/p1trf.json','w'),indent=1)
