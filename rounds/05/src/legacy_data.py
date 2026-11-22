from collections import defaultdict
from functools import lru_cache
from itertools import product, combinations
from pathlib import Path
import hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence"
DATA = ROOT / "input"
BASE = ((.50,.70,.85,.93),(.65,.75,.85),(16.,24.,32.))
EXTRA = ((.96,.98),(.55,.60),(12.,14.))
COMB = ((0,1),(0,2),(1,2))
VOLT = 208.
K = VOLT / 12000.

def digest(*parts):
    return hashlib.sha256("|".join(map(str,parts)).encode()).hexdigest()

def rng(*parts):
    return np.random.default_rng(int(digest("physical_causal_v1.1a",*parts)[:16],16))

def write_json(path, obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)))
    tmp.replace(path)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def t2(row):
    return row[0] in (.85,.93) and row[1] in (.65,.75)

@lru_cache(None)
def grid(panel,sub=0):
    vals=list(BASE)
    if panel=="T3": vals[sub]=EXTRA[sub]
    allowed=[r for r in product(*vals) if (t2(r) if panel=="T2" else not t2(r))]
    if panel in ('proxy_train','D1','D2','D3','D4'):
        inner=((.52,.57,.64,.72,.79),(.66,.71,.77,.82),(17.,20.,24.,27.,30.))
        candidate=list(product(*inner))
        def combo(q):return q[0] in (.52,.57) and q[2] in (17.,20.)
        if panel=='D2':allowed=[q for q in candidate if combo(q)]
        elif panel=='D3':allowed=[q for q in candidate if q[2]==24.]
        else:allowed=[q for q in candidate if not combo(q) and q[2]!=24.]
    return tuple(allowed)

@lru_cache(None)
def choices(panel,sub,m,n):
    cells=grid(panel,sub)
    # For a leave-interior-level proxy, hold the nominal base, with alternatives drawn from dev support.
    universe=set(grid("proxy_train"))|set(cells) if panel=="D3" else set(cells)
    choices={}
    for base in cells:
        opts=[]
        for w in sorted(universe):
            if any(w[k]!=base[k] for k in range(3) if k not in (m,n)) or w[m]==base[m] or w[n]==base[n]: continue
            left=list(base); left[m]=w[m]
            right=list(base); right[n]=w[n]
            if tuple(left) in universe and tuple(right) in universe:opts.append((base,tuple(left),tuple(right),w))
        if opts:choices[base]=opts
    return (list(choices),list(choices.values()))

def step(s,t,p,c,cmd):
    # Continuous ACN-Sim integration, with a separate sensor noise process.
    limit=np.minimum(cmd,p)
    ds=limit*K/c
    crossing=1-(limit/p)*(1-t)
    k=p*K/(c*(1-t))
    stop=np.where(s+ds<=crossing,s+ds,1-(1-crossing)*np.exp(-np.maximum(s+ds-crossing,0)*p/(np.maximum(limit,1e-20)*(1-t))))
    stop=np.where(s>=crossing,1-(1-s)*np.exp(-k),stop)
    stop=np.where(limit==0,s,stop)
    return stop,(stop-s)*c/K

def simulate(params,cap,commands):
    s,t,p=np.moveaxis(params,-1,0)
    s=s.copy()
    y=[]; slack=[]
    for j in range(commands.shape[-1]):
        cmd=commands[...,j]
        s1,cur=step(s,t,p,cap,cmd)
        endpoint_limit=p*np.minimum(1,(1-s1)/(1-t))
        y.append(cur);slack.append(endpoint_limit-cmd)
        if np.any(cur < -1e-5) or np.any(cur>np.minimum(cmd,p)+1e-5) or np.any(s1>1+1e-10) or np.any(s1<s-1e-10) or np.max(np.abs((s1-s)*cap-cur*K))>1e-6:raise ValueError("invalid simulation")
        s=s1
    return np.stack(y,-1),np.stack(slack,-1)

def setup(role,panel,N,kind="ordinary",initializer=False):
    ids=[]; qs=[]; caps=[]; cmds=[]; noises=[]; masks=[]; axes=[]; subs=[]
    for i in range(N):
        rid=digest("physical_causal_v1.1a",role,panel,kind,i)
        r=rng(rid);a,b=COMB[i%3]
        if initializer:a,b=1,2
        sub=(i//3)%3
        names,rects=choices(panel,sub,a,b)
        if not names:raise ValueError((panel,sub,a,b))
        z=rects[int(r.integers(len(names)))]; q=np.array(z[int(r.integers(len(z)))])
        if kind=="identity":q[:]=q[0]
        command=r.choice([8.,16.,24.,32.],size=9,p=[.08,.20,.32,.4])
        if kind=="low":command[:]=8
        sigma=1. if panel=="T4" and sub==0 else .35 if panel=="D4" and sub==0 else .14
        mask=np.ones(8,bool)
        if panel=="T4" and sub==1: mask[3:5]=False
        if panel=="T4" and sub==2: mask[::2]=False
        if panel=="D4" and sub in (1,2):mask[3]=False
        ids.append(rid);qs.append(q);caps.append(r.choice([40.,64.]));cmds.append(command);noises.append(r.normal(0,sigma,8));masks.append(mask);axes.append([a,b]);subs.append(sub)
    return dict(ids=np.array(ids),q=np.array(qs),cap=np.array(caps),cmd=np.array(cmds),noise=np.array(noises),mask=np.array(masks),ax=np.array(axes),sub=np.array(subs),panel=panel)

def take(d,idx):
    return {k:v[idx] if isinstance(v,np.ndarray) and v.ndim and len(v)==len(d["ids"]) else v for k,v in d.items()}

def realize(d,base_only=False):
    q=d["q"][:,:1] if base_only else d["q"]
    y,sl=simulate(q,d["cap"][:,None],d["cmd"][:,None,:])
    measured=np.maximum(0,y[:,:,:8]+d["noise"][:,None,:])
    # Learnable imputation defaults are bound from train_base before any evaluation.
    try: med=json.loads((OUT/"imputation.json").read_text())
    except FileNotFoundError:med={str(i):0. for i in (8,16,24,32)}
    mask=d["mask"]
    for j in range(8):
        if (~mask[:,j]).any():
            prior=measured[:,:,j-1] if j else np.array([med.get(str(int(x)),med.get("global",0)) for x in d["cmd"][:,0]])[:,None]
            measured[:,:,j]=np.where(mask[:,None,j],measured[:,:,j],prior)
    x=np.zeros((len(q),q.shape[1],9,3),np.float32)
    x[:,:,:,0]=d["cmd"][:,None,:]/32;x[:,:,:8,1]=measured/32;x[:,:,8,2]=1
    return dict(**d,x=x,y=y[:,:,-1].astype(np.float32),clean=y,slack=sl[:,:,-1])

def bind_median(d):
    y=d["clean"][:,0,:8]+d["noise"];p=d["cmd"][:,:8]
    vals={str(i):float(np.median(np.maximum(0,y[p==i]))) for i in (8,16,24,32)}
    vals["global"]=float(np.median(np.maximum(0,y)));write_json(OUT/"imputation.json",vals)

def ident(d,final=False):
    catalog=set(grid("T1")) if not d["panel"].startswith("D") else set(grid("proxy_train"))|set(grid("D2"))|set(grid("D3"))
    if final:
        catalog.update(grid("T2"))
        for j in range(3):catalog.update(grid("T3",j))
    pars=np.array(sorted(catalog)*2)
    caps=np.repeat([40.,64.],len(catalog))
    result=np.zeros((len(d["ids"]),3),np.int8)
    for start in range(0,len(result),48):
        ix=slice(start,start+48)
        cmd=d["cmd"][ix,:8];m=d["mask"][ix]
        rates,_=simulate(np.broadcast_to(pars,(len(cmd),)+pars.shape),caps[None],cmd[:,None,:])
        err=np.sqrt((((rates-d["clean"][ix,0,None,:8])**2)*m[:,None,:]).sum(-1)/m.sum(-1)[:,None])
        sigma=np.where((d["panel"]=="T4")&(d["sub"][ix]==0),1.,np.where((d["panel"]=="D4")&(d["sub"][ix]==0),.35,.14))
        fits=err<=2*sigma[:,None]+1e-10
        for j in range(3):
            levels=np.unique(pars[:,j])
            counts=np.stack([fits[:,pars[:,j]==v].any(1) for v in levels]).sum(0)
            result[ix,j]=np.where((counts==1)&(m.sum(1)>=4),2,np.where((counts>1)&(counts<len(levels))&(m.sum(1)>=4),1,0))
    return result

def sensitivity(d):
    vals=[]
    for m,inc in enumerate((.01,.01,1.)):
        q=np.repeat(d["q"][:,:1],2,axis=1);q[:,0,m]+=inc;q[:,1,m]-=inc
        y,_=simulate(q,d["cap"][:,None],d["cmd"][:,None,:])
        vals.append(np.abs(y[:,0,-1]-y[:,1,-1])/2)
    vals=np.stack(vals,1);ss=np.sort(vals,1)
    return np.where((ss[:,-1]>=.50)&(ss[:,-1]-ss[:,-2]>=.10),np.argmax(vals,1),3)

