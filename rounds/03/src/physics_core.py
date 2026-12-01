import ctypes,itertools,os,subprocess
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.stats import qmc
from pci3_io import HOME,sha
from data import K,BASE as LEVELS
from mechanism_data import generate,integrate

DISC=np.array(list(itertools.product(*LEVELS,[40.,64.],[1.])))
UNIT=qmc.Sobol(5,scramble=True,seed=29487).random_base2(12)
def bank(wide):
    return np.vstack([DISC,qmc.scale(UNIT,[.30,.45,8,32,.4 if wide else .72],[.995,.94,44,84,1.85 if wide else 1.42])])
BANKS=[bank(False),bank(True)]
def compile_kernel():
    src=Path(__file__).with_name("physics_kernel.cpp");out=HOME/"data/physics_kernel.so"
    if not out.exists() or out.stat().st_mtime<src.stat().st_mtime:
        subprocess.run(["g++","-std=c++17","-O3","-fPIC","-shared",str(src),"-o",str(out)],check=True,
                       env={**os.environ,"TMPDIR":str(HOME/"data")})
    return out
_kernel=None
def sim(pars,cmd):
    global _kernel
    if _kernel is None:
        lib=ctypes.CDLL(str(compile_kernel()));_kernel=lib.simulate_many
        f=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
        _kernel.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,f,f,f,f];_kernel.restype=None
    pars=np.ascontiguousarray(pars,dtype=float);cmd=np.ascontiguousarray(cmd,dtype=float)
    cur=np.empty((len(pars),len(cmd)));st=np.empty_like(cur)
    _kernel(len(pars),len(cmd),K,pars,cmd,cur,st)
    return cur,st

def dataset(role,panel,n,control=""):
    d=generate("pci3_"+role,panel,n,control)
    if panel=="law_shift" and role in ("cal","risk","hybrid_fit"):
        r=np.random.default_rng(int(sha("pci3law"+role)[:12],16))
        d["gamma"]=r.choice([.65,1.50],n)
        cur,st=integrate(d["q"],d["cap"][:,None],d["gamma"][:,None],d["cmd"][:,None,:])
        d["obs"]=np.maximum(0,cur[:,:,:16]+r.normal(0,.28,(n,4,16)))
        d["bms"]=st[:,:,15]+r.normal(0,.01,(n,4));d["capobs"]=d["cap"]+r.normal(0,1,n)
        d["truth"]=cur[:,1:3,-1]-cur[:,0,None,-1]
        clean=cur
    else:
        clean,_=integrate(d["q"],d["cap"][:,None],d["gamma"][:,None],d["cmd"][:,None,:])
    rng=np.random.default_rng(int(sha("pci3event"+role+panel+control)[:13],16))
    d["event"]=clean[:,[0,3],:8]+rng.normal(0,.035,(n,2,8))
    if control=="identity":d["event"][:,1]=d["event"][:,0]
    return d

def observable(d,i):
    return dict(cmd=d["cmd"][i],obs=d["obs"][i,[0,3]],mask=d["mask"][i],axis=d["axis"][i])

def available(d,i,action):
    if action=="bms":return np.r_[d["bms"][i,[0,3]],d["capobs"][i]]
    if action in ("high","low"):
        cmd=d["cmd"][i,:8];j=np.argmax(cmd) if action=="high" else np.argmin(cmd)
        return d["event"][i,:,j]
    return None

def losses(cur,st,pars,d,mode,bms=None,noise="fixed"):
    mask=d["mask"].copy()
    if mode!="long":mask[:8]=False
    err=(cur[:,:16][None,:,mask]-d["obs"][:,None,mask])/.45
    fit=(err**2).sum(-1);observable_misfit=float(np.sqrt(fit.min(axis=1).mean()/max(1,mask.sum())))
    if bms is not None:
        delta=(st[:,15][None,:]-bms[:2,None])/.015;cap=(pars[:,3]-bms[2])/1.5
        term=delta**2+cap[None,:]**2
        if noise=="robust":term=4*(np.log1p(delta**2/3)+np.log1p(cap[None,:]**2/3))
        if noise=="adaptive":
            # Compatibility is measured against candidates selected using currents alone.
            top=np.argsort(fit,axis=1)[:,:14]
            incompat=np.sqrt(np.take_along_axis(term,top,axis=1).min(axis=1))
            factor=1/(1+(np.maximum(0,incompat-1.5)/2)**2+max(0,observable_misfit-1)**2)
            term*=factor[:,None]
        fit=fit+term
    return fit,observable_misfit

def solve(pars,cur,st,d,fit,k,misfit,need=False):
    idx=np.argsort(fit,axis=1,kind="stable")[:,:k]
    ib=np.repeat(idx[0],k);it=np.tile(idx[1],k)
    b=pars[ib];t=pars[it]
    core=fit[0,ib]+fit[1,it]+((b[:,3]-t[:,3])/6)**2+((b[:,4]-t[:,4])/.20)**2
    diff=((b[:,:3]-t[:,:3])/[.05,.05,3])**2
    preds=[];effects=[];mappings=[]
    for axis in d["axis"]:
        score=core+np.delete(diff,axis,axis=1).min(axis=1);score-=score.min()
        w=softmax(-.5*score);h=b.copy();h[:,axis]=t[:,axis]
        hy,_=sim(h,d["cmd"]);eff=hy[:,-1]-cur[ib,-1];o=np.argsort(eff)
        point=eff[o[min(len(o)-1,np.searchsorted(w[o].cumsum(),.5))]];ok=score<=9
        lo=eff[ok].min();hi=eff[ok].max()
        preds.append([np.clip(point,lo,hi),lo,hi,misfit])
        if need:
            effects.append(eff)
            j=score.argmin();mappings.append((cur[ib[j]],hy[j],b[j],t[j],eff[j]))
    if not need:return np.array(preds)
    common=3-int(sum(d["axis"]));joint=core+diff[:,common];w=softmax(-.5*(joint-joint.min()))
    return np.array(preds),(ib,it,np.array(effects).T,w),mappings

def check_engine():
    cmd=np.array([8.,24.,32.,0.,16.,32.,12.]*3);pars=BANKS[1][::43]
    a,s=sim(pars,cmd);b,t=integrate(pars[:,:3],pars[:,3],pars[:,4],cmd)
    err=float(max(np.abs(a-b).max(),np.abs(s-t).max()))
    assert err<1e-8
    return err
