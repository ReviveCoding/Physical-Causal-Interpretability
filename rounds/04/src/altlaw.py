"""Independent simulated cell law with a quadratic/linear taper mixture."""
from pci4io import *
from data import K,OUT

def integrate2(params,capacity,command,steps=10):
    soc,taper,peak=np.moveaxis(np.asarray(params,float),-1,0)
    s=soc.copy();states=[];currents=[]
    for index in range(command.shape[-1]):
        pilot=command[...,index];start=s.copy()
        for _ in range(steps):
            f=np.clip((1-s)/(1-taper),0,1)
            rate=np.minimum(pilot,peak*(.45*f+.55*f*f))
            mid=s+.5*K*rate/(capacity*steps)
            f=np.clip((1-mid)/(1-taper),0,1)
            s=np.minimum(1,s+K*np.minimum(pilot,peak*(.45*f+.55*f*f))/(capacity*steps))
        currents.append((s-start)*capacity/K);states.append(s.copy())
    return np.stack(currents,-1),np.stack(states,-1)

def render(raw,factual=False):
    pars=raw['q'][:,:1] if factual else raw['q']
    y,_=integrate2(pars,raw['cap'][:,None],raw['cmd'][:,None,:])
    measured=np.maximum(0,y[:,:,:8]+raw['noise'][:,None,:]);mask=raw['mask']
    med=json.loads((OUT/'imputation.json').read_text())
    for j in range(8):
        last=measured[:,:,j-1] if j else np.array([med.get(str(int(v)),med.get('global',0)) for v in raw['cmd'][:,0]])[:,None]
        measured[:,:,j]=np.where(mask[:,None,j],measured[:,:,j],last)
    x=np.zeros((len(y),len(pars[0]),9,3),np.float32)
    x[:,:,:,0]=raw['cmd'][:,None,:]/32;x[:,:,:8,1]=measured/32;x[:,:,8,2]=1
    return dict(x=x,y=y[:,:,-1].astype('float32'),ax=raw['ax'],sub=raw['sub'],ids=raw['ids'])
