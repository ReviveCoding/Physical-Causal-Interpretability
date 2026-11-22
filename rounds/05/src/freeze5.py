import json,time,sys,platform
import torch,numpy as np
from data5 import *
from model5 import *
from anchors5 import witness
from score5 import predict
def main():
    lineage=json.loads((RES/'lineage.json').read_text())
    for role in ['init','train','dev','cal']+['final_T'+str(k) for k in range(1,5)]:
        assert lineage['splits'][role]['ordinary_verified_legacy_and_first_attempt_overlap']==0
    protocol=ROOT/'config/Physical_Causal_R5_Preregistration.json';assert sha(protocol.read_bytes())=='e5d0f6097d5dc408fc46dac8ad3fc361ef77918c20de24736d40154abae6c1ca'
    training=json.loads((RES/'training.json').read_text());assert len(training)==18
    assert (MODELS/'inverse_and_paired_readouts.joblib').exists() and (MODELS/'sensor_wrapper.joblib').exists()
    d=readset('dev');x,y=materialize(d);a=x[:32,[0,3],:,:].copy();u=d['cmd'][:32];ax=d['ax'][:32];m=loadnet('SharedSwap',17)
    v=predict(m,a,ax,u);a[:,1]=a[::-1,1].copy();v2=predict(m,a,ax,u)
    obs_invariant=float(max(abs(v['f']-v2['f'])));assert obs_invariant<=1e-6
    raw=replay(np.concatenate([d['q'][:32],np.repeat(d['cap'][:32,None,None],4,axis=1)],axis=2),u)
    assert abs(raw[:,:,-1]-y[:32]).max()<2e-6
    ids=np.arange(16)[None].repeat(32,0);hy=cross(ids,ids,ax,u);z=replay(np.broadcast_to(BANK[:16],(32,16,4)),u)[:,:,-1]
    selfswap=float(np.max(abs(hy[:,np.arange(16),np.arange(16)]-z[:,:,None])));assert selfswap<=1e-6
    rng=np.random.default_rng(1705);a=torch.tensor(rng.normal(size=(2,4)),requires_grad=True);b=torch.tensor(rng.normal(size=(2,4)),requires_grad=True);cost=torch.tensor(rng.uniform(0,.1,(2,4,4)));probe=torch.tensor(rng.standard_normal((2,4,4)))
    def fn(a,b):return (Transport.apply(a.softmax(-1),b.softmax(-1),cost)[0]*probe).sum()
    val=fn(a,b);val.backward();eps=1e-5;di=torch.tensor(rng.normal(size=(2,4)));num=(fn(a+eps*di,b)-fn(a-eps*di,b))/(2*eps);grad_error=abs(float(num.detach()-(a.grad*di).sum()));assert grad_error<1e-5
    files=[*ROOT.glob('src/*.py'),*ROOT.glob('src/*.cpp'),*MODELS.glob('*'),*DATA.glob('*.npz'),DATA/'candidate_bank.npy',protocol,RES/'calibrators.json']
    # Field windows may still be parsing and are audited before use. Core predictions have not been read.
    files=[p for p in files if not p.name.startswith('acn_')]
    assert not list((RES/'predictions').glob('final_*.npz'))
    savej(RES/'scoring_freeze.json',dict(epoch=time.time(),sha256={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in sorted(files)},environment=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,cpu=platform.machine(),threads=torch.get_num_threads()),dev_checks=dict(donor_invariance=obs_invariant,identity_max_A=selfswap,implicit_gradient_error=grad_error,witness=witness())))
if __name__=='__main__':main()
