import ctypes, os, warnings
import numpy as np
import torch
from torch import nn
from scipy.stats import qmc
from data5 import ROOT,DATA
torch.set_num_threads(1)
try:torch.set_num_interop_threads(1)
except RuntimeError:pass
torch.backends.mha.set_fastpath_enabled(False)
F64=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
I64=np.ctypeslib.ndpointer(dtype='int64',flags='C_CONTIGUOUS')
lib=ctypes.CDLL(str(ROOT/'src/fast.so'));lib.replay.argtypes=[ctypes.c_int]*3+[F64]*3
lib.crossed.argtypes=[ctypes.c_int]*2+[F64,I64,I64,I64,F64,F64]
lo=np.array([.45,.50,10.,40.]);hi=np.array([.99,.90,36.,64.])
points=qmc.Sobol(3,scramble=True,seed=5101).random_base2(8)
BANK=np.ascontiguousarray(np.column_stack([points*(hi[:3]-lo[:3])+lo[:3],np.tile([40.,64.],128)]))
UNIT=(BANK-lo)/(hi-lo)
s,t,p,c=(2*UNIT-1).T
FEATURE=torch.tensor(np.column_stack([s,t,p,c,s*t,s*p,t*p,p*c]),dtype=torch.float32)
def replay(z,cmd):
    z=np.ascontiguousarray(z,dtype='d');cmd=np.ascontiguousarray(cmd,dtype='d'); out=np.empty((*z.shape[:2],cmd.shape[-1]))
    lib.replay(len(z),z.shape[1],cmd.shape[-1],z,cmd,out);return out
def prep(x):
    batches=[];ys=[]
    for start in range(0,len(x),96):
        v=x[start:start+96];cmd=v[:,0,:,0]*32; bank=replay(np.broadcast_to(BANK,(len(v),*BANK.shape)),cmd)
        dif=np.abs((v[:,:,None,:8,1]*32-bank[:,None,:,:8])/.5)
        loss=np.where(dif<1,.5*dif*dif,dif-.5).mean(-1)
        batches.append(-loss.astype('f'));ys.append(bank[:,:,-1].astype('f'))
    return torch.from_numpy(np.concatenate(batches)),torch.from_numpy(np.concatenate(ys))
def cross(ib,id,axes,cmd):
    ib=np.ascontiguousarray(ib,dtype='int64');id=np.ascontiguousarray(id,dtype='int64');axes=np.ascontiguousarray(axes,dtype='int64');cmd=np.ascontiguousarray(cmd,dtype='d')
    n,k=ib.shape;out=np.empty((n,k,k,2))
    lib.crossed(n,k,BANK,ib,id,axes,cmd,out);return out
class Net(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm;self.inp=nn.Linear(3,24);self.pos=nn.Parameter(torch.randn(1,9,24)*.02)
        self.att=nn.TransformerEncoderLayer(24,3,48,dropout=0,batch_first=True)
        self.head=nn.Sequential(nn.Linear(24,32),nn.GELU(),nn.Linear(32,1)) if arm.startswith('Legacy') else nn.ModuleList([nn.Linear(24,8),nn.Linear(24,8)])
    def encode(self,x):return self.att(self.inp(x)+self.pos)[:,-1]
    def states(self,x,ell,ybank,sensor=None,no_tilt=False):
        b,w=x.shape[:2];h=self.encode(x.reshape(-1,9,3)).reshape(b,w,24)
        if self.arm.startswith('Legacy'):return self.head(h).squeeze(-1)*32, None
        corr=[2*torch.tanh((head(h)@FEATURE.T)/np.sqrt(8)) for head in self.head]
        if self.arm.startswith('Shared'):corr=[(corr[0]+corr[1])*.5]
        outs=[]
        for tilt in corr:
            logits=ell+(tilt if not no_tilt else 0)
            if sensor is not None:logits=logits-.5*(torch.tensor(BANK[:,2],dtype=logits.dtype)-sensor[:,:,None])**2
            ix=torch.argsort(logits,dim=-1,descending=True,stable=True)[:,:,:16]
            val=logits.gather(-1,ix);weights=val.softmax(-1);cy=ybank[:,None,:].expand(-1,w,-1).gather(-1,ix)
            mean=(weights*cy).sum(-1);outs.append((weights,ix,cy,mean,torch.exp(val.logsumexp(-1)-logits.logsumexp(-1))))
        return outs[0][3],outs
class Transport(torch.autograd.Function):
    @staticmethod
    def forward(ctx,a,b,cost):
        # Double-precision log scalings. Bounded cost makes kernel and its products representable.
        K=torch.exp(-cost/.05); kt=K.transpose(1,2).contiguous()
        loga=a.clamp_min(1e-280).log();logb=b.clamp_min(1e-280).log();v=torch.ones_like(b)
        def mul(k,x):return torch.bmm(k,x.unsqueeze(-1)).squeeze(-1)
        def iterate(v,count):
            for _ in range(count):
                u=(loga-mul(K,v).clamp_min(1e-280).log()).exp();v=(logb-mul(kt,u).clamp_min(1e-280).log()).exp()
            return u,v
        u,v=iterate(v,64); mat=u[:,:,None]*K*v[:,None,:]
        bad=(mat.sum(2)-a).abs().amax(1)>1e-5
        if bad.any():
            u,v=iterate(v,192);mat=u[:,:,None]*K*v[:,None,:]
        bad=((mat.sum(2)-a).abs().amax(1)>1e-5)|((mat.sum(1)-b).abs().amax(1)>1e-5)
        mat=torch.where(bad[:,None,None],a[:,:,None]*b[:,None,:],mat)
        ctx.save_for_backward(a,b,mat,bad);ctx.mark_non_differentiable(bad)
        return mat,bad
    @staticmethod
    def backward(ctx,grad,_):
        a,b,m,bad=ctx.saved_tensors; k=a.shape[1]; mg=m*grad
        top=torch.cat([a.diag_embed(),m[:,:,:-1]],2)
        low=torch.cat([m.transpose(1,2)[:,:-1,:],b[:,:-1].diag_embed()],2)
        sys=torch.cat([top,low],1);rhs=torch.cat([mg.sum(2),mg.sum(1)[:,:-1]],1)
        sol=torch.linalg.solve(sys+torch.eye(2*k-1,dtype=a.dtype)*1e-12,rhs.unsqueeze(-1)).squeeze(-1)
        ga=sol[:,:k];gb=torch.cat([sol[:,k:],torch.zeros_like(a[:,:1])],1)
        return torch.where(bad[:,None],(grad*b[:,None]).sum(2),ga),torch.where(bad[:,None],(grad*a[:,:,None]).sum(1),gb),None
def paired(st,axes,cmd,mode='transport',last=-1):
    ww,ii,cy,*_=st;a=ww[:,0].double(); b=ww[:,last].double(); ib=ii[:,0].detach().numpy();id=ii[:,last].detach().numpy()
    if mode=='map':a=torch.zeros_like(a);b=torch.zeros_like(b);a[:,0]=1;b[:,0]=1
    common=3-np.asarray(axes).sum(1); base=UNIT[ib];donor=UNIT[id]
    a0=np.take_along_axis(base,common[:,None,None],axis=2)[:,:,0]
    a1=np.take_along_axis(donor,common[:,None,None],axis=2)[:,:,0]
    cost=((a0[:,:,None]-a1[:,None,:])**2+(base[:,:,None,3]-donor[:,None,:,3])**2)*.5
    if mode=='transport':w,bad=Transport.apply(a,b,torch.from_numpy(cost))
    else:w=a[:,:,None]*b[:,None,:];bad=torch.zeros(len(a),dtype=torch.bool)
    val=torch.from_numpy(cross(ib,id,axes,cmd))-cy[:,0,:,None,None].double()
    return (w[:,:,:,None]*val).sum((1,2)).float(),w,val,bad
def quant(v,w,p):
    v=np.asarray(v).reshape(len(v),-1);w=np.asarray(w).reshape(len(v),-1);o=np.argsort(v,axis=1,kind='stable');sv=np.take_along_axis(v,o,1);sw=np.take_along_axis(w,o,1).cumsum(1)
    return sv[np.arange(len(v)),(sw>=p).argmax(1)]
def loadnet(arm,seed,kind='fixed'):
    from data5 import MODELS
    net=Net(arm);net.load_state_dict(torch.load(MODELS/f'{arm}_{seed}_{kind}.pt',weights_only=True));return net.eval()
