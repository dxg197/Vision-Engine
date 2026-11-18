"""VERBATIM copy of the v43 model code (PE_GADTRN_CIFAR10_3Seed_Colab.ipynb, cell 5).

Do not edit. This is the parity reference that proves vision_engine.model IS the published
architecture: identical parameter counts, identical state_dict keys, identical outputs.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# Model definitions: compact CNN and enhanced PE-GADTRN
class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, stride=1, groups=1, act=True):
        super().__init__(); self.conv=nn.Conv2d(in_ch,out_ch,k,stride=stride,padding=k//2,groups=groups,bias=False); self.bn=nn.BatchNorm2d(out_ch); self.act=nn.SiLU(inplace=True) if act else nn.Identity()
    def forward(self,x): return self.act(self.bn(self.conv(x)))
class SepConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, drop=0.0):
        super().__init__(); self.dw=ConvBNAct(in_ch,in_ch,3,stride,groups=in_ch); self.pw=ConvBNAct(in_ch,out_ch,1,1); self.drop=nn.Dropout2d(drop) if drop>0 else nn.Identity()
    def forward(self,x): return self.drop(self.pw(self.dw(x)))
class CompactCNN(nn.Module):
    def __init__(self, width=64, num_classes=10, drop=0.05):
        super().__init__(); w=width
        self.net=nn.Sequential(ConvBNAct(3,w), SepConvBlock(w,w,1,drop), SepConvBlock(w,2*w,2,drop), SepConvBlock(2*w,2*w,1,drop), SepConvBlock(2*w,3*w,2,drop), SepConvBlock(3*w,3*w,1,drop), SepConvBlock(3*w,4*w,2,drop), SepConvBlock(4*w,4*w,1,drop))
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(4*w,num_classes))
    def forward(self,x): return self.head(self.net(x))

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0): super().__init__(); self.drop_prob=float(drop_prob)
    def forward(self,x):
        if self.drop_prob==0.0 or not self.training: return x
        keep=1.0-self.drop_prob; shape=(x.shape[0],)+(1,)*(x.ndim-1)
        return x.div(keep)*(keep+torch.rand(shape,dtype=x.dtype,device=x.device)).floor_()

class SparseGivensRotation(nn.Module):
    def __init__(self, dim, rounds=2, init_scale=1e-3):
        super().__init__(); self.rounds=rounds; self.thetas=nn.ParameterList()
        for r in range(rounds):
            off=r%2; n=max(0,(dim-1-off+1)//2); self.thetas.append(nn.Parameter(init_scale*torch.randn(n)))
            i=torch.arange(off,off+2*n,2,dtype=torch.long); self.register_buffer(f'i_{r}',i,persistent=False); self.register_buffer(f'j_{r}',i+1,persistent=False)
    def forward(self,x):
        y=x
        for r,theta in enumerate(self.thetas):
            if theta.numel()==0: continue
            i=getattr(self,f'i_{r}'); j=getattr(self,f'j_{r}'); yi=y.index_select(-1,i); yj=y.index_select(-1,j)
            c=torch.cos(theta).view(*([1]*(y.ndim-1)),-1); s=torch.sin(theta).view(*([1]*(y.ndim-1)),-1)
            z=y.clone(); z[...,i]=c*yi-s*yj; z[...,j]=s*yi+c*yj; y=z
        return y

class LowRankTensorGate(nn.Module):
    def __init__(self, dim, rank, drop=0.0, givens_rounds=2):
        super().__init__(); self.rot=SparseGivensRotation(dim,givens_rounds); self.a=nn.Linear(dim,rank,bias=False); self.b=nn.Linear(dim,rank,bias=False); self.out=nn.Linear(rank,dim,bias=False); self.scale=nn.Parameter(torch.ones(rank)); self.drop=nn.Dropout(drop); self.reset_parameters()
    def reset_parameters(self): nn.init.xavier_uniform_(self.a.weight); nn.init.xavier_uniform_(self.b.weight); nn.init.zeros_(self.out.weight)
    def forward(self,x):
        z=self.rot(x); h=F.gelu(self.a(z))*self.b(z); return self.drop(self.out(h*self.scale))

class GeometryTokenMixer(nn.Module):
    def __init__(self, dim, groups=4, drop=0.0):
        super().__init__(); groups=max(1,min(groups,dim))
        while dim%groups!=0 and groups>1: groups-=1
        self.dw=nn.Conv2d(dim,dim,3,padding=1,groups=dim,bias=False); self.pw=nn.Conv2d(dim,dim,1,groups=groups,bias=False); self.bn=nn.BatchNorm2d(dim); self.drop=nn.Dropout(drop)
    def forward(self,x,hw):
        B,N,C=x.shape; H,W=hw; y=x.transpose(1,2).reshape(B,C,H,W).contiguous(); y=F.silu(self.bn(self.pw(self.dw(y)))); return self.drop(y.flatten(2).transpose(1,2).contiguous())

class PEGADTRNBlock(nn.Module):
    def __init__(self, dim, rank, drop=0.0, drop_path=0.0, layer_scale=1e-3, givens_rounds=2):
        super().__init__(); self.n1=nn.LayerNorm(dim); self.geo=GeometryTokenMixer(dim,4,drop); self.n2=nn.LayerNorm(dim); self.mix=LowRankTensorGate(dim,rank,drop,givens_rounds); self.dp=DropPath(drop_path); self.g1=nn.Parameter(layer_scale*torch.ones(dim)); self.g2=nn.Parameter(layer_scale*torch.ones(dim))
    def forward(self,x,hw): x=x+self.dp(self.g1*self.geo(self.n1(x),hw)); x=x+self.dp(self.g2*self.mix(self.n2(x))); return x

class PatchMerge(nn.Module):
    def __init__(self, in_dim, out_dim): super().__init__(); self.norm=nn.LayerNorm(4*in_dim); self.proj=nn.Linear(4*in_dim,out_dim,bias=False)
    def forward(self,x,hw):
        B,N,C=x.shape; H,W=hw; y=x.reshape(B,H,W,C); y=torch.cat([y[:,0::2,0::2,:],y[:,1::2,0::2,:],y[:,0::2,1::2,:],y[:,1::2,1::2,:]],dim=-1); return self.proj(self.norm(y.reshape(B,-1,4*C))),(H//2,W//2)

class PEGADTRNCIFAR(nn.Module):
    def __init__(self, dims=(40,64,88), depths=(2,2,4), ranks=(20,32,44), num_classes=10, drop=0.05, drop_path=0.08, givens_rounds=2):
        super().__init__(); d1,d2,d3=dims
        self.stem=nn.Sequential(nn.Conv2d(3,d1,3,padding=1,bias=False),nn.BatchNorm2d(d1),nn.SiLU(inplace=True),nn.Conv2d(d1,d1,3,stride=2,padding=1,groups=d1,bias=False),nn.Conv2d(d1,d1,1,bias=False),nn.BatchNorm2d(d1),nn.SiLU(inplace=True))
        self.pos=nn.ParameterList([nn.Parameter(torch.zeros(1,16*16,d1)),nn.Parameter(torch.zeros(1,8*8,d2)),nn.Parameter(torch.zeros(1,4*4,d3))])
        rates=torch.linspace(0,drop_path,sum(depths)).tolist(); p=0
        self.s1=nn.ModuleList([PEGADTRNBlock(d1,ranks[0],drop,rates[p+i],givens_rounds=givens_rounds) for i in range(depths[0])]); p+=depths[0]
        self.m1=PatchMerge(d1,d2); self.s2=nn.ModuleList([PEGADTRNBlock(d2,ranks[1],drop,rates[p+i],givens_rounds=givens_rounds) for i in range(depths[1])]); p+=depths[1]
        self.m2=PatchMerge(d2,d3); self.s3=nn.ModuleList([PEGADTRNBlock(d3,ranks[2],drop,rates[p+i],givens_rounds=givens_rounds) for i in range(depths[2])])
        self.norm=nn.LayerNorm(d3); self.head=nn.Linear(d3,num_classes); self.apply(self.init_weights)
        for p0 in self.pos: nn.init.trunc_normal_(p0,std=0.02)
    def init_weights(self,m):
        if isinstance(m,nn.Linear): nn.init.trunc_normal_(m.weight,std=0.02); (nn.init.zeros_(m.bias) if m.bias is not None else None)
        elif isinstance(m,nn.Conv2d): nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
    def forward(self,x):
        y=self.stem(x); B,C,H,W=y.shape; y=y.flatten(2).transpose(1,2).contiguous()+self.pos[0]; hw=(H,W)
        for b in self.s1: y=b(y,hw)
        y,hw=self.m1(y,hw); y=y+self.pos[1]
        for b in self.s2: y=b(y,hw)
        y,hw=self.m2(y,hw); y=y+self.pos[2]
        for b in self.s3: y=b(y,hw)
        return self.head(self.norm(y).mean(1))

