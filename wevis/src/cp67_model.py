"""CP67: replace language decoding by spatial detection on isolated WeVis modalities."""
import torch
from torch import nn
from torch.nn import functional as F
from cp63_dense import Detector, block, BINS, STRIDES

BRANCHES={'rgb':(0,), 'ir':(1,), 'depth':(2,), 'tri':(0,1,2)}


class TokenDetector(Detector):
    def __init__(self, name, c=64):
        super().__init__(c)
        self.indices=BRANCHES[name]
        del self.rgb,self.sensor,self.gate,self.detail,self.up,self.down,self.mix
        self.proj=nn.ModuleList(block(256,c,1) for _ in self.indices)
        self.gates=nn.ModuleList(nn.Conv2d(c*2,1,1) for _ in self.indices[1:])
        self.fuse=nn.Sequential(block(c,c),block(c,c))
        self.high=nn.Sequential(block(c,c*4,1),nn.PixelShuffle(2),block(c,c))
        self.lower=nn.ModuleList(nn.Sequential(block(c,c,3,2),block(c,c)) for _ in range(2))
        # Each normal 1920 x 1080 RGB input has a 60 x 34 token grid.
        # Represent boxes in a virtual 960 x 544 plane so stride 16 is one token.
        w,h=960,544
        self.size=torch.tensor([w,h,w,h],dtype=torch.float32)
        grids=[];starts=[];dims=[]
        for s in STRIDES:
            a,b=(w+s-1)//s,(h+s-1)//s
            y,x=torch.meshgrid(torch.arange(b),torch.arange(a),indexing='ij')
            starts.append(sum(map(len,grids)));dims.append([a,b])
            grids.append(torch.stack((x+.5,y+.5,torch.full_like(x,s)),2).reshape(-1,3))
        self.grid=torch.cat(grids);self.starts=torch.tensor(starts);self.dims=torch.tensor(dims)

    def forward(self,bank):
        xs=[]
        for i,layer in zip(self.indices,self.proj,strict=True):
            z=bank[i].float()/22
            z=layer(F.dropout2d(z,.10,self.training).contiguous(memory_format=torch.channels_last))
            if z.shape[-2:]!=(34,60):z=F.interpolate(z.float(),size=(34,60),mode='bilinear',align_corners=False).to(z.dtype)
            xs.append(z)
        v=xs[0]
        for gate,t in zip(self.gates,xs[1:],strict=True):
            a=gate(torch.cat([xs[0],t],1)).sigmoid()
            if self.training:a=a*(torch.rand(len(a),1,1,1,device=a.device)>.18)
            v=v+a*t
        v=v+self.fuse(v)
        levels=[self.high(v),v]
        for layer in self.lower:levels.append(layer(levels[-1]))
        def flat(m):return torch.cat([m(x).flatten(2).transpose(1,2) for x in levels],1).float()
        logits=flat(self.cat);assert logits.size(1)==len(self.grid)
        return logits,flat(self.geom).reshape(len(v),-1,4,BINS)
