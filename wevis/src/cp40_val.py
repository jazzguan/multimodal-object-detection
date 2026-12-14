"""Generate strictly held-out outputs at both fusion depths."""
from cp40_local import *


def predict():
    torch.set_num_threads(3);folder=D/'local-v1';a=images();meta=split()[0]
    ck=torch.load(folder/'f0.pt',map_location='cpu',weights_only=True);assert ck['config']['fold']==0 and ck['config']['split']==sha(SPLIT)
    net=Local().eval();net.load_state_dict(ck['net'])
    for tag in ('two400','three53'):
        prior=load(BUILD/'fold0'/(tag+'.json'));out={}
        for n in sorted(set(a)&set(prior)):
            assert meta[n]['fold']==0
            bg=np.load(D/(n+'.npy'));x=channels(a[n],bg[:,:,:3],bg[:,:,3:])
            out[n]=refine(net,x,[r for r in prior[n] if r[0]==10],'cpu')
        dump(folder/(tag+'.json'),out);print(tag,len(out),sum(map(len,out.values())))
if __name__=='__main__':predict()
