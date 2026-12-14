"""Assert that production online feature extraction agrees with held-out feature files."""
from cp44_infer import *
from cp43_scene import features
from cp43_keypoints import D


def check():
    meta,tr,va=split();old=read(D/'val.json');ids=sorted(np.random.default_rng(235).choice(sorted(va),36,replace=False).tolist())
    a=np.load(BUILD/'cp41/train.npz');idx=index(list(a['names']),a['v'],sorted(tr),ids)
    def source(n):return np.load(CACHE/(n+'.npy'),mmap_mode='r'),np.unique(labels(n),axis=0)
    def one(n):
        im=read_image(ROOT/'data/Train2000',meta[n]['name']);p,d=query_features(im);a,b=features(n)
        np.testing.assert_array_equal(p,a);np.testing.assert_array_equal(d,b)
        hits=infer(im,(p,d),idx[n],source)
        for h,ref in zip(hits,old[n],strict=True):
            for r,base in zip(h,ref,strict=True):
                assert abs(r.pop('sim')-base.pop('sim'))<2.e-6
                assert r==base,n
        return sum(map(len,hits))
    with ThreadPoolExecutor(4) as pool:total=sum(pool.map(one,ids))
    assert total>0;print('Held-out replay',len(ids),'images',total,'identical registration records')

if __name__=='__main__':check()
