"""Read-only Test1000 checks. ZIP bytes exist only in memory."""
from io import BytesIO
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from cp20_qeval import transfer
from cp20_qrerank import OUT,read_json,pickle,np,json
from cp20_cp21a import REG,aligned,cp_input
from cp20_cp21b import OUT as REF
from cp20_area_package import parse,payload
from cp20_cp18a_3fold import rank_gates
from cp20_phase45_calibration import iou_xywh
from cp20_relstd_cross import RARE


def audit():
    with (OUT/'test.pkl').open('rb') as f:
        base,meta,_=pickle.load(f)
    ids=sorted(base)
    with ZipFile(REF/'packages/vlm/pre/results.zip') as z:
        raw=parse(z)
    cal=read_json(REF/'report.json')['recipe']['calibration']
    leg=aligned(raw,ids,cal['source'],cal['target'])
    tm=read_json(REG/'teammate/test1000.json')
    cp=cp_input(ids,True)
    kind={}
    for n in ids:
        for i,r in enumerate(base[n]):
            v=any(b[0]==r[0] and b[5]>=.01 and iou_xywh(r,b)>=.5 for b in raw[n])
            d=any(b[0]==r[0] and b[5]>=cut and iou_xywh(r,b)>=.5 for src,cut in ((tm,.013),(cp,.04)) for b in src[n])
            kind[n,i]=int(v)-int(d)
    result={}
    reference={}
    for model,(p,order) in {'base':(base,{n:list(range(len(base[n]))) for n in ids}),**transfer('test')}.items():
        buf=BytesIO()
        with ZipFile(buf,'w') as z:
            for n in ids:
                z.writestr(ZipInfo(n+'.txt'),payload(p[n]),compress_type=ZIP_DEFLATED,compresslevel=9)
        with ZipFile(buf) as z:
            assert z.testzip() is None
            rows=parse(z)
        dist={1:[],-1:[],0:[]}
        for n in ids:
            assert sorted(order[n])==list(range(len(base[n])))
            for i,r in zip(order[n],rows[n],strict=True):
                assert r[:5]==base[n][i][:5] and 0<r[5]<=1
                dist[kind[n,i]].append(r[5])
        orig=rank_gates(rows,raw,leg,tm,cp)
        vd=float(np.median(dist[1])/np.median(dist[-1]))
        q=float(np.quantile(dist[1],.99)/np.quantile(dist[-1],.99))
        rate=float(np.mean(np.array(dist[-1])>np.median(dist[1])))
        top=orig['topk_intruders']/orig['topk_total']
        rare={}
        for c,label in RARE.items():
            leaders=sorted([(n,i,r[5]) for n in ids for i,r in zip(order[n],rows[n]) if r[0]==c],
                           key=lambda t:-t[2])[:15]
            if model=='base':
                reference[c]={(n,i) for n,i,_ in leaders}
            assert len({(n,i) for n,i,_ in leaders})==len(leaders)==15
            rare[label]=[dict(image=n,index=i,score=s,mask=meta[n][i][-1],entered=(n,i) not in reference[c])
                         for n,i,s in leaders]
        new=[r for table in rare.values() for r in table if r['entered'] and r['mask'].bit_count()==1]
        size=len(buf.getvalue())/2**20
        result[model]=dict(zip_mib=size,vd=vd,q99=q,d_gt_vm=rate,intrusion=top,rare=rare,singles=new,
                           passed=size<=.8 and vd>=4 and q>=1.42 and rate<=.05 and top<=.015 and not new,
                           top_count=[orig['topk_intruders'],orig['topk_total']])
        print(model,size,vd,q,rate,top,len(new),flush=True)
        if model=='base':
            archived=read_json(REF/'packages/3way/audit.json')
            assert len(buf.getvalue())==archived['bytes']
            for k in ['vd_ratio','q99_ratio','det_gt_med_vlm','topk_intruders','topk_total']:
                assert orig[k]==archived['hard'][k],(k,orig[k],archived['hard'][k])
    (OUT/'test.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    audit()
