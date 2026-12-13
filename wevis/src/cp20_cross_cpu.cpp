// Batch one-vote-per-source WBF. Input and output rows use normalized xywh.
#include "pool_score_cpu.cpp"

struct Detection {
    Row row;
    int source;
    double mass;
};
struct Group {
    Box coordinates;
    double confidence_mass, coordinate_mass;
    unsigned sources;
};

extern "C" WEVIS_EXPORT void fuse_trace(int images, int sources, const Row* rows,
    const int* offsets, const double* weights, const double* coord_weights,
    const double* thresholds, double iou_threshold, double consensus, Row* out, int* ends,
    const double* mask_mult, unsigned* masks) {
    ends[0]=0;
    double denominator=0;
    for(int s=0;s<sources;++s) denominator+=weights[s];
    for(int i=0;i<images;++i) {
        std::array<std::vector<Detection>,12> classes;
        for(int s=0;s<sources;++s) {
            int index=i*sources+s;
            for(int j=offsets[index];j<offsets[index+1];++j) {
                Row r=rows[j];
                if(r.score>0 && r.score>=thresholds[s])
                    classes[int(r.cls)].push_back({r,s,weights[s]*r.score});
            }
        }
        struct Fused { Row row; unsigned mask; };
        std::vector<Fused> result;
        for(int c=0;c<12;++c) {
            auto& detections=classes[c];
            std::stable_sort(detections.begin(),detections.end(),[](auto a,auto b){return a.mass>b.mass;});
            std::vector<Group> groups;
            for(auto d:detections) {
                auto r=d.row;
                Box b={r.x,r.y,r.w,r.h};
                unsigned bit=1u<<d.source;
                double best=iou_threshold;
                Group* match=nullptr;
                for(auto& g:groups) {
                    if(g.sources&bit) continue;
                    double overlap=iou(b,g.coordinates);
                    if(overlap>=best) { best=overlap; match=&g; }
                }
                double m=d.mass*coord_weights[d.source];
                if(!match) {groups.push_back({b,d.mass,m,bit}); continue;}
                auto& g=*match;
                auto a=g.coordinates;
                double k=g.coordinate_mass,t=k+m;
                g.coordinates={(a.x*k+b.x*m)/t,(a.y*k+b.y*m)/t,(a.w*k+b.w*m)/t,(a.h*k+b.h*m)/t};
                g.coordinate_mass=t; g.confidence_mass+=d.mass; g.sources|=bit;
            }
            for(auto g:groups) {
                auto b=g.coordinates;
                double boost=(g.sources&3)==3 ? consensus : 1.;
                if(mask_mult) boost *= mask_mult[g.sources];
                result.push_back({{double(c),b.x,b.y,b.w,b.h,std::min(1.,boost*g.confidence_mass/denominator)},g.sources});
            }
        }
        std::stable_sort(result.begin(),result.end(),[](auto a,auto b){return a.row.score>b.row.score;});
        int keep=std::min(100,int(result.size()));
        for(int j=0;j<keep;++j) {
            out[ends[i]+j]=result[j].row;
            if(masks) masks[ends[i]+j]=result[j].mask;
        }
        ends[i+1]=ends[i]+keep;
    }
}

extern "C" WEVIS_EXPORT void fuse_masked(int images, int sources, const Row* rows,
    const int* offsets, const double* weights, const double* coord_weights,
    const double* thresholds, double iou_threshold, double consensus, Row* out, int* ends,
    const double* mask_mult) {
    fuse_trace(images,sources,rows,offsets,weights,coord_weights,thresholds,
               iou_threshold,consensus,out,ends,mask_mult,nullptr);
}

extern "C" WEVIS_EXPORT void fuse(int images, int sources, const Row* rows,
    const int* offsets, const double* weights, const double* coord_weights,
    const double* thresholds, double iou_threshold, double consensus, Row* out, int* ends) {
    fuse_masked(images,sources,rows,offsets,weights,coord_weights,thresholds,
                iou_threshold,consensus,out,ends,nullptr);
}
