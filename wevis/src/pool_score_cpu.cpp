// Score five validation folds per configuration using the CP20 flat VLM WBF.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(_WIN32)
#define WEVIS_EXPORT __declspec(dllexport)
#else
#define WEVIS_EXPORT __attribute__((visibility("default")))
#endif

struct Box { double x,y,w,h; };
struct Row { double cls,x,y,w,h,score; };
struct Vote { Box box; double mass; int src; };
struct Cluster { Box box; double mass; unsigned members; };
struct Event { double score; unsigned hits; };
using Classes = std::array<std::vector<Event>,12>;

static double iou(Box a, Box b) {
    double dx=std::min(a.x+a.w/2,b.x+b.w/2)-std::max(a.x-a.w/2,b.x-b.w/2);
    double dy=std::min(a.y+a.h/2,b.y+b.h/2)-std::max(a.y-a.h/2,b.y-b.h/2);
    double inter=std::max(0.,dx)*std::max(0.,dy);
    return inter/(a.w*a.h+b.w*b.h-inter);
}

extern "C" WEVIS_EXPORT void score(int count,int sources,const Row* rows,const int* offsets,
        const double* weights,const int* tile,const int* skip,const int* low,const int* fold,
        const Row* gt,const int* gt_offsets,double* output, int historical, double limit, int protect) {
    std::array<Classes,5> events;
    int counts[5][12]={};
    for(int n=0;n<count;n++){
        int f=fold[n];
        std::array<std::vector<Vote>,24> votes;
        bool tiles=false;
        for(int s=0;s<sources;s++) if(tile[s] && weights[s]>0 && !(low[n]&&skip[s])) tiles=true;
        std::array<std::vector<Box>,12> truth;
        for(int j=gt_offsets[n];j<gt_offsets[n+1];j++){
            auto r=gt[j]; int c=int(r.cls);
            truth[c].push_back({r.x,r.y,r.w,r.h}); counts[f][c]++;
        }
        int active=0;
        for(int s=0;s<sources;s++){
            if(weights[s]<=0)continue;
            active++;
            if(low[n] && skip[s])continue;
            for(int j=offsets[n*sources+s];j<offsets[n*sources+s+1];j++){
                auto r=rows[j];
                bool eligible=r.w*r.h<=limit && !(protect && r.cls==8);
                if(tile[s] && !eligible)continue;
                if(historical && r.score<=0)continue;
                votes[int(r.cls)+(historical && tiles && eligible ? 12 : 0)].push_back({{r.x,r.y,r.w,r.h},weights[s]*r.score,s});
            }
        }
        std::vector<Row> merged;
        for(int bucket=0;bucket<(historical?24:12);bucket++){
            int c=bucket%12;
            auto &v=votes[bucket];
            std::stable_sort(v.begin(),v.end(),[](auto a,auto b){return a.mass>b.mass;});
            std::vector<Cluster> clusters;
            for(auto item:v){
                unsigned bit=1u<<item.src;
                int best=-1; double high=.65;
                for(int j=0;j<(int)clusters.size();j++){
                    auto &g=clusters[j];
                    if(g.members&bit)continue;
                    double match=iou(item.box,g.box);
                    if(match>=high){best=j;high=match;}
                }
                if(best<0){clusters.push_back({item.box,item.mass,bit});continue;}
                auto &g=clusters[best]; auto b=item.box; auto a=g.box;
                double m=g.mass, k=item.mass,t=m+k;
                if(t)g.box={(a.x*m+b.x*k)/t,(a.y*m+b.y*k)/t,(a.w*m+b.w*k)/t,(a.h*m+b.h*k)/t};
                g.mass=t;g.members|=bit;
            }
            for(auto g:clusters){
                double den=0;
                for(int s=0;s<sources;s++)
                    if(historical ? (!(low[n]&&skip[s]) && (!tile[s]||bucket>=12)) : ((g.members&(1u<<s)) || (!(low[n]&&skip[s]) && (!tile[s]||g.box.w*g.box.h<=limit))))den+=weights[s];
                double sc=active==1 ? g.mass/den : std::min(1.,g.mass/den);
                merged.push_back({double(c),g.box.x,g.box.y,g.box.w,g.box.h,sc});
            }
        }
        std::stable_sort(merged.begin(),merged.end(),[](auto a,auto b){return a.score>b.score;});
        if(merged.size()>100)merged.resize(100);
        std::array<std::vector<unsigned>,12> used;
        for(int c=0;c<12;c++)used[c].resize(truth[c].size());
        for(auto r:merged){
            int c=int(r.cls); unsigned hits=0;
            std::vector<double> overlaps;
            for(auto b:truth[c])overlaps.push_back(iou({r.x,r.y,r.w,r.h},b));
            for(int t=0;t<10;t++){
                int best=-1; double high=-1;
                for(int j=0;j<(int)overlaps.size();j++){
                    if(!(used[c][j] & (1u<<t)) && overlaps[j]>high){high=overlaps[j];best=j;}
                }
                if(high>=(50+5*t)/100.){used[c][best]|=1u<<t;hits|=1u<<t;}
            }
            events[f][c].push_back({r.score,hits});
        }
    }
    for(int f=0;f<5;f++){
        double sum=0; int classes=0;
        for(int c=0;c<12;c++){
            int total=counts[f][c]; if(!total)continue; classes++;
            auto &ev=events[f][c];
            std::stable_sort(ev.begin(),ev.end(),[](auto a,auto b){return a.score>b.score;});
            for(int t=0;t<10;t++){
                std::vector<double> precision(total+1);
                int hits=0;
                for(int j=0;j<(int)ev.size();j++)if(ev[j].hits&(1u<<t)){
                    hits++; precision[hits]=double(hits)/(j+1);
                }
                for(int j=total-1;j>=0;j--) precision[j]=std::max(precision[j],precision[j+1]);
                for(int q=0;q<=100;q++){
                    int j=(q*total+99)/100;
                    sum+=precision[j];
                }
            }
        }
        output[f]=classes ? sum/(1010.*classes):0.;
    }
}
