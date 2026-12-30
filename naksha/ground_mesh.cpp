// Local topology for well-conditioned progressive TINs. No modifications to input.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <numeric>
#include <limits>
#include <emmintrin.h>
#include <omp.h>

namespace {
using I=int32_t;
using K=uint64_t;
using Face=std::array<I,3>;
struct P { double x,y; };
struct Uncertain {};
struct Item { K key; I id; };
static K spread(K x) {
    x=(x|(x<<16)) & 0x0000ffff0000ffffULL;
    x=(x|(x<< 8)) & 0x00ff00ff00ff00ffULL;
    x=(x|(x<< 4)) & 0x0f0f0f0f0f0f0f0fULL;
    x=(x|(x<< 2)) & 0x3333333333333333ULL;
    return (x|(x<<1)) & 0x5555555555555555ULL;
}
struct Mesh {
    const double *xyz;
    I n,workers;
    double magnitude=1;
    std::vector<Face> face,nb;
    std::vector<I> stamp,hint;
    std::vector<Item> items;
    std::vector<I> cuts;
    std::vector<I> pending;
    I epoch=1;
    P pt(I i) const {return {xyz[3LL*i],xyz[3LL*i+1]};}
    Mesh(const double *x,I count,I budget):xyz(x),n(count),workers(budget),hint(n,0) {}
    double orient(I a,I b,I c) const {
        P p=pt(a),q=pt(b),r=pt(c);
        double l=(q.x-p.x)*(r.y-p.y), h=(q.y-p.y)*(r.x-p.x);
        double d=l-h;
        if (!(std::abs(d)>1.e-14*(std::abs(l)+std::abs(h)))) throw Uncertain{};
        return d;
    }
    // Fail closed for near-circular configurations and Qhull lifting uncertainty.
    bool inside(I a,I b,I c,I d) const {
        P o=pt(d),p=pt(a),q=pt(b),r=pt(c);
        double x=p.x-o.x,y=p.y-o.y,u=q.x-o.x,v=q.y-o.y,h=r.x-o.x,k=r.y-o.y;
        double aa=x*x+y*y,bb=u*u+v*v,cc=h*h+k*k;
        double det=aa*(u*k-v*h)+bb*(h*y-k*x)+cc*(x*v-y*u);
        double span=std::max({aa,bb,cc});
        if (!(std::abs(det)>2.e-13*span*(span+magnitude*magnitude))) throw Uncertain{};
        return det>0;
    }
    struct Part {std::vector<I> hull; std::vector<Face> faces;};
    // Alternating axis median subdivision. Both halves share a CCW frame.
    Part build(I* v,I count,int axis,int budget) const {
        auto less=[&](I a,I b){
            P p=pt(a),q=pt(b);
            if(axis) return p.y!=q.y?p.y<q.y:p.x>q.x;
            return p.x!=q.x?p.x<q.x:p.y<q.y;
        };
        Part result;
        if(count<=3){
            std::sort(v,v+count,less);
            result.hull.assign(v,v+count);
            if(count==3){
                if(orient(v[0],v[1],v[2])<0) std::swap(result.hull[1],result.hull[2]);
                result.faces.push_back({result.hull[0],result.hull[1],result.hull[2]});
            }
            return result;
        }
        I m=count/2;
        std::nth_element(v,v+m,v+count,less);
        const I pivot=v[m];
        Part left,right;
        if(count>=4096 && budget>1){
            int failed=0;
            #pragma omp parallel for num_threads(2) reduction(+:failed)
            for(int side=0;side<2;side++){
                try {
                    if(side) right=build(v+m,count-m,1-axis,1);
                    else left=build(v,m,1-axis,1);
                } catch(...) {failed++;}
            }
            if(failed) throw Uncertain{};
        } else {
            left=build(v,m,1-axis,1);
            right=build(v+m,count-m,1-axis,1);
        }
        auto &L=left.hull,&R=right.hull;
        std::vector<I> all=L;
        all.insert(all.end(),R.begin(),R.end());
        std::sort(all.begin(),all.end(),less);
        auto &H=result.hull;
        for(int pass=0;pass<2;pass++){
            size_t base=H.size();
            for(I id:all){
                while(H.size()>=base+2 && orient(H[H.size()-2],H.back(),id)<0) H.pop_back();
                H.push_back(id);
            }
            H.pop_back();
            std::reverse(all.begin(),all.end());
        }
        auto &out=result.faces;
        out=std::move(left.faces);
        out.reserve(out.size()+right.faces.size()+all.size());
        out.insert(out.end(),right.faces.begin(),right.faces.end());
        I start=-1,end=-1,visible=0;
        for(I i=0;i<I(H.size());i++){
            bool a=less(H[i],pivot), b=less(H[(i+1)%H.size()],pivot);
            if(a) ++visible;
            if(a&&!b) start=i;
            if(!a&&b) end=i;
        }
        if(start<0||end<0) throw Uncertain{};
        size_t l=std::find(L.begin(),L.end(),H[start])-L.begin();
        size_t r=std::find(R.begin(),R.end(),H[(start+1)%H.size()])-R.begin();
        if(l==L.size()||r==R.size()) throw Uncertain{};
        I lastL=H[(end+1)%H.size()], lastR=H[end];
        size_t guard=all.size();
        I leftSteps=I(L.size())-visible+1, rightSteps=I(R.size())-(I(H.size())-visible)+1;
        while(leftSteps || rightSteps){
            if(guard--==0) throw Uncertain{};
            size_t ll=(l+1)%L.size(),rr=(r+R.size()-1)%R.size();
            I a=L[l],b=R[r];
            bool canL=leftSteps && orient(a,b,L[ll])>0;
            bool canR=rightSteps && orient(a,b,R[rr])>0;
            if(!canL&&!canR) throw Uncertain{};
            if(canL && (!canR || !inside(a,b,L[ll],R[rr]))){
                out.push_back({a,b,L[ll]});l=ll;--leftSteps;
            } else {out.push_back({a,b,R[rr]});r=rr;--rightSteps;}
        }
        if(L[l]!=lastL||R[r]!=lastR) throw Uncertain{};
        if(out.size()+H.size()+2!=size_t(count)*2) throw Uncertain{};
        return result;
    }

    // nb[t][i] is the face across the directed edge v[i] -> v[i+1].
    I back(I a,I b) const {
        for(I i=0;i<3;++i) if(nb[a][i]==b) return i;
        throw Uncertain{};
    }
    void relink(I side,I from,I to){
        if(side>=0) nb[side][back(side,from)]=to;
    }
    void push(I t) {
        stamp[t]=epoch;
        for(int j=0;j<3;j++) if(nb[t][j]>=0) pending.push_back(3*t+j);
    }
    void lawson(){
        size_t guard=64*(pending.size()+face.size()+1);
        while(!pending.empty()){
            if(guard--==0) throw Uncertain{};
            I code=pending.back(); pending.pop_back();
            I t=code/3,i=code%3,s=nb[t][i];
            if(s<0) continue;
            I j=back(s,t);
            I a=face[t][i],b=face[t][(i+1)%3],c=face[t][(i+2)%3],d=face[s][(j+2)%3];
            if(!inside(a,b,c,d)) continue;
            if(orient(c,d,b)<=0 || orient(d,c,a)<=0) throw Uncertain{};
            I bc=nb[t][(i+1)%3],ca=nb[t][(i+2)%3],ad=nb[s][(j+1)%3],db=nb[s][(j+2)%3];
            relink(ca,t,s);relink(db,s,t);
            face[t]={c,d,b};nb[t]={s,db,bc};
            face[s]={d,c,a};nb[s]={t,ca,ad};
            push(t);push(s);
        }
    }
    void init(const I* seed,I ns){
        std::vector<I> order(seed,seed+ns);
        P lo=pt(0),hi=lo;
        for(I i=0;i<n;i++){
            P p=pt(i);
            lo={std::min(lo.x,p.x),std::min(lo.y,p.y)};
            hi={std::max(hi.x,p.x),std::max(hi.y,p.y)};
        }
        magnitude=std::max({1.,std::abs(lo.x),std::abs(hi.x),std::abs(lo.y),std::abs(hi.y)});
        double extent=std::max(hi.x-lo.x,hi.y-lo.y);
        if(!(extent>0) || magnitude>32*extent || magnitude>1.e30) throw Uncertain{};
        auto seedMesh=build(order.data(),ns,0,workers);
        face=std::move(seedMesh.faces);
        nb.resize(face.size(),Face{-1,-1,-1});stamp.resize(face.size(),epoch);
        std::unordered_map<K,I> open;
        for(I t=0;t<I(face.size());t++){
            for(I j=0;j<3;j++){
                I a=face[t][j],b=face[t][(j+1)%3];
                K key=(K(std::min(a,b))<<32)|K(std::max(a,b));
                auto pair=open.emplace(key,3*t+j);
                if(!pair.second){
                    I code=pair.first->second;
                    if(face[code/3][code%3]!=b) throw Uncertain{};
                    nb[t][j]=code/3;nb[code/3][code%3]=t;
                    open.erase(pair.first);
                }
            }
        }
        if(open.size()!=seedMesh.hull.size()) throw Uncertain{};
        for(I t=0;t<I(face.size());t++) push(t);
        lawson();
        // SIMD normalize XY for indexing only. All tests use the input doubles.
        items.resize(n);
        #pragma omp parallel for schedule(static) num_threads(workers) if(n>32768)
        for(I i=0;i<n;i++){
            __m128d xy=_mm_loadu_pd(xyz+3LL*i);
            __m128d grid=_mm_mul_pd(_mm_sub_pd(xy,_mm_set_pd(lo.y,lo.x)),_mm_set1_pd(65535./extent));
            __m128i q=_mm_cvttpd_epi32(grid);
            items[i]={spread(uint32_t(_mm_cvtsi128_si32(q))) | (spread(uint32_t(_mm_cvtsi128_si32(_mm_srli_si128(q,4))))<<1),i};
        }
        std::sort(items.begin(),items.end(),[](Item a,Item b){return a.key==b.key?a.id<b.id:a.key<b.key;});
        cuts.push_back(0);partition(0,n,30);
    }
    void partition(I a,I b,I shift){
        if(b-a<=512 || shift<0){cuts.push_back(b);return;}
        for(I i=a;i<b;){
            I e=i+1;
            while(e<b && (items[e].key>>shift)==(items[i].key>>shift)) ++e;
            partition(i,e,shift-2);i=e;
        }
    }
    I locate(I p,I t) const {
        for(int it=0;it<4096;it++){
            auto f=face[t];
            double det=orient(f[0],f[1],f[2]);
            int exit=-1;
            bool boundary=false;
            for(int j=0;j<3;j++){
                P a=pt(f[j]),b=pt(f[(j+1)%3]),q=pt(p);
                double l=(b.x-a.x)*(q.y-a.y),r=(b.y-a.y)*(q.x-a.x);
                double eps=2.e-9*det+1.e-14*(std::abs(l)+std::abs(r));
                if(l-r < -eps){exit=j;break;}
                if(!(l-r>eps)) boundary=true;
            }
            if(exit<0){if(boundary) throw Uncertain{};return t;}
            t=nb[t][exit];if(t<0) return -1;
        }
        throw Uncertain{};
    }
    void insert(I p){
        I t=locate(p,hint[p]);if(t<0) throw Uncertain{};
        auto f=face[t],b=nb[t];
        I s=I(face.size()),u=s+1;
        relink(b[1],t,s);relink(b[2],t,u);
        face[t]={f[0],f[1],p};nb[t]={b[0],s,u};
        face.push_back({f[1],f[2],p});nb.push_back({b[1],u,t});
        face.push_back({f[2],f[0],p});nb.push_back({b[2],t,s});
        stamp.push_back(epoch);stamp.push_back(epoch);
        push(t);push(s);push(u);lawson();
    }
    int query(const uint8_t* active,I* out,bool all){
        int failed=0;
        #pragma omp parallel for schedule(dynamic,4) num_threads(workers) reduction(+:failed)
        for(I k=0;k<(I)cuts.size()-1;k++){
            I last=0;
            try{
                for(I pos=cuts[k];pos<cuts[k+1];pos++){
                    I i=items[pos].id;
                    if(!active[i] || hint[i]<0) continue;
                    if(!all && stamp[hint[i]]!=epoch) continue;
                    I t=locate(i,epoch==1?last:hint[i]);
                    hint[i]=t;
                    if(t>=0){last=t;out[i]=t;}
                }
            }catch(...){failed++;}
        }
        return failed==0;
    }
};
}
#define API extern "C" __declspec(dllexport)
API void* tin_start(const double* data,I n,const I* seed,I ns,I workers){
    if(!data||!seed||n<3||n>250000000||ns<3||ns>n||workers<1) return nullptr;
    Mesh *m=nullptr;
    try{
        for(I i=0;i<ns;i++) if(seed[i]<0||seed[i]>=n) return nullptr;
        m=new Mesh(data,n,workers);m->init(seed,ns);return m;
    }catch(...){delete m;return nullptr;}
}
API int tin_step(Mesh* m,const I* add,I count,const uint8_t* active,I* result,int all){
    if(!m||!active||!result||count<0||count>m->n) return 0;
    try{
        if(count){
            m->epoch++;
            for(I j=0;j<count;j++){
                if(add[j]<0||add[j]>=m->n||m->hint[add[j]]<0) return 0;
                m->insert(add[j]);
            }
        }
        return m->query(active,result,all);
    }catch(...){return 0;}
}
API const Face* tin_faces(Mesh* m,I* count){*count=I(m->face.size());return m->face.data();}
API void tin_end(Mesh* m){delete m;}
