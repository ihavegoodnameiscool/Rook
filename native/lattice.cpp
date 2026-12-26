// Static incidence features for one position. No make/unmake, successor
// states, opponent policy, exchange sequence, mate rule or position scoring.
using U=unsigned long long;
using Byte=unsigned char;
using I=signed char;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
extern "C" void* memset(void* ptr,int v,decltype(sizeof(0)) n){
    auto p=(volatile Byte*)ptr;while(n--)*p++=v;return ptr;
}
#else
#define API extern "C"
#endif
inline U bit(int i){return 1ULL<<i;}
inline int pop(U& m){int i=__builtin_ctzll(m);m&=m-1;return i;}
inline int cnt(U m){return __builtin_popcountll(m);}
inline int mx(int x,int y){return x>y?x:y;}
inline int mn(int x,int y){return x<y?x:y;}
inline int mag(int a){return mx(a,-a);}
enum {P=1,N,B,R,Q,K};
constexpr int value[]={0,1,3,3,5,9,18};
static U between[64][64],pattern[8][64],ray[8][64];
API void setup(){
    for(int s=0;s<64;s++){
        for(int d=0;d<8;d++){
            int x[]={1,0,1,-1,-1,0,-1,1},y[]={0,1,1,1,0,-1,-1,-1};
            int f=s%8+x[d],r=s/8+y[d];
            while(unsigned(f)<8&&unsigned(r)<8){
                int t=r*8+f;
                between[s][t]=ray[d][s];
                ray[d][s]|=bit(t);
                f+=x[d];r+=y[d];
            }
            pattern[d%4<2?R:B][s]|=ray[d][s];
            pattern[Q][s]|=ray[d][s];
        }
        for(int t=0;t<64;t++){
            int x=mag(t%8-s%8),y=t/8-s/8;
            if(x*mag(y)==2)pattern[N][s]|=bit(t);
            if(mx(x,mag(y))==1)pattern[K][s]|=bit(t);
            if(x==1&&mag(y)==1)pattern[y==1?P:7][s]|=bit(t);
        }
    }
}
template<int D> inline U cut(int s,U occ){
    U a=ray[D][s],hit=a&occ;
    return hit?a^ray[D][D<4?__builtin_ctzll(hit):63-__builtin_clzll(hit)]:a;
}
inline U rook(int s,U occ){return cut<0>(s,occ)|cut<1>(s,occ)|cut<4>(s,occ)|cut<5>(s,occ);}
inline U bishop(int s,U occ){return cut<2>(s,occ)|cut<3>(s,occ)|cut<6>(s,occ)|cut<7>(s,occ);}
inline U filter(int s,int p,U occ){
    if(p==R)return rook(s,occ);
    if(p==B)return bishop(s,occ);
    if(p==Q)return rook(s,occ)|bishop(s,occ);
    return pattern[p][s];
}
struct Peaks{
    int top=0,next=0;
    void add(int n){if(n>top){next=top;top=n;}else next=mx(next,n);}
};
constexpr int WIDTH=128;
struct Graph{
    U side[2],kind[7],occ;
    U out[64],in[64],lock[64],expose[64];
    int king[2];
    Byte type[64];
    int price(int i)const{return value[type[i]];}
    int least(U m)const{
        if(!m)return 0;
        if(m&kind[P])return 1;
        if(m&(kind[N]|kind[B]))return 3;
        if(m&kind[R])return 5;
        if(m&kind[Q])return 9;
        return 18;
    }
    // Current pressure minus the cheapest contact cost on defended squares.
    int pressure(int worth,U attacks,U guards)const{
        return !attacks?0:!guards?worth:mx(0,worth-least(attacks));
    }
    U sliders(int t,U blocked)const{
        return (rook(t,blocked)&(kind[R]|kind[Q]))|(bishop(t,blocked)&(kind[B]|kind[Q]));
    }
    U safe(U attackers,int t)const{
        U x=attackers;
        while(x){
            int s=pop(x);
            if(lock[s]&&!(lock[s]&bit(t)))attackers^=bit(s);
        }
        return attackers;
    }
    bool init(const Byte* input){
        for(int i=0;i<64;i++)if(int code=input[i]){
            if(code>12)return false;
            int p=type[i]=(code-1)%6+1;
            side[code>6]|=bit(i);kind[p]|=bit(i);
            if(p==K)king[code>6]=i;
        }
        occ=side[0]|side[1];
        if(cnt(kind[K]&side[0])!=1||cnt(kind[K]&side[1])!=1)return false;
        U a=occ;
        while(a){
            int i=pop(a);
            int p=type[i];
            U m=out[i]=filter(i,(p==P&&(side[1]&bit(i)))?7:p,occ);
            while(m)in[pop(m)]|=bit(i);
            if(p>=B&&p<=Q){
                U lines=pattern[p][i]&occ;
                while(lines){
                    int j=pop(lines);
                    U sole=between[i][j]&occ;
                    if(cnt(sole)!=1)continue;
                    int h=pop(sole);
                    expose[h]|=bit(j);
                    if(type[j]==K&&((side[0]>>i&1)!=(side[0]>>j&1))
                       &&((side[0]>>h&1)==(side[0]>>j&1)))lock[h]=between[i][j]|bit(i);
                }
            }
        }
        return true;
    }
    // Geometric support of the policy tensor. Contains pinned and unsafe
    // actions too. Only the external selector receives a legal move mask.
    U support(int s,const Byte* aux)const{
        int p=type[s];U m=out[s]&~side[0];
        if(p==P){
            m&=side[1];
            if(aux[1]>0&&aux[1]<=8)m|=out[s]&bit(39+aux[1]);
            if(s<56&&!(occ&bit(s+8))){
                m|=bit(s+8);
                if(s/8==1&&!(occ&bit(s+16)))m|=bit(s+16);
            }
        }else if(p==K&&s==4){
            if((aux[0]&1)&&!(occ&0x60))m|=bit(6);
            if((aux[0]&2)&&!(occ&0x0e))m|=bit(2);
        }
        return m;
    }
    // Pair incidence. A source can be a unique ray blocker, and an empty
    // destination can intercept a different ray. Both use the input graph.
    void describe(int s,int t,I* dst,Byte* tags)const{
        U us=side[0],them=side[1],S=bit(s),T=bit(t),other=~(S|T);
        int k=king[1],p=type[s],q=(p==P&&t>=56)?Q:p;
        int gain=price(t)+(q!=p?8:0),cost=value[q];
        U ring=pattern[K][k];
        U patternT=filter(t,q,occ&~S);
        U before=out[s],added=patternT&~before&other,lost=before&~patternT&other;
        U latent=sliders(t,occ&~S)&~in[t];
        U contacts=(in[t]|latent)&~S;
        U guards=safe(contacts&us,t);
        U threats=safe(contacts&them&~kind[K],t);
        U direct=patternT&bit(k);
        U unmask=sliders(k,occ&~S)&us&~S&~in[k];
        if(unmask&&(between[__builtin_ctzll(unmask)][k]&T))unmask=0;
        bool check=direct||unmask;
        // Compute coverage of the fixed nine-cell king stencil. No king moves.
        U emptyRing=ring&~them,holes=0,newholes=0,shelter=0;
        U zone=ring;
        while(zone){
            int j=pop(zone);U J=bit(j);
            U visible=(in[j]|sliders(j,occ&~bit(k)))&us;
            if(!visible)holes|=J;
            U stationary=(visible|sliders(j,occ&~(bit(k)|S)))&us&~S;
            U rays=stationary&(kind[B]|kind[R]|kind[Q]);
            while(rays){int a=pop(rays);if(between[a][j]&T)stationary&=~bit(a);}
            if(!stationary)shelter|=J;
        }
        U ringFilter=filter(t,q,occ&~(S|bit(k)));newholes=(shelter&~ringFilter)&(emptyRing|T);
        holes&=emptyRing;
        bool weakKingContact=!!(newholes&T);
        if(weakKingContact)threats|=bit(k);
        int free=cnt(newholes),low=least(threats),supporters=cnt(guards);
        int risk=pressure(cost,threats,guards);
        // Static corridor intersections. A pawn's forward pattern and its
        // diagonal pressure are different. Ignore blocked forward patterns.
        U corridor=direct?between[t][k]:unmask?between[__builtin_ctzll(unmask)][k]:0;
        U cuts=0,walk=corridor;
        while(walk){
            int j=pop(walk);
            U blockers=in[j]&them&~(kind[P]|kind[K]|T);
            if(j<56&&!(occ&bit(j))){
                blockers|=(bit(j+8)&kind[P]&them&~T);
                if(j/8==4&&!(bit(j+8)&occ))blockers|=bit(j+16)&kind[P]&them&~T;
            }
            cuts|=safe(blockers,j);
        }
        // Who controls the highest-value targets, and which square is
        // the only defender or blocker of several different targets?
        Peaks fork,loose,danger,oldDanger,overload,removed,opened,blocked;
        int save=0,drop=0,protect=0,deflect=0,exposed=0,checks=0,pinPressure=0;
        U attacked=0,saved=0,fragile=0,uncovered=0;
        U targets=occ&~kind[K]&other;
        while(targets){
            int j=pop(targets);U J=bit(j);bool foe=them&J;
            U inc=in[j],gone=inc&(S|T),rays=inc&(kind[B]|kind[R]|kind[Q])&other;
            U closed=0;
            while(rays){int a=pop(rays);if(between[a][j]&T)closed|=bit(a);}
            U open=0;
            if(expose[s]&J){
                open=sliders(j,occ&~S)&~inc&other;
                if(open&&(between[__builtin_ctzll(open)][j]&T))open=0;
            }
            U src=safe(inc,j);
            U stand=safe((inc&~(gone|closed))|open,j);
            bool tag=patternT&J;
            U ours=stand&us,opp=stand&them;
            int w=price(j);
            if(foe){
                int cheap=least(ours);
                if(tag)cheap=cheap?mn(cheap,cost):cost;
                int margin=cheap?mx(0,w-(opp?cheap:0)):0;
                loose.add(margin);
                if(margin)attacked|=J;
                if(added&J){
                    fork.add(margin);
                    if(lock[j])pinPressure+=w;
                    if(inc&T)deflect+=w;
                }
                if(open&us){opened.add(margin);uncovered|=J;}
                if((closed&them)||(inc&T))removed.add(margin);
                if(opp&&cnt(opp)==1&&(opp&threats))overload.add(w);
            }else{
                int old=pressure(w,src&them,src&us);
                int now=pressure(w,opp,ours|(tag?S:0));
                danger.add(now);oldDanger.add(old);
                if(now>0)fragile|=J;
                if(now>old){drop+=now-old;exposed++;}
                if(now<old){save+=old-now;saved|=J;}
                if((closed&them)||(inc&T))blocked.add(old);
                if((added&J)&&old)protect++;
            }
        }
        int escape=pressure(price(s),safe(in[s]&them,s),safe(in[s]&us,s));
        int fee=mx(risk,danger.top);
        int net=gain-fee;
        int safeGain=gain-risk;
        int n=cnt(threats);
        int tied=cnt((contacts&them&~kind[K])&~threats);
        int oldRisk=mx(escape,oldDanger.top);
        bool contact=direct&&!corridor;
        int a[]={
          !!direct,!!unmask,!!direct&&!!unmask,check,contact,free,free==0,free==1,free==2,free>=3,
          cnt(holes),cnt(holes&~newholes),cnt(newholes&~holes),cnt(ringFilter&ring),weakKingContact,
          cnt(corridor),cnt(cuts),!cuts,check&&!cuts,check&&!threats,check&&!free,
          check&&!free&&!threats,check&&!cuts&&!threats,
          check&&free==1&&!threats&&!cuts,
          price(s),cost,gain,!!gain,q!=p,p==K&&mag(t-s)==2,p==P&&t==s+16,p==P?t/8:0,
          supporters,n,low,least(guards),tied,cnt(latent&them),cnt(latent&us),!!guards,!!threats,
          supporters-n,low&&low<cost,n>supporters,!!lock[t],!!lock[s],risk,safeGain,
          safeGain<0,safeGain==0,safeGain>0,gain-cost,escape,escape>0,oldRisk,oldDanger.next,
          danger.top,danger.next,fee,net,net<0,net==0,net>0,save,
          drop,protect,exposed,cnt(fragile),cnt(saved),blocked.top,oldRisk-fee,oldRisk>fee,
          fork.top,fork.next,loose.top,loose.next,opened.top,blocked.next,removed.top,overload.top,
          deflect,pinPressure,cnt(attacked),cnt(uncovered),cnt(patternT&them),cnt(patternT&us&other),
          cnt(added&them),cnt(added&us),cnt(lost&them),cnt(lost&us),cnt(added&~occ),cnt(lost&~occ),
          cnt(added&threats),cnt(patternT&guards),cnt(out[t]&us),cnt(out[t]&them),
          net+loose.top,net+loose.next,safeGain+fork.top,loose.top-fee,loose.next-fee,
          check*loose.top,check*fork.top,check*danger.top,check*risk,check*gain,check*net,
          check&&free<=1,check&&n==1,!!threats&&!!guards,!!fork.next,!!loose.next,
          !!(ring&T),!!(ring&S),cnt(added&ring),cnt(lost&ring),cnt(expose[s]&them),cnt(expose[s]&us),
          !!(out[t]&bit(king[0])),!!(out[t]&bit(k)),cnt(in[t]&us),cnt(in[t]&them),cnt(in[s]&us),cnt(in[s]&them),
          cnt(in[king[0]]&them),cnt(occ),cnt(kind[Q]),cnt(kind[P])
        };
        static_assert(sizeof(a)/sizeof(int)==WIDTH);
        for(int i=0;i<WIDTH;i++)dst[i]=mn(100,mx(-100,a[i]));
        U sets[]={added,lost,guards,threats,attacked,fragile,saved,uncovered};
        for(int i=0;i<8;i++)for(int j=0;j<8;j++)tags[i*8+j]=sets[i]>>(8*j);
    }
};
API int encode(int n,const Byte* boards,const Byte* aux,int limit,short* ids,I* facts,Byte* tags){
    int largest=0;
    for(int i=0;i<n;i++){
        Graph g={};if(!g.init(boards+64*i))continue;
        int width=0;U pieces=g.side[0];
        while(pieces){
            int s=pop(pieces);U support=g.support(s,aux+2*i);
            while(support){
                int t=pop(support);
                if(width<limit){
                    int row=i*limit+width;
                    ids[row]=s*64+t;
                    g.describe(s,t,facts+row*WIDTH,tags+row*64);
                }
                width++;
            }
        }
        largest=mx(largest,width);
    }
    return largest;
}
