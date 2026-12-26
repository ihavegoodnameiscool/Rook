// Current-position relationships. Keep the first 128 fields identical to Weave.
// No move lists for the opponent, recursive analysis or future board states.
#include "lattice.cpp"
constexpr int TOTAL=224;
inline int distance(int a,int b){return mx(mag(a/8-b/8),mag(a%8-b%8));}
struct Relay:Graph {
    U supportZone[2],doubleZone[2],critical[2],crowded[2],behind[64],duty[64];
    U zone,outer,focus,heavy;
    void prepare(){
        int k=king[1];
        zone=pattern[K][k];
        outer=0;
        U m=zone;
        while(m)outer|=pattern[K][pop(m)];
        outer&=~(zone|bit(k));
        heavy=kind[R]|kind[Q];
        focus=kind[K]|heavy;
        for(int j=0;j<64;j++){
            U J=bit(j);
            for(int c=0;c<2;c++){
                U a=in[j]&side[c],o=in[j]&side[1-c];
                if(a)supportZone[c]|=J;
                if(cnt(a)>=2)doubleZone[c]|=J;
                if(a&&o)crowded[c]|=J;
                if(cnt(a)==1&&(o||((zone|outer)&J))){
                    critical[c]|=J;
                    duty[__builtin_ctzll(a)]|=J;
                }
            }
            // Identify the rear member of each battery pointing through one blocker.
            U blockers=in[j]&occ;
            while(blockers){
                int h=pop(blockers);
                U x=sliders(j,occ&~bit(h))&~in[j];
                behind[j]|=x;
            }
        }
    }
    int peak(U m)const{
        return m&kind[K]?18:m&kind[Q]?9:m&kind[R]?5:m&(kind[B]|kind[N])?3:m?1:0;
    }
    void extend(int s,int t,I* x,Byte* tags)const{
        U S=bit(s),T=bit(t),us=side[0],them=side[1],other=~(S|T);
        int k=king[1],p=type[s],q=(p==P&&t>=56)?Q:p;
        U a=filter(t,q,occ&~S)&other;
        U touch=(in[t]|sliders(t,occ&~S))&other;
        U guards=safe(touch&us,t),d=safe(touch&them,t);
        // A king contact already covered by a stationary piece is only geometric.
        if(guards)d&=~kind[K];
        U da=behind[t]&them&~touch,ga=behind[t]&us&other&~touch;
        int low=least(d),own=least(guards),priceT=value[q];
        U obligations=0,links=0,blockers=0,kingCover=0,dual=0,busy=0,sole=0;
        Peaks demands,latent;
        U m=d;
        while(m){
            int h=pop(m);U H=bit(h);
            U jobs=duty[h]&other;
            U tied=jobs&them&(supportZone[0]|a)&~kind[K];
            U mask=expose[h]&them&focus&other;
            U ring=jobs&zone;
            U challenged=jobs&(a|supportZone[0]);
            if(mask||tied||ring)busy|=H;
            if(tied||mask)sole|=H;
            blockers|=mask;kingCover|=ring;obligations|=tied;
            links|=challenged;dual|=out[h]&a&other;
            demands.add(peak(tied));latent.add(peak(mask));
        }
        U hinge=0,skewer=0,skewerUs=0,screen=0;
        if(q>=B&&q<=Q){
            U chain=pattern[q][t]&occ&other;
            while(chain){
                int j=pop(chain);U J=bit(j);
                U block=between[t][j]&occ&other;
                if(cnt(block)!=1)continue;
                if(J&them){
                    if(block&them){hinge|=block;skewer|=J;}
                    else screen|=block;
                }else if(block&them)skewerUs|=J;
            }
        }
        U forkGuard=a&d,oppin=0;
        m=d;while(m){int h=pop(m);if(lock[h])oppin|=bit(h);}
        U ringT=pattern[K][t],deep=a&outer,near=a&zone;
        U behindSource=expose[s]&other,held=duty[s]&us&other;
        U loose=(them&other)&~supportZone[1],miss=zone&~supportZone[0]&~them;
        U tasks=duty[t]&other;
        U red=near&critical[1],common=near&supportZone[0];
        U targets=a&them&~kind[K];
        int deficit=priceT-price(t);
        int diff=cnt(guards)-cnt(d);
        // Threshold planes describe current contact depth by price. No exchange ordering.
        U light=kind[P]|kind[N]|kind[B],small=kind[P];
        int p1=cnt(guards&small)-cnt(d&small),p3=cnt(guards&light)-cnt(d&light);
        int p5=cnt(guards&(light|kind[R]))-cnt(d&(light|kind[R]));
        int pressure=low?deficit-(guards?low:0):0;
        int u[]={
            cnt(d),cnt(guards),cnt(da),cnt(ga),low,own,least(da),least(ga),
            diff,diff+cnt(ga)-cnt(da),p1,p3,p5,low-own,pressure,pressure>0,
            cnt(d&kind[K]),cnt(d&kind[P]),cnt(d&heavy),cnt(guards&heavy),
            cnt(ga&heavy),cnt(da&heavy),cnt(d&supportZone[0]),cnt(guards&supportZone[1]),
            cnt(busy),cnt(sole),cnt(oppin),cnt(d&~busy),cnt(obligations),cnt(links),cnt(kingCover),cnt(dual&them),
            demands.top,demands.next,latent.top,latent.next,!!(blockers&kind[K]),cnt(obligations&a),cnt(obligations&heavy),cnt(links&zone),
            cnt(forkGuard),cnt(forkGuard&busy),peak(hinge),peak(skewer),peak(skewerUs),cnt(screen),!!(skewer&kind[K]),!!(hinge&d),
            cnt(tasks&zone),cnt(tasks&them),peak(tasks&them),cnt(tasks&a),cnt(held),peak(held),cnt(behindSource&them),peak(behindSource&them),
            distance(t,k),distance(s,k)-distance(t,k),distance(t,king[0]),cnt(ringT&zone),cnt(ringT&supportZone[0]),cnt(ringT&doubleZone[0]),cnt(ringT&them),cnt(ringT&us&~S),
            cnt(near),cnt(deep),cnt(common),cnt(red),cnt(near&miss),cnt(near&loose),cnt(near&~supportZone[1]),cnt(near&doubleZone[1]),
            cnt(zone&supportZone[0]),cnt(zone&doubleZone[0]),cnt(zone&critical[1]),cnt(zone&kind[P]&them),cnt(deep&supportZone[0]),cnt(deep&critical[1]),cnt(deep&them),cnt(deep&~supportZone[1]),
            cnt(targets&loose),cnt(targets&critical[1]),cnt(targets&supportZone[0]),cnt(targets&doubleZone[0]),cnt(targets&doubleZone[1]),cnt(targets&heavy),peak(targets&critical[1]),peak(targets&loose),
            demands.top-deficit,latent.top-deficit,peak(skewer)-deficit,!!d&&!(d&~busy),cnt(d&zone),cnt(guards&zone),cnt(ga&zone),cnt(near&links)
        };
        static_assert(sizeof(u)/sizeof(int)==TOTAL-WIDTH);
        for(int j=0;j<TOTAL-WIDTH;j++)x[j]=mn(100,mx(-100,u[j]));
        U sets[]={obligations,links&zone,blockers,busy,ga|da,hinge|skewer,near|deep,held|behindSource};
        for(int i=0;i<8;i++)for(int j=0;j<8;j++)tags[i*8+j]=sets[i]>>(8*j);
    }
};
API int relay(int n,const Byte* boards,const Byte* aux,int limit,short* ids,I* facts,Byte* tags){
    int largest=0;
    for(int i=0;i<n;i++){
        Relay g={};if(!g.init(boards+64*i))continue;
        g.prepare();
        int width=0;U pieces=g.side[0];
        while(pieces){
            int s=pop(pieces);U m=g.support(s,aux+2*i);
            while(m){
                int t=pop(m);
                if(width<limit){
                    int r=i*limit+width;
                    ids[r]=s*64+t;
                    g.describe(s,t,facts+r*TOTAL,tags+r*128);
                    g.extend(s,t,facts+r*TOTAL+WIDTH,tags+r*128+64);
                }
                width++;
            }
        }
        largest=mx(largest,width);
    }
    return largest;
}
