// Single-position features. Each supported edge has a set of incidence changes.
// Piece sets are keyed to ORIGINAL identities, even for promotions and castling.
// No opponent moves, continuations or recursive calls.
#include "crown.cpp"
constexpr int EXTRA=128, FIELDS=DIM+EXTRA, TAGS=192+32*8;
struct Flow {
    U attacked=0,unprotected=0,cheaper=0,shortage=0,stable=0,rescued=0;
    U pinned=0,agents=0,critical=0,multiple=0,loose=0,urgent=0;
    Peaks losses,values,relief;
    int moved=0,unmoved=0,now=0,before=0,overlap=0;
    void piece(int id,int worth,U attackers,U guards,int low,int old,bool locked,bool displaced){
        U J=bit(id);
        int loss=attackers?mx(0,worth-(guards?low:0)):0;
        now+=loss;before+=old;
        if(locked)pinned|=J;
        if(old>loss){rescued|=J;relief.add(old-loss);}
        if(!attackers)return;
        attacked|=J;
        if(!guards)unprotected|=J;
        if(low<worth)cheaper|=J;
        if(cnt(attackers)>cnt(guards))shortage|=J;
        if(cnt(attackers)>1)multiple|=J;
        if(cnt(guards)==1)critical|=guards;
        if(loss){
            loose|=J;
            if(old)stable|=J;
            if(displaced)moved=mx(moved,loss);else unmoved=mx(unmoved,loss);
            if(loss>=3)urgent|=J;
            overlap+=cnt(agents&attackers);
            agents|=attackers;
        }
        values.add(worth);losses.add(loss);
    }
    void store(I* row,U* sets)const{
        U a[]={attacked,unprotected,cheaper,shortage,stable,rescued,pinned,agents,
               critical,multiple,loose,urgent};
        for(int i=0;i<12;i++)sets[i]=a[i];
        int v[]={losses.top,losses.next,values.top,values.next,moved,unmoved,now,before,now-before,
            relief.top,relief.next,overlap,cnt(attacked),cnt(unprotected),cnt(cheaper),cnt(shortage),
            cnt(stable),cnt(rescued),cnt(pinned),cnt(agents),cnt(critical),cnt(multiple),cnt(loose),cnt(urgent),
            cnt(attacked&pinned),cnt(pinned&shortage),cnt(urgent&stable),cnt(shortage&~loose)};
        static_assert(sizeof(v)/sizeof(int)==28);
        for(int i=0;i<28;i++)row[i]=mn(100,mx(-100,v[i]));
    }
};
struct Aegis:Crown {
    // For any original target j, intersect old rays and departing/arriving blockers.
    // Moving identities remain at their source indices in the returned sets.
    struct Edge{
        int s,t,q,r0,r1;
        U src,dst,depart,arrive,stay,aim,companion,pins[64];
        bool castle,ep;
    };
    U contact(int j,const Edge& e,bool pin=true)const{
        U J=bit(j),base=(in[j]|sliders(j,occ&~e.depart))&e.stay;
        U rays=base&(kind[B]|kind[R]|kind[Q]);
        while(rays){int h=pop(rays);if(between[h][j]&e.arrive)base&=~bit(h);}
        if(pin){
            U scan=base;
            while(scan){int h=pop(scan);if(e.pins[h]&&!(e.pins[h]&J))base&=~bit(h);}
        }
        if((e.aim&J)&&(!pin||!e.pins[e.t]||(e.pins[e.t]&J)))base|=e.src;
        if((e.companion&J)&&(!pin||!e.pins[e.r1]||(e.pins[e.r1]&J)))base|=bit(e.r0);
        return base;
    }
    bool ledger(int s,int t,I* x,Byte* bits)const{
        int p=type[s],q=(p==P&&t>=56)?Q:p;
        U S=bit(s),T=bit(t),us=side[0],them=side[1];
        if(T&kind[K])return false;
        bool cast=p==K&&s==4&&mag(t-s)==2;
        int r0=t>s?7:0,r1=(s+t)/2;
        bool ep=p==P&&!(T&occ)&&s%8!=t%8;
        if(ep&&(t<40||t>=48||!(bit(t-8)&kind[P]&them)))return false;
        if(cast&&(!(bit(r0)&us&kind[R])||(in[s]&them)||(in[r1]&them)))return false;
        Edge e={};
        e.s=s;e.t=t;e.q=q;e.r0=r0;e.r1=r1;e.src=S;e.dst=T;e.castle=cast;e.ep=ep;
        e.depart=S|(cast?bit(r0):0)|(ep?bit(t-8):0);
        e.arrive=T|(cast?bit(r1):0);
        e.stay=~(e.depart|e.arrive);
        e.aim=filter(t,q,(occ&~e.depart)|(cast?bit(r1):0));
        e.companion=cast?rook(r1,(occ&~e.depart)|T):0;
        int ours=p==K?t:king[0],theirs=king[1];
        if(contact(ours,e,false)&them)return false;
        for(int c=0;c<2;c++){
            int k=c?theirs:ours;
            U lines=((pattern[B][k]&(kind[B]|kind[Q]))|(pattern[R][k]&(kind[R]|kind[Q])))&side[1-c]&e.stay;
            if(c&&q>=B&&q<=Q&&(pattern[q][k]&T))lines|=T;
            if(c&&cast)lines|=pattern[R][k]&bit(r1);
            while(lines){
                int a=pop(lines);U span=between[k][a],barrier=span&((occ&e.stay)|e.arrive);
                if(cnt(barrier)==1&&((barrier&side[c]&e.stay)||(!c&&(barrier&e.arrive))))
                    e.pins[__builtin_ctzll(barrier)]=span|bit(a)|bit(k);
            }
        }
        U sets[32]={};
        Flow f[2]={};
        U entities=(occ&~kind[K])&(e.stay|S|(cast?bit(r0):0));
        U ownThreat=0,enemyThreat=0,discovered=0;
        while(entities){
            int i=pop(entities);U I0=bit(i);
            int j=i==s?t:cast&&i==r0?r1:i,c=!!(I0&them);
            U a=contact(j,e);
            U hitters=a&side[1-c],helpers=a&side[c];
            int cheap=least(hitters&~S);
            if(hitters&S)cheap=cheap?mn(cheap,value[q]):value[q];
            U old=safe(in[i],i);
            int previous=pressure(price(i),old&side[1-c],old&side[c]);
            f[c].piece(i,i==s?value[q]:price(i),hitters,helpers,cheap,previous,e.pins[j]!=0,i!=j);
            if(c)ownThreat|=hitters;else enemyThreat|=hitters;
            if(hitters&~in[i])discovered|=I0;
        }
        f[0].store(x,sets);f[1].store(x+28,sets+12);
        // King-zone geometry. Count defended contact points, batteries,
        // overloaded coverage and ingress by piece type on both sides.
        for(int c=0;c<2;c++){
            int k=c?theirs:ours;
            U ring=pattern[K][k],support=0,open=0,holes=0,att=0,lone=0,dup=0,unguarded=0;
            U single=0,over=0,marked=0,major=0,knight=0,screen=0;
            U centerKing=c?bit(theirs):bit(king[0]);
            U blocking=c?(them&e.stay):((us&e.stay)|e.arrive);
            U m=ring;
            while(m){
                int j=pop(m);U J=bit(j),a=contact(j,e,false);
                U foes=a&side[1-c],allies=(a&side[c])&~centerKing;
                if(!(J&blocking))open|=J;
                if(foes){
                    att|=J;
                    if(!allies)unguarded|=J;
                    if(cnt(foes)>1)dup|=J;
                    if(cnt(allies)==1){single|=J;over|=marked&allies;marked|=allies;}
                    if(foes&heavy)major|=J;
                    if(foes&kind[N])knight|=J;
                    if(cnt(foes)==1)lone|=foes;
                    if(cnt(foes)>cnt(allies))screen|=J;
                }else if(!(J&blocking))holes|=J;
                if(allies)support|=J;
            }
            sets[24+2*c]=holes;sets[25+2*c]=screen;
            int v[]={cnt(open),cnt(holes),cnt(holes&support),cnt(att),cnt(att&open),cnt(unguarded),
                cnt(dup),cnt(dup&open),cnt(unguarded&open),cnt(major),cnt(knight),cnt(single),
                cnt(over),cnt(screen),cnt(screen&open),cnt(att&blocking),cnt(lone),cnt(lone&f[1-c].loose),
                cnt(holes&~support),!!(contact(k,e,false)&side[1-c])};
            static_assert(sizeof(v)/sizeof(int)==20);
            for(int i=0;i<20;i++)x[56+20*c+i]=v[i];
        }
        // Terminal ranks are target sets. No pawn race is rolled out.
        U pawn=kind[P],remaining=them&e.stay;
        U advanced=pawn&remaining&0xff00ULL;
        U front=advanced>>8;
        U stops=(occ&e.stay)|e.arrive;
        U empty=front&~stops;
        U diagonal=(((advanced&~fileof(0))>>9)|((advanced&~fileof(7))>>7))&((us&e.stay)|e.arrive);
        U run=empty|diagonal,safeRun=0;
        while(run){int j=pop(run);if(!(contact(j,e)&us))safeRun|=bit(j);}
        U high=((us&pawn&e.stay)|(q==P?T:0))&0x00ff000000000000ULL;
        U far=(high<<8)&~stops;
        U clear=0,walk=far;
        while(walk){int j=pop(walk);if(!(contact(j,e)&them))clear|=bit(j);}
        sets[28]=ownThreat;sets[29]=enemyThreat;sets[30]=advanced;sets[31]=discovered;
        int profit=price(t)+ep+8*(q!=p);
        U controlled=f[0].agents&f[1].loose;
        U tactical=f[1].agents&f[0].loose;
        int v[]={cnt(advanced),cnt(empty),cnt(diagonal),cnt(safeRun),cnt(front&T),cnt(front&S),
            cnt(high),cnt(far),cnt(clear),cnt(far&~supportZone[1]),cnt(advanced&passed),cnt(high&passed),
            cnt(f[0].urgent&~S),cnt(f[1].urgent&e.aim),cnt(f[0].attacked&discovered),cnt(f[1].attacked&discovered),
            cnt(controlled),cnt(tactical),cnt(f[0].critical&f[0].loose),cnt(f[1].critical&f[1].loose),
            cnt(f[0].loose&~S),cnt(f[1].loose&~e.aim),cnt(enemyThreat),cnt(ownThreat),
            profit-f[0].losses.top,profit-f[0].unmoved,profit-f[0].moved,
            f[1].losses.next-f[0].losses.top,f[1].losses.top-f[0].losses.top,
            balance+profit-f[0].losses.top,cnt(f[1].agents&S),cnt(f[0].loose&passed)};
        static_assert(sizeof(v)/sizeof(int)==32);
        for(int i=0;i<32;i++)x[96+i]=mn(100,mx(-100,v[i]));
        for(int i=0;i<32;i++)for(int j=0;j<8;j++)bits[i*8+j]=sets[i]>>(8*j);
        return true;
    }
};
API int aegis(int n,const Byte* boards,const Byte* aux,int limit,short* ids,I* facts,Byte* tags){
    int largest=0;
    for(int i=0;i<n;i++){
        Aegis g={};if(!g.init(boards+64*i))continue;
        g.index();
        int width=0;U pieces=g.side[0];
        while(pieces){
            int s=pop(pieces);U m=g.support(s,aux+2*i);
            while(m){
                int t=pop(m);
                I x[EXTRA]; Byte bits[256];
                if(!g.ledger(s,t,x,bits))continue;
                if(width<limit){
                    int r=i*limit+width;
                    ids[r]=s*64+t;
                    g.describe(s,t,facts+r*FIELDS,tags+r*TAGS);
                    g.extend(s,t,facts+r*FIELDS+WIDTH,tags+r*TAGS+64);
                    g.measure(s,t,facts+r*FIELDS+TOTAL,tags+r*TAGS+128);
                    for(int j=0;j<EXTRA;j++)facts[r*FIELDS+DIM+j]=x[j];
                    for(int j=0;j<256;j++)tags[r*TAGS+192+j]=bits[j];
                }
                width++;
            }
        }
        largest=mx(largest,width);
    }
    return largest;
}
