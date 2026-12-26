// Current-board incidence only. No make/unmake, reply lists or exchange rollouts.
#include "relay.cpp"
constexpr int DIM=352;
inline U fileof(int f){return 0x0101010101010101ULL<<f;}
inline int center(int i){return 14-mag(2*(i%8)-7)-mag(2*(i/8)-7);}
inline int worth(U pieces,const U* kind){
    return cnt(pieces&kind[P])+3*cnt(pieces&(kind[B]|kind[N]))+5*cnt(pieces&kind[R])+9*cnt(pieces&kind[Q]);
}
struct Crown:Relay {
    U weak,passed,hot[2],touches[2],important,home,inner;
    int balance,phase;
    bool runner(int t,int c)const{
        U lanes=fileof(t%8);
        lanes|=((lanes&~fileof(7))<<1)|((lanes&~fileof(0))>>1);
        U front=c?(t<8?0:bit(8*(t/8))-1):(t>=56?0:~(bit(8*(t/8+1))-1));
        return !(lanes&front&side[1-c]&kind[P]);
    }
    void index(){
        prepare();
        balance=worth(side[0],kind)-worth(side[1],kind);
        phase=cnt(kind[N]|kind[B])+2*cnt(kind[R])+4*cnt(kind[Q]);
        home=pattern[K][king[0]];
        inner=0x00003c3c3c3c0000ULL;
        for(int j=0;j<64;j++){
            U J=bit(j);
            if(kind[P]&J && runner(j,!!(J&side[1])))passed|=J;
            if(occ&J){
                int c=!!(side[1]&J);
                if(pressure(price(j),safe(in[j]&side[1-c],j),safe(in[j]&side[c],j)))weak|=J;
            }
            for(int c=0;c<2;c++){
                // A hot square is at the intersection of attack patterns from
                // multiple major targets. Its shape is independent of the action.
                U key=focus&side[1-c];
                U diag=bishop(j,occ),axis=rook(j,occ);
                U kn=pattern[N][j],pn=pattern[c?7:P][j];
                bool fork=cnt(kn&key)>=2||cnt((diag|axis)&key)>=2||cnt(pn&key)>=2;
                if(fork)hot[c]|=J;
                if((kn|diag|axis|pn)&kind[K]&side[1-c])touches[c]|=J;
            }
        }
        important=weak|passed|zone|home|heavy|kind[K]|hot[0]|hot[1];
    }
    void measure(int s,int t,I* row,Byte* tags)const{
        U S=bit(s),T=bit(t),us=side[0],them=side[1],other=~(S|T);
        int p=type[s],q=(p==P&&t>=56)?Q:p;
        bool castle=p==K&&s==4&&mag(t-s)==2;
        bool ep=p==P&&t>=40&&t<48&&!(occ&T)&&t%8!=s%8;
        int rookEnd=(s+t)/2;
        U depart=S|(castle?bit(t>s?7:0):0)|(ep?bit(t-8):0);
        U arrive=T|(castle?bit(rookEnd):0);
        other=~(depart|arrive);
        U aim=filter(t,q,occ&~depart)&other;
        U companion=castle?rook(rookEnd,occ&~depart)&other:0;
        // Pin constraints from the two king rays. Departing and arriving
        // blockers are accounted for as incidences, with no position mutation.
        U holds[64]={};
        for(int c=0;c<2;c++){
            int royal=(!c&&p==K)?t:king[c];
            U aligned=((pattern[R][royal]&(kind[R]|kind[Q]))|
                       (pattern[B][royal]&(kind[B]|kind[Q])))&side[1-c]&other;
            if(c&&q>=B&&q<=Q&&(pattern[q][royal]&T))aligned|=T;
            if(c&&castle)aligned|=(pattern[R][royal]&bit(rookEnd));
            while(aligned){
                int h=pop(aligned);
                U span=between[royal][h];
                U barrier=(span&occ&other)|(span&arrive);
                if(cnt(barrier)==1&&((barrier&side[c]&other)||(!c&&(barrier&arrive))))
                    holds[__builtin_ctzll(barrier)]=span|bit(h)|bit(royal);
            }
        }
        U excess=0,lapse=0,relief=0,burden=0,bait=0,hidden=0,newattack=0,newguard=0;
        U reach=0,deny=0,withdraw=0,stress=0,contest=0;
        Peaks loose,cost,newCost,newPrize,secured,trap,spread;
        int swing=0,up=0,down=0,guardLoss=0,cut=0,open=0;
        U m=other;
        while(m){
            int j=pop(m);U J=bit(j);
            U old=in[j],contacts=old&other;
            // Static line derivative. The origin screens one line, the
            // destination can intersect another. Never build a child board.
            U rays=(contacts|(sliders(j,occ&~depart)&other))&(kind[R]|kind[B]|kind[Q]);
            contacts|=rays;
            while(rays){int a=pop(rays);if(between[a][j]&arrive)contacts&=~bit(a);}
            bool tag=(aim&J)&&(!holds[t]||(holds[t]&J));
            bool rookTag=(companion&J)&&!(between[rookEnd][j]&T)&&(!holds[rookEnd]||(holds[rookEnd]&J));
            U active=contacts,scan=contacts;
            while(scan){
                int h=pop(scan);
                if(holds[h]&&!(holds[h]&J))active&=~bit(h);
            }
            U friends=active&us,adverse=active&them;
            U prior=type[j]==K?old:safe(old,j),ours=prior&us,theirs=prior&them;
            if(prior==active&&!tag&&!rookTag)continue;
            int mine=cnt(friends)+tag+rookTag,opp=cnt(adverse);
            int a0=cnt(ours),b0=cnt(theirs);
            if(mine>a0)newattack|=J;
            if(mine<a0)withdraw|=J;
            if(opp>b0)stress|=J;
            if(opp<b0)deny|=J;
            if(mine>opp&&a0<=b0)reach|=J;
            if(mine<opp&&a0>=b0)lapse|=J;
            if(mine&&opp)contest|=J;
            if(!(J&occ)||J&kind[K])continue;
            int w=price(j),cheap=least(friends);
            if(tag)cheap=cheap?mn(cheap,value[q]):value[q];
            if(rookTag)cheap=cheap?mn(cheap,5):5;
            if(J&them){
                int prev=pressure(w,ours,theirs);
                int now=mine?mx(0,w-(opp?cheap:0)):0;
                if(now>prev){newPrize.add(now-prev);excess|=J;up+=now-prev;}
                if(now<prev)down+=prev-now;
                if(mine>opp&&mine)spread.add(w);
                if(mine&&opp==1){burden|=adverse;trap.add(w);}
                if(mine&&!opp)loose.add(w);
                if(friends&~old){hidden|=J;open++;}
                if(theirs&~adverse)cut++;
                if(mine&&adverse&in[t])bait|=J;
                swing+=now-prev;
            }else{
                int prev=pressure(w,theirs,ours);
                int now=pressure(w,adverse,friends|((tag||rookTag)?S:0));
                if(now>prev){newCost.add(now-prev);guardLoss+=now-prev;}
                if(now<prev){relief|=J;secured.add(prev-now);}
                if(opp>mine)cost.add(w);
                if(mine>a0)newguard|=J;
                swing+=prev-now;
            }
        }
        int k=king[0],kingDest=p==K?t:k;
        U shell=pattern[K][kingDest],e=pattern[K][king[1]];
        U gain=aim&~out[s],lost=out[s]&~aim&other;
        U enemyP=kind[P]&them,ownP=kind[P]&us;
        int r=t/8,f=t%8;
        U lanes=fileof(f),wing=(f>0?fileof(f-1):0)|(f<7?fileof(f+1):0);
        int distOurs=8,distTheirs=8,distWeak=8;
        U pawns=kind[P]&other;
        while(pawns){
            int j=pop(pawns),d=distance(t,j);
            if(bit(j)&us)distOurs=mn(distOurs,d);else distTheirs=mn(distTheirs,d);
            if(bit(j)&(passed|weak))distWeak=mn(distWeak,d);
        }
        U obj=other&weak,otherP=passed&other;
        int material=price(t)+ep+(q!=p?8:0);
        int stats[]={
            balance,phase,!!(balance>2),!!(balance< -2),cnt(ownP),cnt(enemyP),cnt(weak&us),cnt(weak&them),
            swing,up,down,guardLoss,material+swing,newPrize.top,newPrize.next,newCost.top,
            newCost.next,secured.top,secured.next,loose.top,loose.next,cost.top,cost.next,trap.top,
            trap.next,spread.top,spread.next,open,cut,cnt(excess),cnt(hidden),cnt(burden&in[t]),
            cnt(reach),cnt(lapse),cnt(deny),cnt(stress),cnt(contest),cnt(withdraw),cnt(newguard),cnt(newattack),
            cnt(reach&inner),cnt(lapse&inner),cnt(reach&zone),cnt(lapse&home),cnt(newattack&home),cnt(deny&home),cnt(stress&home),cnt(withdraw&home),
            cnt(reach&hot[0]),cnt(lapse&hot[1]),cnt(newattack&hot[0]),cnt(deny&hot[1]),cnt(aim&touches[0]),cnt(gain&touches[0]),cnt(lost&touches[1]),cnt(deny&touches[1]),
            cnt(gain&weak&them),cnt(gain&weak&us),cnt(lost&weak&us),cnt(lapse&heavy&us),cnt(deny&obj),cnt(stress&obj),cnt(aim&otherP),cnt(lapse&otherP),
            cnt(shell&ownP&other),cnt(shell&enemyP&other),cnt(shell&supportZone[1]),cnt(shell&doubleZone[1]),cnt(shell&lapse),cnt(shell&reach),cnt(shell&stress),cnt(shell&deny),
            cnt(e&withdraw),cnt(e&newattack),cnt(e&contest),cnt(e&deny),cnt(e&stress),cnt(e&reach),cnt(e&lapse),cnt(e&newattack&enemyP),
            !!(S&weak),!!(T&weak),!!(S&passed),!!(T&passed),!!(T&hot[0]),!!(T&hot[1]),!!(T&inner),!!(S&inner),
            p==P&&runner(t,0),p==P&&!(ownP&wing),p==P&&!!(ownP&lanes&~S),!!(in[t]&ownP),!!(in[t]&enemyP),cnt(aim&ownP&~S),cnt(aim&enemyP),cnt(lost&ownP),
            !(lanes&ownP&~S),!(lanes&enemyP&~T),distOurs,distTheirs,distWeak,distance(t,king[1]),distance(kingDest,king[1]),distance(kingDest,k),
            center(t),center(t)-center(s),r-s/8,mn(f,7-f),cnt(aim),cnt(gain&~supportZone[1]),cnt(lost&~supportZone[1]),cnt(aim&inner),
            cnt(aim&heavy&other),cnt(aim&~supportZone[1]&~occ),cnt(gain&obj),cnt(aim&burden),cnt(aim&enemyP&passed),cnt(relief&heavy),cnt(excess&heavy),cnt(excess&bait),
            !!(p==K&&mag(t-s)==2),!!(p==K&&phase<7),p==P?distance(56+f,king[1])-(7-r):0,p==P?distance(56+f,k)-(7-r):0,
            p==R&&r==6,cnt(out[s]&~supportZone[1]&~occ),cnt(aim&~occ&hot[0]),cnt(deny&hot[1]&home)
        };
        static_assert(sizeof(stats)/sizeof(int)==DIM-TOTAL);
        for(int i=0;i<DIM-TOTAL;i++)row[i]=mn(100,mx(-100,stats[i]));
        U sets[]={excess,lapse&important,relief,burden,reach&important,deny&important,withdraw&important,newattack&important};
        for(int i=0;i<8;i++)for(int j=0;j<8;j++)tags[i*8+j]=sets[i]>>(8*j);
    }
};
API int crown(int n,const Byte* boards,const Byte* aux,int limit,short* ids,I* facts,Byte* tags){
    int largest=0;
    for(int i=0;i<n;i++){
        Crown g={};if(!g.init(boards+64*i))continue;
        g.index();
        int width=0;U pieces=g.side[0];
        while(pieces){
            int s=pop(pieces);U m=g.support(s,aux+2*i);
            while(m){
                int t=pop(m);
                if(width<limit){
                    int r=i*limit+width;
                    ids[r]=s*64+t;
                    g.describe(s,t,facts+r*DIM,tags+r*192);
                    g.extend(s,t,facts+r*DIM+WIDTH,tags+r*192+64);
                    g.measure(s,t,facts+r*DIM+TOTAL,tags+r*192+128);
                }
                width++;
            }
        }
        largest=mx(largest,width);
    }
    return largest;
}
