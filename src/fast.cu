// Consume the 448-byte legal-action record directly. The 24 incidence
// planes are used for role pooling, the 32 link planes for a linear prior.
// Each thread writes an aligned group of eight exact BF16 zeros or ones.
extern "C" __global__ void expand_bits(int n,const unsigned char* bits,bf* mask,bf* links){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int m=i/448,j=i%448;
    if(j<192){
        unsigned a=bits[i];
        unsigned v[4];
        #pragma unroll
        for(int k=0;k<4;k++)v[k]=((a>>(2*k))&1)*0x3f80u+((a>>(2*k+1))&1)*0x3f800000u;
        *reinterpret_cast<uint4*>(mask+(m*192+j)*8)=make_uint4(v[0],v[1],v[2],v[3]);
    }else{
        // Four threads per square. Write in the order needed by trace_prior.
        int out=j-192,s=out/4,k=(out%4)*8;
        unsigned v[4];
        #pragma unroll
        for(int t=0;t<4;t++){
            int off=m*448+192+(k+2*t)*8+s/8;
            unsigned a=(bits[off]>>(s%8))&1,b=(bits[off+8]>>(s%8))&1;
            v[t]=a*0x3f80u+b*0x3f800000u;
        }
        *reinterpret_cast<uint4*>(links+(m*256+out)*8)=make_uint4(v[0],v[1],v[2],v[3]);
    }
}
// A single binary relation per head. Avoid a full FP32 scaled edge tensor per call.
extern "C" __global__ void edge_bias(int n,const bf* bias,const unsigned char* edges,const float* gain,bf* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=pack(fp(bias[i])+fp(pack(edges[i]*gain[(i>>12)&3])));
}
extern "C" __global__ void edge_grad(int n,const bf* dy,const unsigned char* edges,float* tmp){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float s=sum32(i<n?fp(dy[i])*edges[i]:0.f);
    if(i<n && !(i&31))tmp[i>>5]=s;
}
// A head has 24 features. One warp owns all four heads at a given square.
extern "C" __global__ void norm_pool(int n,const float* x,const float* weight,float* y,float* means,float* inv){
    int t=blockIdx.x*blockDim.x+threadIdx.x,row=t/32,j=t&31;
    if(row>=n)return;
    float vals[4],ss=0;
    #pragma unroll
    for(int h=0;h<4;h++){
        float v=j<24?x[row*96+h*24+j]:0.f;
        vals[h]=v;ss+=v*v;
    }
    float s=rsqrtf(sum32(ss)/96.f+1.e-5f);
    if(!j)inv[row]=s;
    #pragma unroll
    for(int h=0;h<4;h++){
        int k=h*24+j;
        float z=j<24?vals[h]*s*weight[k]:0.f;
        if(j<24)y[row*96+k]=z;
        float avg=sum32(z)/24.f;
        if(!j)means[row*4+h]=avg;
    }
}
extern "C" __global__ void norm_pool_grad(int n,const float* x,const float* weight,const float* inv,
        const float* dy,const float* dm,float* dx,float* dw){
    int t=blockIdx.x*blockDim.x+threadIdx.x,row=t/32,j=t&31;
    if(row>=n)return;
    float s=inv[row],a[4],g[4],p=0.f;
    #pragma unroll
    for(int h=0;h<4;h++)if(j<24){
        int k=h*24+j,i=row*96+k;
        float d=dy[i]+dm[row*4+h]/24.f;
        a[h]=x[i]*s;g[h]=d*weight[k];dw[i]=a[h]*d;
        p+=a[h]*g[h];
    }
    p=sum32(p)/96.f;
    #pragma unroll
    for(int h=0;h<4;h++)if(j<24)dx[row*96+h*24+j]=s*(g[h]-a[h]*p);
}

// One independent thread per float. The permutation is bijective, so its
// transpose needs no atomics. Width/stride are inferred from the array size.
template<bool reverse,bool masked,bool moves>
__device__ void merge_rows(int n, const long long *inverse, float *a,float *b,float *c,float *full){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int stride=n/500, row=i/stride, j=i%stride;
    int rank=(int)inverse[row];
    int width=rank<352?40:(rank<492?56:128);
    int local=moves?(stride/128)*width:stride;
    if(j>=local){
        if(!reverse)full[i]=masked?-10000.f:0.f;
        return;
    }
    float* ptr=rank<352?a+rank*local:(rank<492?b+(rank-352)*local:c+(rank-492)*local);
    if(reverse)ptr[j]=full[i];
    else full[i]=ptr[j];
}
#define MERGE(name,r,m,w) extern "C" __global__ void name(int n,const long long* inv,float* a,float* b,float* c,float* y){merge_rows<r,m,w>(n,inv,a,b,c,y);}
MERGE(restore_moves,false,false,true)
MERGE(restore_logits,false,true,true)
MERGE(restore_rows,false,false,false)
MERGE(split_moves,true,false,true)
MERGE(split_rows,true,false,false)

extern "C" __global__ void token_qkv(int heads,const bf* x,const float* qw,
        const float* kw,bf* q,bf* k,bf* v,float* inv){
    int t=blockIdx.x*blockDim.x+threadIdx.x,h=t>>5,j=t&31;
    if(h>=heads)return;
    int src=(h>>2)*288+(h&3)*24+j;
    int dst=h*24+j;
    float a=j<24?fp(x[src]):0.f,b=j<24?fp(x[src+96]):0.f;
    float u=rsqrtf(sum32(a*a)/24.f+1.e-5f),w=rsqrtf(sum32(b*b)/24.f+1.e-5f);
    if(!j){inv[h*2]=u;inv[h*2+1]=w;}
    if(j<24){
        q[dst]=pack(a*u*qw[j]);k[dst]=pack(b*w*kw[j]);v[dst]=x[src+192];
    }
}
extern "C" __global__ void token_reverse_qkv(int heads,const bf* x,const float* qw,
        const float* kw,const bf* dq,const bf* dk,const bf* dv,const float* inv,bf* dx,float* partial){
    int t=blockIdx.x*blockDim.x+threadIdx.x,h=t>>5,j=t&31;
    __shared__ float part[8][48];
    int warp=threadIdx.x>>5;
    int src=(h>>2)*288+(h&3)*24+j;
    int dst=h*24+j;
    float u=inv[h*2],w=inv[h*2+1];
    float a=0,b=0,r=0,s=0;
    if(j<24){
        a=fp(x[src])*u;b=fp(x[src+96])*w;
        float g=fp(dq[dst]),f=fp(dk[dst]);
        r=g*qw[j];s=f*kw[j];
        part[warp][j]=a*g;part[warp][24+j]=b*f;
        dx[src+192]=dv[dst];
    }
    float da=sum32(r*a)/24.f,db=sum32(s*b)/24.f;
    if(j<24){dx[src]=pack(u*(r-a*da));dx[src+96]=pack(w*(s-b*db));}
    __syncthreads();
    if(threadIdx.x<48){
        float accum=0.f;
        #pragma unroll
        for(int i=0;i<8;i++)accum+=part[i][threadIdx.x];
        partial[blockIdx.x*48+threadIdx.x]=accum;
    }
}

extern "C" __global__ void residual_cast(int rows,const float* x,const bf* update,
        const float* w,float* y,bf* z,float* inv){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t/32;
    if(r>=rows)return;
    int j=t&31,i=r*96+j;
    float a=x[i]+fp(update[i]),b=x[i+32]+fp(update[i+32]),c=x[i+64]+fp(update[i+64]);
    float s=rsqrtf(sum32(a*a+b*b+c*c)/96.f+1.e-5f);
    if(!j)inv[r]=s;
    y[i]=a;y[i+32]=b;y[i+64]=c;
    z[i]=pack(a*s*w[j]);z[i+32]=pack(b*s*w[j+32]);z[i+64]=pack(c*s*w[j+64]);
}
extern "C" __global__ void residual_cast_grad(int rows,const float* y,const float* inv,const float* w,
        const float* dy,const bf* dz,float* dx,bf* du,float* dw){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=t/32;
    if(r>=rows)return;
    int j=t&31,i=r*96+j;
    float s=inv[r],a[3],g[3],sum=0;
    #pragma unroll
    for(int k=0;k<3;k++){
        int p=i+32*k;
        a[k]=y[p]*s;g[k]=fp(dz[p])*w[j+32*k];sum+=g[k]*a[k];dw[p]=fp(dz[p])*a[k];
    }
    sum=sum32(sum)/96.f;
    #pragma unroll
    for(int k=0;k<3;k++){
        int p=i+32*k;
        float d=dy[p]+s*(g[k]-sum*a[k]);
        dx[p]=d;du[p]=pack(d);
    }
}

extern "C" __global__ void norm_pool_cast(int n,const float* x,const float* weight,bf* y,float* means,float* inv){
    int t=blockIdx.x*blockDim.x+threadIdx.x,row=t/32,j=t&31;
    if(row>=n)return;
    float vals[4],ss=0;
    #pragma unroll
    for(int h=0;h<4;h++){
        float v=j<24?x[row*96+h*24+j]:0.f;
        vals[h]=v;ss+=v*v;
    }
    float s=rsqrtf(sum32(ss)/96.f+1.e-5f);
    if(!j)inv[row]=s;
    #pragma unroll
    for(int h=0;h<4;h++){
        int k=h*24+j;
        float z=j<24?vals[h]*s*weight[k]:0.f;
        if(j<24)y[row*96+k]=pack(z);
        float avg=sum32(z)/24.f;
        if(!j)means[row*4+h]=avg;
    }
}
extern "C" __global__ void norm_pool_cast_grad(int n,const float* x,const float* weight,const float* inv,
        const bf* dy,const float* dm,float* dx,float* dw){
    int t=blockIdx.x*blockDim.x+threadIdx.x,row=t/32,j=t&31;
    if(row>=n)return;
    float s=inv[row],a[4],g[4],p=0.f;
    #pragma unroll
    for(int h=0;h<4;h++)if(j<24){
        int k=h*24+j,i=row*96+k;
        float d=fp(dy[i])+dm[row*4+h]/24.f;
        a[h]=x[i]*s;g[h]=d*weight[k];dw[i]=a[h]*d;
        p+=a[h]*g[h];
    }
    p=sum32(p)/96.f;
    #pragma unroll
    for(int h=0;h<4;h++)if(j<24)dx[row*96+h*24+j]=s*(g[h]-a[h]*p);
}

