// bench158: slice 158 MoE slot band widened past T=36 -- sparse slot GEMV (grid.z = slot,
// indirect dispatch, gg_dec_moe_slg(g)_iq2/iq3) vs the pre-change fallback at the multi-stream
// decode shapes T=48/96/192 (DS41 geometry: 384 experts, top_k 6, iq2/iq3 down 5120x2304 and
// gate_up 4608x5120). macOS/Metal only, kernels directly from libr4d/r4d_ds41_ggml_dec.metal
// (slot) and libr4d/r4d_ds41_ggml.metal (fallback: gg_moe_bf16 scalar at T=48, gg_nax_moe_*
// 64-row tile at T=96/192 -- the base launcher's T >= 16*top_k band; swiglu applied on host for
// gate_up).
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench158.mm -o /tmp/bench158
//   /tmp/bench158 libr4d/r4d_ds41_ggml_dec.metal libr4d/r4d_ds41_ggml.metal
// Medians of alternating 7 x 12-dispatch rounds, same weights/routing/x for both arms;
// maxabs / rel_l2 / bitdiff over the whole bf16 output (sum order differs, bitdiff != 0).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>

struct GgMoeArgs { long x_ld, w_ld, w_es, y_ld, M, N, K, ne, top_k, a_sorted, AR, type, table, nslots;
                   long nn; float limit; };
struct GgSlArgs { long tiles, ne; };

static id<MTLDevice> dev; static id<MTLCommandQueue> q; static NSMutableArray* keep;
static id<MTLBuffer> mk(size_t n){ id<MTLBuffer> b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared]; if(!b){printf("nil %zu\n",n);exit(1);} [keep addObject:b]; return b; }
static void fill_bytes(id<MTLBuffer>b,size_t n,unsigned seed){ unsigned char*p=(unsigned char*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; p[i]=(unsigned char)((s>>16)&63u); } }
static void fill_bf(id<MTLBuffer>b,size_t n,unsigned seed){ unsigned short*p=(unsigned short*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; unsigned e=124u+(s>>24)%5u; p[i]=(unsigned short)((((s>>28)&1u)<<15)|(e<<7)|((s>>16)&0x7fu)); } }
static id<MTLComputePipelineState> pipe(id<MTLLibrary> lib,const char* name){ id<MTLFunction> fn=[lib newFunctionWithName:[NSString stringWithUTF8String:name]]; if(!fn){printf("missing %s\n",name);exit(1);} NSError*e=nil; id<MTLComputePipelineState> p=[dev newComputePipelineStateWithFunction:fn error:&e]; if(!p){printf("pipe err %s %s\n",name,e.localizedDescription.UTF8String);exit(1);} return p; }
static double med(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }
static double mn(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[0]; }
static float bf2f(unsigned short h){ unsigned u=(unsigned)h<<16; float f; memcpy(&f,&u,4); return f; }
static double rel_l2_ref(const std::vector<float>& r, const std::vector<float>& o){
    double num=0, den=0; for(size_t i=0;i<r.size();i++){ double d=(double)o[i]-(double)r[i]; num+=d*d; den+=(double)r[i]*(double)r[i]; }
    return den>0?sqrt(num/den):sqrt(num);
}

/* Deterministic sparse routing: each of AR tokens picks TOPK distinct experts (LCG), rows
 * bucketed by expert so off[] is the prefix and sorted[] the flattened token*TOPK+rank ids. */
static void make_routing(long AR, long NE, long TOPK, unsigned seed, std::vector<int>& off,
                         std::vector<int>& sorted, int* nslots, int* maxcnt, int hist[5]) {
    std::vector<std::vector<int>> rows((size_t)NE);
    std::vector<char> used((size_t)NE, 0);
    unsigned s=seed;
    for (long t=0; t<AR; ++t) {
        std::vector<int> pick;
        while ((long)pick.size() < TOPK) {
            s=s*1103515245u+12345u; int e=(int)((s>>8)%(unsigned)NE);
            if (used[(size_t)e]) continue;
            used[(size_t)e]=1; pick.push_back(e);
        }
        for (size_t k=0;k<pick.size();++k) { used[(size_t)pick[k]]=0; rows[(size_t)pick[k]].push_back((int)(t*TOPK+(long)k)); }
    }
    off.assign((size_t)NE+1, 0);
    sorted.clear(); sorted.reserve((size_t)(AR*TOPK));
    long r=0; int ns=0, mx=0; for(int i=0;i<5;i++) hist[i]=0;
    for (long e=0;e<NE;++e) {
        off[(size_t)e]=(int)r;
        int c=(int)rows[(size_t)e].size();
        for (int x : rows[(size_t)e]) sorted.push_back(x);
        r += c;
        if (c>0) { ++ns; if (c>mx) mx=c; hist[c<4?c:4]++; }
    }
    off[(size_t)NE]=(int)r;
    *nslots=ns; *maxcnt=mx;
}

int main(int argc,char**argv){ @autoreleasepool{
  setbuf(stdout,NULL); keep=[NSMutableArray new]; dev=MTLCreateSystemDefaultDevice(); q=[dev newCommandQueue];
  if(argc<3){printf("usage: bench158 dec.metal ggml.metal\n");return 2;}
  NSError*err=nil; MTLCompileOptions*opt=[MTLCompileOptions new]; opt.languageVersion=(MTLLanguageVersion)(4<<16);
  NSString* sd=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:nil];
  NSString* sg=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[2]] encoding:NSUTF8StringEncoding error:nil];
  id<MTLLibrary> ld=[dev newLibraryWithSource:sd options:opt error:&err]; if(!ld){printf("lib dec %s\n",err.localizedDescription.UTF8String);return 1;}
  id<MTLLibrary> lg=[dev newLibraryWithSource:sg options:opt error:&err]; if(!lg){printf("lib ggml %s\n",err.localizedDescription.UTF8String);return 1;}
  id<MTLComputePipelineState> p_sl=pipe(ld,"gg_dec_moe_slotlist");
  id<MTLComputePipelineState> p_slg2=pipe(ld,"gg_dec_moe_slg_iq2"), p_slg3=pipe(ld,"gg_dec_moe_slg_iq3");
  id<MTLComputePipelineState> p_slgg2=pipe(ld,"gg_dec_moe_slgg_iq2"), p_slgg3=pipe(ld,"gg_dec_moe_slgg_iq3");
  id<MTLComputePipelineState> p_moe=pipe(lg,"gg_moe_bf16");
  id<MTLComputePipelineState> p_nax2=pipe(lg,"gg_nax_moe_iq2_bf16"), p_nax3=pipe(lg,"gg_nax_moe_iq3_bf16");

  const long NE=384, TOPK=6;
  const long gN=4608, gK=5120, gYw=gN/2;
  const long dN=5120, dK=2304, dYw=dN;
  const long grb2=(gK/256)*66, grb3=(gK/256)*98, drb2=(dK/256)*66, drb3=(dK/256)*98;
  id<MTLBuffer> wg2=mk((size_t)4*gN*grb2), wg3=mk((size_t)4*gN*grb3);
  id<MTLBuffer> wd2=mk((size_t)4*dN*drb2), wd3=mk((size_t)4*dN*drb3);
  fill_bytes(wg2,(size_t)4*gN*grb2,71); fill_bytes(wg3,(size_t)4*gN*grb3,72);
  fill_bytes(wd2,(size_t)4*dN*drb2,73); fill_bytes(wd3,(size_t)4*dN*drb3,74);
  id<MTLBuffer> wtab=mk(NE*8), slots=mk(2048*8), ind=mk(64);
  unsigned long* wt=(unsigned long*)[wtab contents];

  auto run_case=[&](const char* tag, bool gated, bool iq3, long T, unsigned seed){
    const long AR=T/TOPK;
    const long N=gated?gN:dN, K=gated?gK:dK, Yw=gated?gYw:dYw;
    const long rb=gated?(iq3?grb3:grb2):(iq3?drb3:drb2);
    const long nrows=N, tiles=(Yw+15)/16;
    const bool a_sorted=!gated;
    std::vector<int> off, sorted; int nslots=0,maxcnt=0,hist[5];
    make_routing(AR,NE,TOPK,seed,off,sorted,&nslots,&maxcnt,hist);
    id<MTLBuffer> wpool=gated?(iq3?wg3:wg2):(iq3?wd3:wd2);
    const unsigned long abase=(unsigned long)[wpool gpuAddress];
    for(long e=0;e<NE;e++) wt[e]=abase+(unsigned long)((e%4)*nrows*rb);
    id<MTLBuffer> x=mk((size_t)(a_sorted?T:AR)*K*2);
    id<MTLBuffer> offb=mk((NE+1)*4), sortedb=mk((size_t)T*4);
    memcpy([offb contents],off.data(),off.size()*4);
    memcpy([sortedb contents],sorted.data(),sorted.size()*4);
    fill_bf(x,(size_t)(a_sorted?T:AR)*K,seed+7);
    id<MTLBuffer> yslot=mk((size_t)T*Yw*2), ybase=mk((size_t)T*N*2);
    memset([yslot contents],0,(size_t)T*Yw*2); memset([ybase contents],0,(size_t)T*N*2);

    GgMoeArgs ma{}; ma.x_ld=K; ma.w_ld=rb; ma.w_es=nrows*rb; ma.y_ld=Yw; ma.M=T; ma.N=N; ma.K=K;
    ma.ne=NE; ma.top_k=TOPK; ma.a_sorted=a_sorted?1:0; ma.AR=a_sorted?T:AR; ma.type=iq3?6:4;
    ma.table=1; ma.nslots=(T+31)/32+NE; ma.nn=Yw; ma.limit=gated?10.0f:0.0f;
    const int ks=((K/128)%8==0)?8:(((K/128)%6==0)?6:8); const int tpt=32*ks;

    id<MTLComputePipelineState> p_slot=gated?(iq3?p_slgg3:p_slgg2):(iq3?p_slg3:p_slg2);
    /* base fallback: T=48 scalar gg_moe_bf16; T>=96 NAX 64 tile (base launcher's
     * T >= 16*top_k band, which both projections fell into at M>6 multi-stream). */
    const bool nax = T >= 16*TOPK;
    GgMoeArgs mb=ma; mb.y_ld=N; mb.nn=0;
    id<MTLBuffer> bb[7]={x,wpool,wtab,sortedb,offb,ybase,x};
    const long nb128=(N+127)/128;

    auto base_once=[&](){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      if (nax) {
        [e setComputePipelineState:iq3?p_nax3:p_nax2];
        for(int i=0;i<6;i++)[e setBuffer:bb[i] offset:0 atIndex:i];
        [e setBytes:&mb length:sizeof mb atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(nb128,NE,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      } else {
        [e setComputePipelineState:p_moe];
        for(int i=0;i<6;i++)[e setBuffer:bb[i] offset:0 atIndex:i];
        [e setBytes:&mb length:sizeof mb atIndex:6];
        [e dispatchThreads:MTLSizeMake(N,T,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
      }
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("base err %s\n",cb.error.localizedDescription.UTF8String);
    };
    GgSlArgs sa{tiles,NE};
    id<MTLBuffer> sb[7]={x,wpool,wtab,sortedb,slots,yslot,x};
    auto slot_once=[&](){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      [e setComputePipelineState:p_sl]; [e setBuffer:offb offset:0 atIndex:0]; [e setBuffer:slots offset:0 atIndex:1];
      [e setBuffer:ind offset:0 atIndex:2]; [e setBytes:&sa length:sizeof sa atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
      [e setComputePipelineState:p_slot];
      for(int i=0;i<6;i++)[e setBuffer:sb[i] offset:0 atIndex:i];
      [e setBytes:&ma length:sizeof ma atIndex:6];
      [e dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(tpt,1,1)];
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("slot err %s\n",cb.error.localizedDescription.UTF8String);
    };
    base_once(); slot_once();
    /* compare: slot output [T,Yw] vs base output (swiglu for gate_up) */
    std::vector<float> ref((size_t)T*Yw), got((size_t)T*Yw);
    const unsigned short* yb=(const unsigned short*)[ybase contents];
    const unsigned short* ys=(const unsigned short*)[yslot contents];
    long bd=0;
    if (gated) {
      const float lim=10.0f;
      for(long r=0;r<T;r++) for(long n=0;n<Yw;n++) {
        float g=bf2f(yb[r*N+n]), u=bf2f(yb[r*N+n+Yw]);
        float gc=g<lim?g:lim; float uc=u<-lim?-lim:(u>lim?lim:u);
        float v=(gc/(1.0f+expf(-gc)))*uc;
        unsigned short b=0; { unsigned uu; memcpy(&uu,&v,4); unsigned rr=uu+0x7fffu+((uu>>16)&1u); b=(unsigned short)(rr>>16); }
        ref[(size_t)r*Yw+n]=bf2f(b);
        if (ys[(size_t)r*Yw+n]!=b) bd++;
      }
    } else {
      for(long r=0;r<T;r++) for(long n=0;n<Yw;n++) ref[(size_t)r*Yw+n]=bf2f(yb[r*N+n]);
      for(long i=0;i<T*Yw;i++) if (ys[i]!=yb[i]) bd++;
    }
    double maxabs=0; long nonfinite=0;
    for(long r=0;r<T;r++) for(long n=0;n<Yw;n++) {
      float o=bf2f(ys[r*Yw+n]); got[(size_t)r*Yw+n]=o;
      double d=fabs((double)o-(double)ref[(size_t)r*Yw+n]);
      if (d>maxabs) maxabs=d;
      if (!std::isfinite(o)) nonfinite++;
    }
    double rl=rel_l2_ref(ref,got);

    /* timing: 7 alternating rounds x 12 dispatches per arm */
    const int ROUNDS=7, REPS=12;
    auto time_base=[&](){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      if (nax) {
        [e setComputePipelineState:iq3?p_nax3:p_nax2];
        for(int i=0;i<6;i++)[e setBuffer:bb[i] offset:0 atIndex:i];
        [e setBytes:&mb length:sizeof mb atIndex:6];
        for(int r=0;r<REPS;r++) [e dispatchThreadgroups:MTLSizeMake(nb128,NE,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      } else {
        [e setComputePipelineState:p_moe];
        for(int i=0;i<6;i++)[e setBuffer:bb[i] offset:0 atIndex:i];
        [e setBytes:&mb length:sizeof mb atIndex:6];
        for(int r=0;r<REPS;r++) [e dispatchThreads:MTLSizeMake(N,T,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
      }
      [e endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted];
      return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/REPS; };
    auto time_slot=[&](bool with_build){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      for(int r=0;r<REPS;r++) {
        if (with_build) { [e setComputePipelineState:p_sl]; [e setBuffer:offb offset:0 atIndex:0]; [e setBuffer:slots offset:0 atIndex:1];
          [e setBuffer:ind offset:0 atIndex:2]; [e setBytes:&sa length:sizeof sa atIndex:3];
          [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)]; }
        [e setComputePipelineState:p_slot];
        for(int i=0;i<6;i++)[e setBuffer:sb[i] offset:0 atIndex:i];
        [e setBytes:&ma length:sizeof ma atIndex:6];
        [e dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(tpt,1,1)];
      }
      [e endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted];
      return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/REPS; };
    time_base(); time_slot(true); time_slot(false);
    std::vector<double> tb, ts; std::vector<double> tsb, tsbb;
    for(int r=0;r<ROUNDS;r++){ tb.push_back(time_base()); ts.push_back(time_slot(true)); tsbb.push_back(time_slot(false)); }
    const double bmed=med(tb), smed=med(ts), imed=med(tsbb);
    printf("%-18s T=%3ld slots=%3d maxcnt=%2d cnt[1..4+]=%d/%d/%d/%d base=%s med=%.4f min=%.4f slot med=%.4f min=%.4f ind=%.4f ratio=%.3f maxabs=%.3e rel_l2=%.3e bitdiff=%ld/%ld nonfin=%ld\n",
      tag,T,nslots,maxcnt,hist[1],hist[2],hist[3],hist[4], nax?"nax":"scalar",
      bmed,mn(tb),smed,mn(ts),imed,bmed/smed,maxabs,rl,bd,T*Yw,nonfinite);
  };

  printf("GEOM DS41 ne=%ld top_k=%ld down N=%ld K=%ld gate_up N=%ld K=%ld Yw=%ld; slot=gg_dec_moe_slg(g) indirect grid.z, base=gg_moe_bf16 (T=48) / gg_nax_moe_*64 (T>=96)\n",
         NE,TOPK,dN,dK,gN,gK,gYw);
  const long Ts[5]={48,96,192,384,768};
  for(int i=0;i<5;i++) run_case("down_iq2", false, false, Ts[i], 181u+(unsigned)i);
  for(int i=0;i<5;i++) run_case("down_iq3", false, true,  Ts[i], 191u+(unsigned)i);
  for(int i=0;i<5;i++) run_case("gated_iq2",true,  false, Ts[i], 201u+(unsigned)i);
  for(int i=0;i<5;i++) run_case("gated_iq3",true,  true,  Ts[i], 211u+(unsigned)i);
  return 0;
}}
