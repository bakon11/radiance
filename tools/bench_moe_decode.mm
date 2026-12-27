// bench_moe_decode: slice 149 row bench -- old routed-row slot MoE GEMV vs compact-slot grid
// (grid.z = slot, indirect dispatch) at the DS41 decode shapes. macOS/Metal only, kernels
// directly from libr4d/r4d_ds41_ggml_dec.metal. From the repo root:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench_moe_decode.mm -o /tmp/bench_moe_decode
//   /tmp/bench_moe_decode libr4d/r4d_ds41_ggml_dec.metal
// Every case prints old/new bitdiff (expected 0: same arithmetic order per slot) and the
// ms/call of old (routed-row grid), new (=build+grid.z=slot, the full engine call), and
// ind (grid.z=slot alone).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>

struct GgMoeArgs { long x_ld, w_ld, w_es, y_ld, M, N, K, ne, top_k, a_sorted, AR, type, table, nslots, nn;
                   float limit; };
struct GgSlArgs { long tiles, ne; };

static id<MTLDevice> dev; static id<MTLCommandQueue> q; static NSMutableArray* keep;
static id<MTLBuffer> mk(size_t n){ id<MTLBuffer> b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared]; if(!b){printf("nil %zu\n",n);exit(1);} [keep addObject:b]; return b; }
static void fill_bytes(id<MTLBuffer>b,size_t n,unsigned seed){ unsigned char*p=(unsigned char*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; p[i]=(unsigned char)(s>>16); } }
static void fill_bf(id<MTLBuffer>b,size_t n,unsigned seed){ unsigned short*p=(unsigned short*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; unsigned e=124u+(s>>24)%5u; p[i]=(unsigned short)((((s>>28)&1u)<<15)|(e<<7)|((s>>16)&0x7fu)); } }
static id<MTLComputePipelineState> pipe(id<MTLLibrary> lib,const char* name){ id<MTLFunction> fn=[lib newFunctionWithName:[NSString stringWithUTF8String:name]]; if(!fn){printf("missing %s\n",name);exit(1);} NSError*e=nil; id<MTLComputePipelineState> p=[dev newComputePipelineStateWithFunction:fn error:&e]; if(!p){printf("pipe err %s %s\n",name,e.localizedDescription.UTF8String);exit(1);} return p; }
static long bitdiff_u16(id<MTLBuffer>a,id<MTLBuffer>b,size_t n){ unsigned short*x=(unsigned short*)[a contents],*y=(unsigned short*)[b contents]; long d=0; for(size_t i=0;i<n;i++) if(x[i]!=y[i]) d++; return d; }
static double rel_l2_bf(id<MTLBuffer>a,id<MTLBuffer>b,size_t n){ unsigned short*x=(unsigned short*)[a contents],*y=(unsigned short*)[b contents]; double num=0,den=0;
  for(size_t i=0;i<n;i++){ unsigned ua=(unsigned)x[i]<<16, ub=(unsigned)y[i]<<16; float fa, fb; memcpy(&fa,&ua,4); memcpy(&fb,&ub,4); double da=(double)fa-(double)fb; num+=da*da; den+=(double)fb*(double)fb; } return den>0?sqrt(num/den):sqrt(num); }

int main(int argc,char**argv){ @autoreleasepool{
  setbuf(stdout,NULL); keep=[NSMutableArray new]; dev=MTLCreateSystemDefaultDevice(); q=[dev newCommandQueue];
  NSString* src=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:nil];
  NSError*err=nil; MTLCompileOptions*opt=[MTLCompileOptions new]; opt.languageVersion=(MTLLanguageVersion)(4<<16);
  id<MTLLibrary> lib=[dev newLibraryWithSource:src options:opt error:&err]; if(!lib){printf("lib err %s\n",err.localizedDescription.UTF8String);return 1;}
  id<MTLComputePipelineState> p_sl=pipe(lib,"gg_dec_moe_slotlist");
  id<MTLComputePipelineState> p_g2=pipe(lib,"gg_dec_moe_gated_iq2"), p_g3=pipe(lib,"gg_dec_moe_gated_iq3");
  id<MTLComputePipelineState> p_s2=pipe(lib,"gg_dec_moe_slots_iq2"), p_s3=pipe(lib,"gg_dec_moe_slots_iq3");
  id<MTLComputePipelineState> p_ng2=pipe(lib,"gg_dec_moe_slgg_iq2"), p_ng3=pipe(lib,"gg_dec_moe_slgg_iq3");
  id<MTLComputePipelineState> p_n2=pipe(lib,"gg_dec_moe_slg_iq2"), p_n3=pipe(lib,"gg_dec_moe_slg_iq3");

  const long NE=384, TOPK=6;
  const long wg2=((5120/256)*66), wg3=((5120/256)*98), wd2=((2304/256)*66), wd3=((2304/256)*98);
  id<MTLBuffer> wpool_g2=mk((size_t)4*4608*wg2), wpool_g3=mk((size_t)4*4608*wg3);
  id<MTLBuffer> wpool_d2=mk((size_t)4*5120*wd2), wpool_d3=mk((size_t)4*5120*wd3);
  fill_bytes(wpool_g2,(size_t)4*4608*wg2,77); fill_bytes(wpool_g3,(size_t)4*4608*wg3,78);
  fill_bytes(wpool_d2,(size_t)4*5120*wd2,79); fill_bytes(wpool_d3,(size_t)4*5120*wd3,80);
  id<MTLBuffer> wtab=mk(NE*8), slots=mk(256*8), ind=mk(64);

  auto run_case=[&](const char* tag, bool gated, bool sorted, bool iq3, int M,
                    const std::vector<int>& uniq, long K, long N, unsigned seed){
    const long T=(long)(M*TOPK); const long Yw=gated?N/2:N; const long tiles=(Yw+15)/16;
    const long rb=iq3?((K/256)*98):((K/256)*66);
    id<MTLComputePipelineState> p_old=gated?(iq3?p_g3:p_g2):(iq3?p_s3:p_s2);
    id<MTLComputePipelineState> p_new=gated?(iq3?p_ng3:p_ng2):(iq3?p_n3:p_n2);
    id<MTLBuffer> wpool=gated?(iq3?wpool_g3:wpool_g2):(iq3?wpool_d3:wpool_d2);
    const long nrows=gated?4608:5120;
    unsigned long* wt=(unsigned long*)[wtab contents];
    const unsigned long abase=(unsigned long)[wpool gpuAddress];
    for(long e=0;e<NE;e++) wt[e]=abase+(unsigned long)((e%4)*nrows*rb);
    id<MTLBuffer> x=mk((size_t)M*K*2), yold=mk((size_t)T*Yw*2), ynew=mk((size_t)T*Yw*2);
    id<MTLBuffer> sortedb=mk((size_t)T*4), offb=mk((NE+1)*4);
    fill_bf(x,(size_t)M*K,seed);
    int* off=(int*)[offb contents]; int* so=(int*)[sortedb contents];
    long r=0; int e=0;
    for(size_t a=0;a<uniq.size();++a){ int cnt=uniq[a]; off[e]=(int)r; for(int j=0;j<cnt;++j,++r){ int tok=(int)(r%M); so[r]=sorted?(int)tok:(int)(tok*TOPK); } ++e; }
    for(;e<=NE;e++) off[e]=(int)T;
    GgMoeArgs ma{}; ma.x_ld=K; ma.w_ld=rb; ma.w_es=nrows*rb; ma.y_ld=Yw; ma.M=M; ma.N=N; ma.K=K;
    ma.ne=NE; ma.top_k=TOPK; ma.a_sorted=sorted?1:0; ma.AR=M; ma.type=iq3?6:4; ma.table=1;
    ma.nslots=(T+31)/32+NE; ma.nn=Yw; ma.limit=gated?10.0f:0.0f;
    const int ks=((K/128)%8==0)?8:(((K/128)%6==0)?6:8); const int tpt=32*ks;
    id<MTLBuffer> bb[7]={x,wpool,wtab,sortedb,offb,yold,x};
    auto old_once=[&](id<MTLBuffer> yout){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e2=[cb computeCommandEncoder];
      bb[5]=yout; [e2 setComputePipelineState:p_old]; for(int i=0;i<6;i++)[e2 setBuffer:bb[i] offset:0 atIndex:i]; [e2 setBytes:&ma length:sizeof ma atIndex:6];
      [e2 dispatchThreadgroups:MTLSizeMake(tiles,T,1) threadsPerThreadgroup:MTLSizeMake(tpt,1,1)];
      [e2 endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("old err %s\n",cb.error.localizedDescription.UTF8String); bb[5]=yold; };
    GgSlArgs sa{tiles,NE};
    id<MTLBuffer> nb[7]={x,wpool,wtab,sortedb,slots,ynew,x};
    auto new_once=[&](id<MTLBuffer> yout){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e2=[cb computeCommandEncoder];
      [e2 setComputePipelineState:p_sl]; [e2 setBuffer:offb offset:0 atIndex:0]; [e2 setBuffer:slots offset:0 atIndex:1];
      [e2 setBuffer:ind offset:0 atIndex:2]; [e2 setBytes:&sa length:sizeof sa atIndex:3];
      [e2 dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
      nb[5]=yout; [e2 setComputePipelineState:p_new]; for(int i=0;i<6;i++)[e2 setBuffer:nb[i] offset:0 atIndex:i]; [e2 setBytes:&ma length:sizeof ma atIndex:6];
      [e2 dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(tpt,1,1)];
      [e2 endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("new err %s\n",cb.error.localizedDescription.UTF8String); nb[5]=ynew; };
    old_once(yold); new_once(ynew);
    long bd=bitdiff_u16(yold,ynew,(size_t)T*Yw); double rl=bd?rel_l2_bf(yold,ynew,(size_t)T*Yw):0.0;
    auto time_old=[&](int reps){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e2=[cb computeCommandEncoder];
      [e2 setComputePipelineState:p_old]; for(int i=0;i<6;i++)[e2 setBuffer:bb[i] offset:0 atIndex:i]; [e2 setBytes:&ma length:sizeof ma atIndex:6];
      for(int r=0;r<reps;r++) [e2 dispatchThreadgroups:MTLSizeMake(tiles,T,1) threadsPerThreadgroup:MTLSizeMake(tpt,1,1)];
      [e2 endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted]; return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps; };
    auto time_new=[&](int reps,bool with_build){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e2=[cb computeCommandEncoder];
      for(int r=0;r<reps;r++){
        if(with_build){ [e2 setComputePipelineState:p_sl]; [e2 setBuffer:offb offset:0 atIndex:0]; [e2 setBuffer:slots offset:0 atIndex:1]; [e2 setBuffer:ind offset:0 atIndex:2]; [e2 setBytes:&sa length:sizeof sa atIndex:3]; [e2 dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)]; }
        [e2 setComputePipelineState:p_new]; for(int i=0;i<6;i++)[e2 setBuffer:nb[i] offset:0 atIndex:i]; [e2 setBytes:&ma length:sizeof ma atIndex:6];
        [e2 dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(tpt,1,1)]; }
      [e2 endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted]; return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps; };
    time_old(4); time_new(4,true);
    std::vector<double> to,tn,ti;
    for(int r=0;r<7;r++){ to.push_back(time_old(12)); tn.push_back(time_new(12,true)); ti.push_back(time_new(12,false)); }
    auto mn=[](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[0]; };
    auto md=[](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    printf("%s M=%d T=%ld tiles=%ld slots=%zu tpt=%d bitdiff=%ld rel_l2=%.3e old=%.4f/%.4f new=%.4f/%.4f ind=%.4f/%.4f delta=%.1f%%\n",
      tag,M,T,(long)tiles,uniq.size(),tpt,bd,rl,mn(to),md(to),mn(tn),md(tn),mn(ti),md(ti),100.0*(mn(to)-mn(tn))/mn(to));
  };

  std::vector<int> grouped; for(int i=0;i<10;i++)grouped.push_back(2); for(int i=0;i<4;i++)grouped.push_back(1);
  std::vector<int> single(6,1);
  std::vector<int> ungrouped(24,1);
  printf("grouped M=4: 14 slots (10 cnt2 + 4 cnt1) T=24; single M=1: 6 slots T=6\n");
  run_case("gated_iq2_M4_g", true,false,false,4,grouped,5120,4608,11);
  run_case("gated_iq3_M4_g", true,false,true, 4,grouped,5120,4608,12);
  run_case("down_iq2_M4_g", false,true,false,4,grouped,2304,5120,13);
  run_case("down_iq3_M4_g", false,true,true, 4,grouped,2304,5120,14);
  run_case("gated_iq2_M1",  true,false,false,1,single,5120,4608,15);
  run_case("gated_iq3_M1",  true,false,true, 1,single,5120,4608,16);
  run_case("down_iq2_M1",   false,true,false,1,single,2304,5120,17);
  run_case("down_iq3_M1",   false,true,true, 1,single,2304,5120,18);
  run_case("gated_iq2_M4_ung",true,false,false,4,ungrouped,5120,4608,19);
  run_case("down_iq2_M4_ung",false,true,false,4,ungrouped,2304,5120,20);
  printf("done\n");
}}
