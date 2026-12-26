// bench_mhc_step: direct step-time bench of the mhc_mix decode family on the current tip.
// macOS/Metal only, row kernels directly, no radiance build needed. From the repo root:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench_mhc_step.mm -o /tmp/bench_mhc_step
//   /tmp/bench_mhc_step libr4d/r4d_ds41_attn.metal libr4d/r4d_ds41_dense.metal [rows=6]
// Shape: n=5120, hc=4, iterations=20, eps=1e-20, hc_eps=1e-6 (the decode mhc shape of 112).
// Times the current single-launch paths (ds_mhc_mix_qf, ds_pcn_mix_qf, ds_mhc_collapse_norm,
// ds_mhc_post_bf16, ds_mhc_contract_bf16) and the pre-138 split chains they replace at rows=6.
// Five rounds of 20 dispatches in one command buffer after warm-up; line format:
//   MHC_TIME <path> <median ms/call> ms/call launches=<n>
// All MHC_DIFF lines should print 0.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
#include <functional>

struct DsMixA { long hp,fp,sst,bst,prp,prs,pop,pos,cp,cs,rows; int width,hc,iters; float eps,heps; };
struct DsPostMixA { long xp,hp,ptp,cbp,op,pp,pst,x_ld,y_ld,rows; long fp,sst,bst,prp2,prs2,pop,pos,cp,cs;
                   int n,hc,wf32,iters; float eps,wadd,mult,heps; };
struct DsPostNormA { long xp,hp,ptp,cbp,op,pp,pst,x_ld,y_ld,rows; int n,hc,wf32; float eps,wadd,mult; };
struct DsCollapseNormA { long hp,pp,ps,xp,y_ld,rows; int n,hc,wf32; float eps,wadd,mult; };
struct DsMhcPost { long M,n,hc,xp,hp,pp,cp,op; };
struct DsContractA { long hp,xp,n,hc,M; };

static id<MTLDevice> dev; static id<MTLCommandQueue> q; static NSMutableArray* keep;
static id<MTLBuffer> mk(size_t n){ id<MTLBuffer> b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared]; if(!b){printf("nil %zu\n",n);exit(1);} [keep addObject:b]; return b; }
static void fill_bf(id<MTLBuffer>b,size_t n,unsigned seed){ unsigned short*p=(unsigned short*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; unsigned e=124u+(s>>24)%5u; p[i]=(unsigned short)((((s>>28)&1u)<<15)|(e<<7)|((s>>16)&0x7fu)); } }
static void fill_f(id<MTLBuffer>b,size_t n,float amp,unsigned seed){ float*p=(float*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; p[i]=amp*((float)((s>>8)&0xffff)/32768.0f-1.0f); } }
static id<MTLComputePipelineState> pipe(id<MTLLibrary> lib,const char* name){ id<MTLFunction> fn=[lib newFunctionWithName:[NSString stringWithUTF8String:name]]; if(!fn){printf("missing %s\n",name);exit(1);} NSError*e=nil; id<MTLComputePipelineState> p=[dev newComputePipelineStateWithFunction:fn error:&e]; if(!p){printf("pipe err %s %s\n",name,e.localizedDescription.UTF8String);exit(1);} return p; }
static double med(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }
static long diff_u16(id<MTLBuffer>a,id<MTLBuffer>b,size_t n){ unsigned short*x=(unsigned short*)[a contents],*y=(unsigned short*)[b contents]; long d=0; for(size_t i=0;i<n;i++) if(x[i]!=y[i]) d++; return d; }
static long diff_u32(id<MTLBuffer>a,id<MTLBuffer>b,size_t n){ unsigned*x=(unsigned*)[a contents],*y=(unsigned*)[b contents]; long d=0; for(size_t i=0;i<n;i++) if(x[i]!=y[i]) d++; return d; }

int main(int argc,char**argv){ @autoreleasepool{
  setbuf(stdout,NULL); keep=[NSMutableArray new]; dev=MTLCreateSystemDefaultDevice(); q=[dev newCommandQueue];
  if(!dev||argc<3){printf("usage: %s attn.metal dense.metal [rows]\n",argv[0]);return 1;}
  NSString* srcA=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:nil];
  NSString* srcD=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[2]] encoding:NSUTF8StringEncoding error:nil];
  NSError*err=nil; MTLCompileOptions*opt=[MTLCompileOptions new]; opt.languageVersion=(MTLLanguageVersion)(4<<16);
  id<MTLLibrary> la=[dev newLibraryWithSource:srcA options:opt error:&err]; if(!la){printf("lib attn %s\n",err.localizedDescription.UTF8String);return 1;}
  id<MTLLibrary> ld=[dev newLibraryWithSource:srcD options:opt error:&err]; if(!ld){printf("lib dense %s\n",err.localizedDescription.UTF8String);return 1;}
  id<MTLComputePipelineState> p_pcnq=pipe(la,"ds_pcn_mix_qf"), p_mixq=pipe(la,"ds_mhc_mix_qf"),
      p_pcn=pipe(la,"ds_mhc_post_collapse_norm"), p_partq=pipe(la,"ds_mhc_mix_part_q"),
      p_fin=pipe(la,"ds_mhc_mix_fin"), p_cn=pipe(la,"ds_mhc_collapse_norm"),
      p_post=pipe(ld,"ds_mhc_post_bf16"), p_contr=pipe(ld,"ds_mhc_contract_bf16");
  const long n=5120, hc=4, iters=20, mix=hc*(hc+2), Q=mix+1, width=hc*n;
  const int ROUNDS=5, REPS=20;
  const long rows=argc>3?atol(argv[3]):6;
  printf("MHC M=%ld n=%ld hc=%ld iters=%ld eps=1e-20 hc_eps=1e-06\n",rows,n,hc,iters);
  auto time_enc=[&](const std::function<void(id<MTLComputeCommandEncoder>)>& enc,int reps){
    id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    for(int r=0;r<reps;r++) enc(e);
    [e endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted];
    if(cb.error) printf("err %s\n",cb.error.localizedDescription.UTF8String);
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps;
  };
  auto once=[&](const std::function<void(id<MTLComputeCommandEncoder>)>& enc){
    id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    enc(e); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if(cb.error) printf("err %s\n",cb.error.localizedDescription.UTF8String);
  };
  auto emit_time=[&](const char* name,const std::function<void(id<MTLComputeCommandEncoder>)>& enc,int launches){
    for(int r=0;r<50;r++) time_enc(enc,20);   /* clock warm-up: the first 25 dispatches read ~2x */
    std::vector<double> v; for(int r=0;r<ROUNDS;r++) v.push_back(time_enc(enc,REPS));
    printf("MHC_TIME %s %.4f ms/call launches=%d\n",name,med(v),launches);
  };
  auto dp=[&](id<MTLComputeCommandEncoder> e,id<MTLComputePipelineState> p,int gx,int gy,int tpt){
    [e setComputePipelineState:p]; [e dispatchThreadgroups:MTLSizeMake(gx,gy,1) threadsPerThreadgroup:MTLSizeMake(tpt,1,1)];
  };

  // buffers: residual h, attn input xi, f32 mix weights/outs, bf16 pcn outputs and norm gain
  id<MTLBuffer> bh=mk((size_t)rows*width*2), bxi=mk((size_t)rows*n*2), bfn=mk((size_t)mix*width*4),
      bsc=mk(64), bbase=mk(256), bpre=mk((size_t)rows*hc*4), bpost=mk((size_t)rows*hc*4),
      bcomb=mk((size_t)rows*hc*hc*4), bw=mk((size_t)n*4);
  fill_bf(bh,(size_t)rows*width,11); fill_bf(bxi,(size_t)rows*n,12); fill_f(bfn,(size_t)mix*width,0.05f,21);
  fill_f(bsc,3,0.2f,22); fill_f(bbase,(size_t)mix,0.2f,23); fill_f(bpre,(size_t)rows*hc,0.1f,24);
  fill_f(bpost,(size_t)rows*hc,0.1f,25); fill_f(bcomb,(size_t)rows*hc*hc,0.5f,26); fill_f(bw,(size_t)n,0.01f,27);
  id<MTLBuffer> bout_n=mk((size_t)rows*width*2), bx_n=mk((size_t)rows*n*2), by_n=mk((size_t)rows*n*2),
      bpre_n=mk((size_t)rows*hc*4), bpost_n=mk((size_t)rows*hc*4), bcomb_n=mk((size_t)rows*hc*hc*4),
      bout_o=mk((size_t)rows*width*2), bx_o=mk((size_t)rows*n*2), by_o=mk((size_t)rows*n*2),
      bpre_o=mk((size_t)rows*hc*4), bpost_o=mk((size_t)rows*hc*4), bcomb_o=mk((size_t)rows*hc*hc*4);
  id<MTLBuffer> bscr_o=mk((size_t)rows*8*Q*4), bscr_n=mk((size_t)rows*8*Q*4), bcnt=mk(4096),
      bpcns=mk((size_t)rows*(Q+2)*4), bcnx=mk((size_t)rows*n*2), bcny=mk((size_t)rows*n*2),
      bpostout=mk((size_t)rows*width*2), bcontrx=mk((size_t)rows*n*2);
  memset([bcnt contents],0,4096); memset([bpcns contents],0,(size_t)rows*(Q+2)*4);

  DsMixA ma{}; ma.hp=width; ma.fp=width; ma.sst=1; ma.bst=1; ma.prp=hc; ma.prs=1; ma.pop=hc; ma.pos=1;
  ma.cp=hc*hc; ma.cs=1; ma.rows=rows; ma.width=(int)width; ma.hc=(int)hc; ma.iters=(int)iters; ma.eps=1e-20f; ma.heps=1e-6f;
  DsPostMixA pm{}; pm.xp=n; pm.hp=width; pm.ptp=hc; pm.cbp=hc*hc; pm.op=width; pm.pp=hc; pm.pst=1;
  pm.x_ld=n; pm.y_ld=n; pm.rows=rows; pm.fp=width; pm.sst=1; pm.bst=1; pm.prp2=hc; pm.prs2=1;
  pm.pop=hc; pm.pos=1; pm.cp=hc*hc; pm.cs=1; pm.n=(int)n; pm.hc=(int)hc; pm.wf32=1; pm.iters=(int)iters;
  pm.eps=1e-20f; pm.wadd=0; pm.mult=1; pm.heps=1e-6f;
  DsPostNormA pn{}; pn.xp=n; pn.hp=width; pn.ptp=hc; pn.cbp=hc*hc; pn.op=width; pn.pp=hc; pn.pst=1;
  pn.x_ld=n; pn.y_ld=n; pn.rows=rows; pn.n=(int)n; pn.hc=(int)hc; pn.wf32=1; pn.eps=1e-20f; pn.wadd=0; pn.mult=1;
  DsCollapseNormA ca{}; ca.hp=width; ca.pp=hc; ca.ps=1; ca.xp=n; ca.y_ld=n; ca.rows=rows;
  ca.n=(int)n; ca.hc=(int)hc; ca.wf32=1; ca.eps=1e-20f; ca.wadd=0; ca.mult=1;
  DsMhcPost mp{}; mp.M=rows; mp.n=n; mp.hc=hc; mp.xp=n; mp.hp=width; mp.pp=hc; mp.cp=hc*hc; mp.op=width;
  DsContractA ct{}; ct.hp=width; ct.xp=n; ct.n=n; ct.hc=hc; ct.M=rows;
  const int g_mix=(int)(rows*8*Q), g_pcn=(int)(rows*(Q+1));

  // 1) mhc_mix: ds_mhc_mix_qf (138, one launch) vs old part_q+fin (two launches)
  auto mix_new=[&](id<MTLComputeCommandEncoder> e){
    id<MTLBuffer> qb[9]={bh,bfn,bsc,bbase,bpre_n,bpost_n,bcomb_n,bscr_n,bcnt};
    [e setComputePipelineState:p_mixq]; for(int i=0;i<9;i++)[e setBuffer:qb[i] offset:0 atIndex:i];
    [e setBytes:&ma length:sizeof ma atIndex:9]; dp(e,p_mixq,g_mix,1,32); };
  auto mix_old=[&](id<MTLComputeCommandEncoder> e){
    id<MTLBuffer> pb[3]={bh,bfn,bscr_o};
    [e setComputePipelineState:p_partq]; for(int i=0;i<3;i++)[e setBuffer:pb[i] offset:0 atIndex:i];
    [e setBytes:&ma length:sizeof ma atIndex:3]; dp(e,p_partq,g_mix,1,32);
    id<MTLBuffer> fb[6]={bscr_o,bsc,bbase,bpre_o,bpost_o,bcomb_o};
    [e setComputePipelineState:p_fin]; for(int i=0;i<6;i++)[e setBuffer:fb[i] offset:0 atIndex:i];
    [e setBytes:&ma length:sizeof ma atIndex:6]; dp(e,p_fin,(int)rows,1,128); };
  emit_time("mix_qf",mix_new,1); emit_time("mix_split",mix_old,2);
  memset([bcnt contents],0,4096);
  once(mix_old); once(mix_new);
  printf("MHC_DIFF mix pre=%ld post=%ld comb=%ld\n",
         diff_u32(bpre_o,bpre_n,(size_t)rows*hc), diff_u32(bpost_o,bpost_n,(size_t)rows*hc),
         diff_u32(bcomb_o,bcomb_n,(size_t)rows*hc*hc));

  // 2) mhc_post_collapse_rmsnorm_fold: ds_pcn_mix_qf (138/138-fix3, one launch) vs old
  //    ds_mhc_post_collapse_norm + ds_mhc_mix_part_q + ds_mhc_mix_fin (three launches)
  auto pcn_new=[&](id<MTLComputeCommandEncoder> e){
    id<MTLBuffer> qb[16]={bxi,bh,bpost,bcomb,bout_n,bpre,bx_n,bw,by_n,bfn,bsc,bbase,bpre_n,bpcns,bpost_n,bcomb_n};
    [e setComputePipelineState:p_pcnq]; for(int i=0;i<16;i++)[e setBuffer:qb[i] offset:0 atIndex:i];
    [e setBytes:&pm length:sizeof pm atIndex:16]; dp(e,p_pcnq,g_pcn,1,256); };
  auto pcn_old=[&](id<MTLComputeCommandEncoder> e){
    id<MTLBuffer> pb[9]={bxi,bh,bpost,bcomb,bout_o,bpre,bx_o,bw,by_o};
    [e setComputePipelineState:p_pcn]; for(int i=0;i<9;i++)[e setBuffer:pb[i] offset:0 atIndex:i];
    [e setBytes:&pn length:sizeof pn atIndex:9]; dp(e,p_pcn,(int)rows,1,256);
    id<MTLBuffer> mb[3]={bout_o,bfn,bscr_o};
    [e setComputePipelineState:p_partq]; for(int i=0;i<3;i++)[e setBuffer:mb[i] offset:0 atIndex:i];
    [e setBytes:&ma length:sizeof ma atIndex:3]; dp(e,p_partq,g_mix,1,32);
    id<MTLBuffer> fb[6]={bscr_o,bsc,bbase,bpre_o,bpost_o,bcomb_o};
    [e setComputePipelineState:p_fin]; for(int i=0;i<6;i++)[e setBuffer:fb[i] offset:0 atIndex:i];
    [e setBytes:&ma length:sizeof ma atIndex:6]; dp(e,p_fin,(int)rows,1,128); };
  emit_time("pcn_mix_qf",pcn_new,1); emit_time("pcn_mix_split",pcn_old,3);
  memset([bpcns contents],0,(size_t)rows*(Q+2)*4);
  once(pcn_old); once(pcn_new);
  printf("MHC_DIFF pcn_mix out=%ld x=%ld y=%ld pre=%ld post=%ld comb=%ld\n",
         diff_u16(bout_o,bout_n,(size_t)rows*width), diff_u16(bx_o,bx_n,(size_t)rows*n),
         diff_u16(by_o,by_n,(size_t)rows*n), diff_u32(bpre_o,bpre_n,(size_t)rows*hc),
         diff_u32(bpost_o,bpost_n,(size_t)rows*hc), diff_u32(bcomb_o,bcomb_n,(size_t)rows*hc*hc));

  // 3) plain 9-op mhc_post_collapse_rmsnorm, 4 calls/step (3 drafter pcn_f + pcn_fin)
  auto pcn_plain=[&](id<MTLComputeCommandEncoder> e){
    id<MTLBuffer> pb[9]={bxi,bh,bpost,bcomb,bout_o,bpre,bx_o,bw,by_o};
    [e setComputePipelineState:p_pcn]; for(int i=0;i<9;i++)[e setBuffer:pb[i] offset:0 atIndex:i];
    [e setBytes:&pn length:sizeof pn atIndex:9]; dp(e,p_pcn,(int)rows,1,256); };
  emit_time("pcn_plain",pcn_plain,1);

  // 4) mhc_collapse_rmsnorm, 8 calls/step (layer 0, the 2 Engram layers, 3 drafter stages + fin)
  auto cn_new=[&](id<MTLComputeCommandEncoder> e){
    id<MTLBuffer> cb[5]={bh,bpre,bcnx,bw,bcny};
    [e setComputePipelineState:p_cn]; for(int i=0;i<5;i++)[e setBuffer:cb[i] offset:0 atIndex:i];
    [e setBytes:&ca length:sizeof ca atIndex:5]; dp(e,p_cn,(int)rows,1,256); };
  emit_time("cn",cn_new,1);

  // 5) plain mhc_post, 5 calls/step (2 Engram-preceding post_f + 3 drafter post_f)
  auto post_new=[&](id<MTLComputeCommandEncoder> e){
    id<MTLBuffer> pb[5]={bxi,bh,bpost,bcomb,bpostout};
    [e setComputePipelineState:p_post]; for(int i=0;i<5;i++)[e setBuffer:pb[i] offset:0 atIndex:i];
    [e setBytes:&mp length:sizeof mp atIndex:5]; dp(e,p_post,(int)((rows*hc*n+255)/256),1,256); };
  emit_time("post",post_new,1);

  // 6) mhc_contract, 3 calls/step (the three DSpark tap layers), on the dense library
  auto contr=[&](id<MTLComputeCommandEncoder> e){
    id<MTLBuffer> cb[2]={bh,bcontrx};
    [e setComputePipelineState:p_contr]; for(int i=0;i<2;i++)[e setBuffer:cb[i] offset:0 atIndex:i];
    [e setBytes:&ct length:sizeof ct atIndex:2]; dp(e,p_contr,(int)((n+255)/256),(int)rows,256); };
  emit_time("contract",contr,1);
  return 0; } }
