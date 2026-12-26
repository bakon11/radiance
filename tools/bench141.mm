// bench141: exactness (bitdiff) and timing of slice 141 fused kernels vs the old chains.
// macOS/Metal only, row kernels directly, no radiance build needed. From the repo root:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench141.mm -o /tmp/bench141
//   /tmp/bench141 libr4d/r4d_ds41_attn.metal libr4d/r4d_ds41_ggml_dec.metal \
//     libr4d/r4d_ds41_ggml_fuse.metal libr4d/r4d_ds41_ggml.metal [M splits]
// Attention defaults M=4 splits=16; the report's M=1/5/6 rows use `1 16`, `5 12`, `6 10`.
// All ATTN / ATTN_ALT / QB_ROPE / GATED bitdiff lines should print 0.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
struct AttnA { long qr,outr,wbtr,wbtc,nwblk,cbtr,cbtc,ncblk,selr,selc,wus,ps,cs,sks;
 int nwbt,bs,ncbt,cbs,ratio,S,M,H,win,nk,cslot,lf8,comp; float scale; int splits; int wslot_n;
 long o_cp,o_cst,o_tab,ops; int o_rot,o_off,o_block; int fuse; };
struct RopeA { long xp, cp, cst, ps, M, tab_rows; int hd, hrot, off, pairs, gptj; float sign; };
struct RopeRtA { long xp, cp, cst, ps, rows, tab_rows, gy; int hd, hrot, off, n, block, fmt, sc; float sign; };
struct GgMatArgs { long x_ld, w_ld, y_ld, M, N, K, type; };
struct GgRopeArgs { long x_ld, w_ld, y_ld, M, N, K, type; long rot, off, hd, cp, cst, ps, tab; unsigned long csp, psp; };
struct GgGatedArgs { long x_ld, w_ld, y_ld, M, N, K, type; float limit; };
struct DsSwiA { long gp, yp; int n; float limit; };
static id<MTLDevice> dev; static id<MTLCommandQueue> q; static NSMutableArray* keep;
static id<MTLBuffer> mk(size_t n){ id<MTLBuffer> b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared]; if(!b){printf("nil %zu\n",n);exit(1);} [keep addObject:b]; return b; }
static void fill_bytes(id<MTLBuffer>b,size_t n,unsigned seed){ unsigned char*p=(unsigned char*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; p[i]=(unsigned char)(s>>16); } }
static void fill_bf(id<MTLBuffer>b,size_t n,unsigned seed){ unsigned short*p=(unsigned short*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; unsigned e=124u+(s>>24)%5u; p[i]=(unsigned short)((((s>>28)&1u)<<15)|(e<<7)|((s>>16)&0x7fu)); } }
static void fill_lf8(id<MTLBuffer>b,size_t n,unsigned seed){ unsigned char*p=(unsigned char*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; p[i]=(unsigned char)(0x20u+((s>>16)%0x30u)); } }
static void fill_f(id<MTLBuffer>b,size_t n,float amp,unsigned seed){ float*p=(float*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; p[i]=amp*((float)((s>>8)&0xffff)/32768.0f-1.0f); } }
/* q6_K blocks of 210 bytes: valid f16 d=1.0, random scales/qs/qh. */
static void fill_q6(id<MTLBuffer>b,long rowbytes,long N,unsigned seed){ unsigned char*p=(unsigned char*)[b contents]; unsigned s=seed;
  for(long n=0;n<N;n++) for(long blk=0;blk*210<rowbytes;blk++){ unsigned char* q=p+n*rowbytes+blk*210; for(int i=0;i<210;i++){ s=s*1103515245u+12345u; q[i]=(unsigned char)(s>>16); }
    for(int i=0;i<16;i++){ q[192+i]=(unsigned char)((int)((s>>8)&31u)-16); } q[208]=0x00; q[209]=0x3c; } }
static id<MTLComputePipelineState> pipe(id<MTLLibrary> lib,const char* name){ id<MTLFunction> fn=[lib newFunctionWithName:[NSString stringWithUTF8String:name]]; if(!fn){printf("missing %s\n",name);exit(1);} NSError*e=nil; id<MTLComputePipelineState> p=[dev newComputePipelineStateWithFunction:fn error:&e]; if(!p){printf("pipe err %s %s\n",name,e.localizedDescription.UTF8String);exit(1);} return p; }
static double med(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }
static long bitdiff_u16(id<MTLBuffer>a,id<MTLBuffer>b,size_t n){ unsigned short*x=(unsigned short*)[a contents],*y=(unsigned short*)[b contents]; long d=0; for(size_t i=0;i<n;i++) if(x[i]!=y[i]) d++; return d; }
static double time_d(id<MTLComputePipelineState> p, id<MTLBuffer>* bufs, int nb, void* args, size_t asz, int gx, int gy, int tpt, int reps, bool threads=false){
    id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; [e setComputePipelineState:p];
    for(int i=0;i<nb;i++)[e setBuffer:bufs[i] offset:0 atIndex:i]; [e setBytes:args length:asz atIndex:nb];
    for(int r=0;r<reps;r++){ if(threads) [e dispatchThreads:MTLSizeMake(gx,gy,1) threadsPerThreadgroup:MTLSizeMake(tpt,1,1)]; else [e dispatchThreadgroups:MTLSizeMake(gx,gy,1) threadsPerThreadgroup:MTLSizeMake(tpt,1,1)]; }
    [e endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("err %s\n",cb.error.localizedDescription.UTF8String);
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps; }
int main(int argc,char**argv){ @autoreleasepool{
  setbuf(stdout,NULL); keep=[NSMutableArray new]; dev=MTLCreateSystemDefaultDevice(); q=[dev newCommandQueue];
  NSString* srcA=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:nil];
  NSString* srcD=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[2]] encoding:NSUTF8StringEncoding error:nil];
  NSString* srcF=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[3]] encoding:NSUTF8StringEncoding error:nil];
  NSString* srcG=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[4]] encoding:NSUTF8StringEncoding error:nil];
  NSError*err=nil; MTLCompileOptions*opt=[MTLCompileOptions new]; opt.languageVersion=(MTLLanguageVersion)(4<<16);
  id<MTLLibrary> la=[dev newLibraryWithSource:srcA options:opt error:&err]; if(!la){printf("lib attn %s\n",err.localizedDescription.UTF8String);return 1;}
  id<MTLLibrary> ld=[dev newLibraryWithSource:srcD options:opt error:&err]; if(!ld){printf("lib dec %s\n",err.localizedDescription.UTF8String);return 1;}
  id<MTLLibrary> lf=[dev newLibraryWithSource:srcF options:opt error:&err]; if(!lf){printf("lib fuse %s\n",err.localizedDescription.UTF8String);return 1;}
  id<MTLLibrary> lg=[dev newLibraryWithSource:srcG options:opt error:&err]; if(!lg){printf("lib ggml %s\n",err.localizedDescription.UTF8String);return 1;}
  // ---------------- attention: old (sgmm + merge [+ rope_rt]) vs new fused
  {
    const long M=argc>5?atol(argv[5]):4,H=64,D=512,win=128,topk=512,ratio=2,NE=22528,bs=16,nwbt=16; const bool lf8=true;
    const long cslots=544,cslot=cslots/ratio,nk=win+topk; const long splits=argc>6?atol(argv[6]):16; const long tab=NE+8;
    id<MTLComputePipelineState> p_sg=pipe(la,"ds_attn_dec_sgmm"), p_mg=pipe(la,"ds_attn_dec_sgmm_merge"), p_rt=pipe(la,"ds_rope_rows_roundtrip");
    id<MTLBuffer> aq=mk(M*H*D*2), awc=mk(nwbt*bs*D*2), awbt=mk(nwbt*4), awu=mk(4), acc=mk(NE*cslots), acbt=mk(NE*4), asel=mk(M*topk*4), apos=mk(M*4), acu=mk(8), asink=mk(H*4), aout_o=mk(M*H*D*2), aout_n=mk(M*H*D*2), aout_ref=mk(M*H*D*2), aparts=mk((size_t)M*splits*H*514*4), acs=mk(tab*64*4), acnt=mk(4096);
    fill_bf(aq,M*H*D,11); fill_bf(awc,nwbt*bs*D,22); fill_lf8(acc,NE*cslots,33);
    for(int i=0;i<nwbt;i++) ((int*)[awbt contents])[i]=i; ((int*)[awu contents])[0]=(int)win; for(long i=0;i<NE;i++) ((int*)[acbt contents])[i]=(int)i;
    { unsigned s=777u; for(long m=0;m<M;m++) for(long k=0;k<topk;k++){ s=s*1103515245u+12345u; ((int*)[asel contents])[m*topk+k]=(int)((s>>8)%NE); } }
    for(long m=0;m<M;m++) ((int*)[apos contents])[m]=(int)(NE-1+m); ((int*)[acu contents])[0]=0; ((int*)[acu contents])[1]=(int)M; fill_f(asink,H,0.5f,44); fill_f(acs,tab*64,0.5f,55); memset([acnt contents],0,4096);
    AttnA a{}; a.qr=H*D; a.outr=H*D; a.wbtr=nwbt; a.wbtc=1; a.nwblk=nwbt; a.cbtr=NE; a.cbtc=1; a.ncblk=NE; a.selr=topk; a.selc=1; a.wus=1; a.ps=1; a.cs=1; a.sks=1; a.nwbt=nwbt; a.bs=bs; a.ncbt=NE; a.cbs=ratio; a.ratio=ratio; a.S=1; a.M=M; a.H=H; a.win=win; a.nk=nk; a.cslot=cslot; a.lf8=1; a.comp=1; a.scale=0.0441942f; a.splits=splits; a.ops=1;
    id<MTLBuffer> ab_o[15]={aq,awc,awbt,awu,acc,acbt,asel,apos,acu,asink,aout_o,aparts,aq,aq,apos};
    id<MTLBuffer> mb[3]={aparts,asink,aout_o};
    auto old_attn=[&](bool of){
      id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      AttnA ao=a; ao.fuse=0; ao.o_rot=0;
      [e setComputePipelineState:p_sg]; for(int i=0;i<15;i++)[e setBuffer:ab_o[i] offset:0 atIndex:i]; [e setBytes:&ao length:sizeof ao atIndex:15]; [e dispatchThreadgroups:MTLSizeMake(M*(H/8),splits,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e setComputePipelineState:p_mg]; for(int i=0;i<3;i++)[e setBuffer:mb[i] offset:0 atIndex:i]; [e setBytes:&ao length:sizeof ao atIndex:3]; [e dispatchThreadgroups:MTLSizeMake(H*4,M,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
      if(of){ RopeRtA r{}; r.xp=H*D; r.cp=64; r.cst=1; r.ps=1; r.rows=M; r.tab_rows=tab; r.gy=M; r.hd=D; r.hrot=32; r.off=D-64; r.n=(int)(H*D); r.block=32; r.fmt=0; r.sc=0; r.sign=-1.0f;
        id<MTLBuffer> rb[3]={aout_o,acs,apos}; [e setComputePipelineState:p_rt]; for(int i=0;i<3;i++)[e setBuffer:rb[i] offset:0 atIndex:i]; [e setBytes:&r length:sizeof r atIndex:3]; [e dispatchThreadgroups:MTLSizeMake((r.n+255)/256,r.gy,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("old attn err %s\n",cb.error.localizedDescription.UTF8String);
    };
    auto new_attn=[&](bool of, id<MTLBuffer> out){
      AttnA an=a; an.fuse=1; an.splits=splits; an.o_rot=of?64:0; an.o_off=D-64; an.o_block=of?32:0; an.o_cp=64; an.o_cst=1; an.o_tab=tab; an.ops=1;
      id<MTLBuffer> nb[15]={aq,awc,awbt,awu,acc,acbt,asel,apos,acu,asink,out,aparts,acs,acnt,apos};
      id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; [e setComputePipelineState:p_sg];
      for(int i=0;i<15;i++)[e setBuffer:nb[i] offset:0 atIndex:i]; [e setBytes:&an length:sizeof an atIndex:15]; [e dispatchThreadgroups:MTLSizeMake(M*(H/8),splits,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("new attn err %s\n",cb.error.localizedDescription.UTF8String);
    };
    for(bool of : {false,true}){
      old_attn(of); new_attn(of,aout_n);
      printf("ATTN M=%ld of=%d bitdiff=%ld\n",M,(int)of,bitdiff_u16(aout_o,aout_n,(size_t)M*H*D));
      memcpy([aout_ref contents],[aout_o contents],(size_t)M*H*D*2);
      fill_bf(aq,M*H*D,111); fill_bf(awc,nwbt*bs*D,222); old_attn(of);
      fill_bf(aq,M*H*D,11); fill_bf(awc,nwbt*bs*D,22); new_attn(of,aout_n);
      printf("ATTN_ALT M=%ld of=%d bitdiff=%ld\n",M,(int)of,bitdiff_u16(aout_ref,aout_n,(size_t)M*H*D));
      // timing: old chain vs new single using command encoders (reps)
      auto time_old=[&](int reps){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; AttnA ao=a; ao.fuse=0; ao.o_rot=0; RopeRtA r{}; r.xp=H*D; r.cp=64; r.cst=1; r.ps=1; r.rows=M; r.tab_rows=tab; r.gy=M; r.hd=D; r.hrot=32; r.off=D-64; r.n=(int)(H*D); r.block=32; r.fmt=0; r.sc=0; r.sign=-1.0f; id<MTLBuffer> rb[3]={aout_o,acs,apos};
        for(int rep=0;rep<reps;rep++){ [e setComputePipelineState:p_sg]; for(int i=0;i<15;i++)[e setBuffer:ab_o[i] offset:0 atIndex:i]; [e setBytes:&ao length:sizeof ao atIndex:15]; [e dispatchThreadgroups:MTLSizeMake(M*(H/8),splits,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
          [e setComputePipelineState:p_mg]; for(int i=0;i<3;i++)[e setBuffer:mb[i] offset:0 atIndex:i]; [e setBytes:&ao length:sizeof ao atIndex:3]; [e dispatchThreadgroups:MTLSizeMake(H*4,M,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
          if(of){ [e setComputePipelineState:p_rt]; for(int i=0;i<3;i++)[e setBuffer:rb[i] offset:0 atIndex:i]; [e setBytes:&r length:sizeof r atIndex:3]; [e dispatchThreadgroups:MTLSizeMake((r.n+255)/256,r.gy,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; } }
        [e endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted]; return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps; };
      auto time_new=[&](bool of,int reps){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; AttnA an=a; an.fuse=1; an.splits=splits; an.o_rot=of?64:0; an.o_off=D-64; an.o_block=of?32:0; an.o_cp=64; an.o_cst=1; an.o_tab=tab; an.ops=1; id<MTLBuffer> nb[15]={aq,awc,awbt,awu,acc,acbt,asel,apos,acu,asink,aout_n,aparts,acs,acnt,apos};
        [e setComputePipelineState:p_sg]; for(int i=0;i<15;i++)[e setBuffer:nb[i] offset:0 atIndex:i]; [e setBytes:&an length:sizeof an atIndex:15]; for(int rep=0;rep<reps;rep++) [e dispatchThreadgroups:MTLSizeMake(M*(H/8),splits,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted]; return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps; };
      time_old(5); time_new(of,5); std::vector<double> to,tn; for(int r=0;r<5;r++){ to.push_back(time_old(20)); tn.push_back(time_new(of,20)); }
      printf("ATTN_TIME M=%ld of=%d old=%.4f new=%.4f ms  (launches old=%d new=1)\n",M,(int)of,med(to),med(tn),of?3:2);
      printf("ATTN_AFTER M=%ld of=%d bitdiff=%ld\n",M,(int)of,bitdiff_u16(aout_o,aout_n,(size_t)M*H*D));
    }
  }
  // ---------------- q_b + rope: old gg_col + ds_rope_rows vs gg_col_rope
  {
    const long M=4,N=32768,K=1280, rowb=(K/256)*210;
    id<MTLComputePipelineState> p_col=pipe(ld,"gg_col_m4_bf16"), p_rope=pipe(la,"ds_rope_rows"), p_nr=pipe(lf,"gg_col_rope_m4_bf16");
    id<MTLBuffer> ax=mk(M*K*2), aw=mk((size_t)N*rowb), ay_o=mk(M*N*2), ay_n=mk(M*N*2), acs=mk(8*64*4), apos=mk(M*4), adummy=mk(16);
    fill_bf(ax,M*K,101); fill_q6(aw,rowb,N,202); fill_f(acs,8*64,0.5f,303); for(int m=0;m<M;m++)((int*)[apos contents])[m]=m;
    GgMatArgs ga{}; ga.x_ld=K; ga.w_ld=rowb; ga.y_ld=N; ga.M=M; ga.N=N; ga.K=K; ga.type=2;
    RopeA ra{}; ra.xp=N; ra.cp=64; ra.cst=1; ra.ps=1; ra.M=M; ra.tab_rows=8; ra.hd=512; ra.hrot=32; ra.off=448; ra.pairs=64*32; ra.gptj=1; ra.sign=1.0f;
    id<MTLBuffer> colb[3]={ax,aw,ay_o}, rb[3]={ay_o,acs,apos}, newb[3]={ax,aw,ay_n};
    { id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      [e setComputePipelineState:p_col]; for(int i=0;i<3;i++)[e setBuffer:colb[i] offset:0 atIndex:i]; [e setBytes:&ga length:sizeof ga atIndex:3]; [e dispatchThreadgroups:MTLSizeMake((N+31)/32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
      [e setComputePipelineState:p_rope]; for(int i=0;i<3;i++)[e setBuffer:rb[i] offset:0 atIndex:i]; [e setBytes:&ra length:sizeof ra atIndex:3]; [e dispatchThreads:MTLSizeMake(ra.pairs,M,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("qb old err %s\n",cb.error.localizedDescription.UTF8String); }
    GgRopeArgs nr{}; nr.x_ld=K; nr.w_ld=rowb; nr.y_ld=N; nr.M=M; nr.N=N; nr.K=K; nr.type=2; nr.rot=64; nr.off=448; nr.hd=512; nr.cp=64; nr.cst=1; nr.ps=1; nr.tab=8; nr.csp=(unsigned long)[acs gpuAddress]; nr.psp=(unsigned long)[apos gpuAddress];
    { id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; [e setComputePipelineState:p_nr]; for(int i=0;i<3;i++)[e setBuffer:newb[i] offset:0 atIndex:i]; [e setBytes:&nr length:sizeof nr atIndex:3]; [e dispatchThreadgroups:MTLSizeMake((N+31)/32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)]; [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("qb new err %s\n",cb.error.localizedDescription.UTF8String); }
    printf("QB_ROPE M=%ld bitdiff=%ld\n",M,bitdiff_u16(ay_o,ay_n,M*N));
    auto to_old=[&](int reps){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; for(int r=0;r<reps;r++){ [e setComputePipelineState:p_col]; for(int i=0;i<3;i++)[e setBuffer:colb[i] offset:0 atIndex:i]; [e setBytes:&ga length:sizeof ga atIndex:3]; [e dispatchThreadgroups:MTLSizeMake((N+31)/32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)]; [e setComputePipelineState:p_rope]; for(int i=0;i<3;i++)[e setBuffer:rb[i] offset:0 atIndex:i]; [e setBytes:&ra length:sizeof ra atIndex:3]; [e dispatchThreads:MTLSizeMake(ra.pairs,M,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)]; } [e endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted]; return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps; };
    auto to_new=[&](int reps){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; [e setComputePipelineState:p_nr]; for(int i=0;i<3;i++)[e setBuffer:newb[i] offset:0 atIndex:i]; [e setBytes:&nr length:sizeof nr atIndex:3]; for(int r=0;r<reps;r++) [e dispatchThreadgroups:MTLSizeMake((N+31)/32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)]; [e endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted]; return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps; };
    to_old(3); to_new(3); std::vector<double> a,b; for(int r=0;r<4;r++){ a.push_back(to_old(10)); b.push_back(to_new(10)); } printf("QB_ROPE_TIME old=%.4f new=%.4f ms\n",med(a),med(b));
  }
  // ---------------- shared gate_up + swiglu: old gg_warr x2 + ds_swiglu_clamped vs gg_warr_gated
  {
    const long M=4,N=4608,K=5120, half=N/2, rowb=(K/256)*210;
    id<MTLComputePipelineState> p_w=pipe(lg,"gg_warr_m4_bf16"), p_sw=pipe(la,"ds_swiglu_clamped"), p_ng=pipe(lf,"gg_warr_gated_m4_bf16");
    id<MTLBuffer> ax=mk(M*K*2), aw=mk((size_t)N*rowb), agu=mk(M*N*2), ay_o=mk(M*half*2), ay_n=mk(M*half*2);
    fill_bf(ax,M*K,404); fill_q6(aw,rowb,N,505);
    GgMatArgs ga{}; ga.x_ld=K; ga.w_ld=rowb; ga.y_ld=N; ga.M=M; ga.N=half; ga.K=K; ga.type=2;
    GgMatArgs gua=ga; gua.N=N;
    DsSwiA sw{}; sw.gp=N; sw.yp=half; sw.n=(int)half; sw.limit=10.0f;
    id<MTLBuffer> wb0[3]={ax,aw,agu}, swb[2]={agu,ay_o};
    { id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      [e setComputePipelineState:p_w]; [e setBuffer:ax offset:0 atIndex:0]; [e setBuffer:aw offset:0 atIndex:1]; [e setBuffer:agu offset:0 atIndex:2]; [e setBytes:&gua length:sizeof gua atIndex:3]; [e dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
      [e setComputePipelineState:p_sw]; [e setBuffer:agu offset:0 atIndex:0]; [e setBuffer:ay_o offset:0 atIndex:1]; [e setBytes:&sw length:sizeof sw atIndex:2]; [e dispatchThreadgroups:MTLSizeMake(M,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("gt old err %s\n",cb.error.localizedDescription.UTF8String); }
    GgGatedArgs ng{}; ng.x_ld=K; ng.w_ld=rowb; ng.y_ld=half; ng.M=M; ng.N=N; ng.K=K; ng.type=2; ng.limit=10.0f;
    id<MTLBuffer> nb[3]={ax,aw,ay_n};
    { id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; [e setComputePipelineState:p_ng]; for(int i=0;i<3;i++)[e setBuffer:nb[i] offset:0 atIndex:i]; [e setBytes:&ng length:sizeof ng atIndex:3]; [e dispatchThreadgroups:MTLSizeMake(half,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)]; [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("gt new err %s\n",cb.error.localizedDescription.UTF8String); }
    printf("GATED M=%ld bitdiff=%ld\n",M,bitdiff_u16(ay_o,ay_n,M*half));
    auto g_old=[&](int reps){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; for(int r=0;r<reps;r++){ [e setComputePipelineState:p_w]; [e setBuffer:ax offset:0 atIndex:0]; [e setBuffer:aw offset:0 atIndex:1]; [e setBuffer:agu offset:0 atIndex:2]; [e setBytes:&gua length:sizeof gua atIndex:3]; [e dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)]; [e setComputePipelineState:p_sw]; [e setBuffer:agu offset:0 atIndex:0]; [e setBuffer:ay_o offset:0 atIndex:1]; [e setBytes:&sw length:sizeof sw atIndex:2]; [e dispatchThreadgroups:MTLSizeMake(M,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; } [e endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted]; return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps; };
    auto g_new=[&](int reps){ id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; [e setComputePipelineState:p_ng]; for(int i=0;i<3;i++)[e setBuffer:nb[i] offset:0 atIndex:i]; [e setBytes:&ng length:sizeof ng atIndex:3]; for(int r=0;r<reps;r++) [e dispatchThreadgroups:MTLSizeMake(half,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)]; [e endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted]; return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps; };
    g_old(3); g_new(3); std::vector<double> a,b; for(int r=0;r<4;r++){ a.push_back(g_old(10)); b.push_back(g_new(10)); } printf("GATED_TIME old=%.4f new=%.4f ms\n",med(a),med(b));
  }
  return 0; } }
