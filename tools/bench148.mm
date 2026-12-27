// bench148: exactness + timing of slice 148 ds_nax_gemm_nt_f32 (Metal 4 tensor, 64x128x32 half
// staged) vs the production old gemm_nt_f32 M>=64 bucket kernel (ds_gemm_nt_bf16_m8 = c4 warp).
// macOS/Metal only, row kernels directly, no radiance build needed. From the repo root:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench148.mm -o /tmp/bench148
//   /tmp/bench148 libr4d/r4d_ds41_dense.metal
// Prints NEW_OLD_REL M N K rel_l2 maxabs nonfinite bitdiff and NEW_TIME/OLD_TIME ms (median).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
struct DsDenseGemm { long x_ld, w_ld, y_ld, M, N, K, ng; long xoff, woff, yoff; int yf32; int wmode; };
static id<MTLDevice> dev; static id<MTLCommandQueue> q; static NSMutableArray* keep;
static id<MTLBuffer> mk(size_t n){ id<MTLBuffer> b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared]; if(!b){printf("nil %zu\n",n);exit(1);} [keep addObject:b]; return b; }
static void fill_bf(id<MTLBuffer>b,size_t n,unsigned seed){ unsigned short*p=(unsigned short*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; unsigned e=124u+(s>>24)%5u; p[i]=(unsigned short)((((s>>28)&1u)<<15)|(e<<7)|((s>>16)&0x7fu)); } }
static id<MTLComputePipelineState> pipe(id<MTLLibrary> lib,const char* name){ id<MTLFunction> fn=[lib newFunctionWithName:[NSString stringWithUTF8String:name]]; if(!fn){printf("missing %s\n",name);exit(1);} NSError*e=nil; id<MTLComputePipelineState> p=[dev newComputePipelineStateWithFunction:fn error:&e]; if(!p){printf("pipe err %s %s\n",name,e.localizedDescription.UTF8String);exit(1);} return p; }
static double med(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }
static double time_d(id<MTLComputePipelineState> p, id<MTLBuffer> b0, id<MTLBuffer> b1, id<MTLBuffer> b2, DsDenseGemm* args, int gx, int gy, int tpt, int reps){
    id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; [e setComputePipelineState:p];
    [e setBuffer:b0 offset:0 atIndex:0]; [e setBuffer:b1 offset:0 atIndex:1]; [e setBuffer:b2 offset:0 atIndex:2]; [e setBytes:args length:sizeof *args atIndex:3];
    for(int r=0;r<reps;r++) [e dispatchThreadgroups:MTLSizeMake(gx,gy,1) threadsPerThreadgroup:MTLSizeMake(tpt,1,1)];
    [e endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("err %s\n",cb.error.localizedDescription.UTF8String);
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps; }
static void one(id<MTLComputePipelineState> p, id<MTLBuffer> b0, id<MTLBuffer> b1, id<MTLBuffer> b2, DsDenseGemm* args, int gx, int gy, int tpt){
    id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; [e setComputePipelineState:p];
    [e setBuffer:b0 offset:0 atIndex:0]; [e setBuffer:b1 offset:0 atIndex:1]; [e setBuffer:b2 offset:0 atIndex:2]; [e setBytes:args length:sizeof *args atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(gx,gy,1) threadsPerThreadgroup:MTLSizeMake(tpt,1,1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("errone %s\n",cb.error.localizedDescription.UTF8String); }
static void fill_f32(id<MTLBuffer>b,size_t n,unsigned seed){ float*p=(float*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; p[i]=((float)((int)s)/1073741824.0f)*1.5f; } }
static void runshape_wf32(id<MTLComputePipelineState> po, id<MTLComputePipelineState> pn, long M,long N,long K, unsigned seed){
  id<MTLBuffer> ax=mk((size_t)M*K*2), aw=mk((size_t)N*K*4), yo=mk((size_t)M*N*4), yn=mk((size_t)M*N*4);
  fill_bf(ax,(size_t)M*K,seed); fill_f32(aw,(size_t)N*K,seed*7+1);
  DsDenseGemm a{}; a.x_ld=K; a.w_ld=K; a.y_ld=N; a.M=M; a.N=N; a.K=K; a.ng=(N+3)/4; a.yf32=1; a.wmode=1;
  one(po,ax,aw,yo,&a,(int)((N+15)/16),(int)((M+7)/8),128);
  one(pn,ax,aw,yn,&a,(int)((M+63)/64),(int)((N+127)/128),128);
  one(po,ax,aw,yo,&a,(int)((N+15)/16),(int)((M+7)/8),128);
  one(pn,ax,aw,yn,&a,(int)((M+63)/64),(int)((N+127)/128),128);
  const float* o=(const float*)[yo contents]; const float* n=(const float*)[yn contents];
  size_t tot=(size_t)M*N; double ss=0, sd=0, mx=0; long nf=0, bd=0;
  for(size_t i=0;i<tot;i++){ float a1=o[i], b1=n[i]; if(!isfinite(a1)||!isfinite(b1)) nf++; double d=(double)a1-(double)b1; ss+=d*d; sd+=(double)a1*(double)a1; double ad=fabs(d); if(ad>mx) mx=ad; if(a1!=b1) bd++; }
  printf("WF32_REL   M=%ld N=%ld K=%ld rel_l2=%.3e maxabs=%.3e nonfinite=%ld bitdiff=%ld / %zu\n", M,N,K, sd>0?sqrt(ss/sd):0.0, mx, nf, bd, tot);
  std::vector<double> t0, t1;
  for(int r=0;r<4;r++){ one(po,ax,aw,yo,&a,(int)((N+15)/16),(int)((M+7)/8),128); one(pn,ax,aw,yn,&a,(int)((M+63)/64),(int)((N+127)/128),128); }
  for(int r=0;r<4;r++){ for(int i=0;i<4;i++){ t0.push_back(time_d(po,ax,aw,yo,&a,(int)((N+15)/16),(int)((M+7)/8),128,4)); t1.push_back(time_d(pn,ax,aw,yn,&a,(int)((M+63)/64),(int)((N+127)/128),128,4)); } }
  printf("WF32_TIME  M=%ld N=%ld K=%ld old=%.3f new=%.3f ms speedup=%.2fx\n", M,N,K, med(t0), med(t1), med(t0)/med(t1));
}
static void runshape(id<MTLComputePipelineState> po, id<MTLComputePipelineState> pn, long M,long N,long K, unsigned seed){
  id<MTLBuffer> ax=mk((size_t)M*K*2), aw=mk((size_t)N*K*2), yo=mk((size_t)M*N*4), yn=mk((size_t)M*N*4);
  fill_bf(ax,(size_t)M*K,seed); fill_bf(aw,(size_t)N*K,seed*7+1);
  DsDenseGemm a{}; a.x_ld=K; a.w_ld=K; a.y_ld=N; a.M=M; a.N=N; a.K=K; a.ng=(N+3)/4; a.yf32=1;
  one(po,ax,aw,yo,&a,(int)((N+15)/16),(int)((M+7)/8),128);
  one(pn,ax,aw,yn,&a,(int)((M+63)/64),(int)((N+127)/128),128);
  one(po,ax,aw,yo,&a,(int)((N+15)/16),(int)((M+7)/8),128);
  one(pn,ax,aw,yn,&a,(int)((M+63)/64),(int)((N+127)/128),128);
  const float* o=(const float*)[yo contents]; const float* n=(const float*)[yn contents];
  size_t tot=(size_t)M*N; double ss=0, sd=0, mx=0; long nf=0, bd=0;
  for(size_t i=0;i<tot;i++){ float a1=o[i], b1=n[i]; if(!isfinite(a1)||!isfinite(b1)) nf++; double d=(double)a1-(double)b1; ss+=d*d; sd+=(double)a1*(double)a1; double ad=fabs(d); if(ad>mx) mx=ad; if(a1!=b1) bd++; }
  printf("NEW_OLD_REL M=%ld N=%ld K=%ld rel_l2=%.3e maxabs=%.3e nonfinite=%ld bitdiff=%ld / %zu\n", M,N,K, sd>0?sqrt(ss/sd):0.0, mx, nf, bd, tot);
  // timing: 4x interleaved rounds
  std::vector<double> to[4], tn[4];
  for(int r=0;r<4;r++){ time_d(po,ax,aw,yo,&a,(int)((N+15)/16),(int)((M+7)/8),128,1); time_d(pn,ax,aw,yn,&a,(int)((M+63)/64),(int)((N+127)/128),128,1); }
  for(int r=0;r<4;r++){ for(int i=0;i<4;i++){ to[0].push_back(time_d(po,ax,aw,yo,&a,(int)((N+15)/16),(int)((M+7)/8),128,4)); tn[0].push_back(time_d(pn,ax,aw,yn,&a,(int)((M+63)/64),(int)((N+127)/128),128,4)); } }
  printf("NEW_TIME   M=%ld N=%ld K=%ld old=%.3f new=%.3f ms speedup=%.2fx\n", M,N,K, med(to[0]), med(tn[0]), med(to[0])/med(tn[0]));
}
int main(int argc,char**argv){ @autoreleasepool{
  setbuf(stdout,NULL); keep=[NSMutableArray new]; dev=MTLCreateSystemDefaultDevice(); q=[dev newCommandQueue];
  NSString* src=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:nil];
  NSError*err=nil; MTLCompileOptions*opt=[MTLCompileOptions new]; opt.languageVersion=(MTLLanguageVersion)(4<<16);
  id<MTLLibrary> l=[dev newLibraryWithSource:src options:opt error:&err]; if(!l){printf("lib %s\n",err.localizedDescription.UTF8String);return 1;}
  id<MTLComputePipelineState> po=pipe(l,"ds_gemm_nt_bf16_m8"), pn=pipe(l,"ds_nax_gemm_nt_f32"), pf=pipe(l,"ds_gemm_nt_f32_m8");
  runshape(po,pn,6144,1024,5120,11);
  runshape(po,pn,6144,384,5120,22);
  runshape(po,pn,2337,1024,5120,33);
  runshape(po,pn,6144,512,5120,44);   // compressor prefill at r=1 layers (N=hd=512? tail col 4 blocks)
  runshape(po,pn,1075,1024,5120,55);  // 130k prompt tail chunk
  runshape_wf32(pf,pn,6144,384,5120,66);  // router (f32 weights, 130k chunk)
  runshape_wf32(pf,pn,6144,128,5120,77);  // router at N=128
  runshape_wf32(pf,pn,1075,384,5120,88);  // router tail chunk
  return 0; } }
