// bench150: narrow-B verify tensor GEMM (gg_nb_q{8,5,6}_bf16, Metal 4 matmul2d 8x128x32)
// vs the production gemm_nt_ggml kernels at the daily verify-band shapes and M 1..6.
// macOS/Metal only, row kernels directly, no radiance build needed. From the repo root:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench150.mm -o /tmp/bench150
//   /tmp/bench150 libr4d/r4d_ds41_ggml_dec.metal libr4d/r4d_ds41_ggml.metal
// Prints per shape x M bitdiff/rel_l2 (new vs production old) and median timings; the M=4
// family aggregate is the slice 150 acceptance row.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
struct GgMatArgs { long x_ld, w_ld, y_ld, M, N, K, type; };
static id<MTLDevice> dev; static id<MTLCommandQueue> q; static NSMutableArray* keep;
static id<MTLBuffer> mk(size_t n){ id<MTLBuffer> b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared]; if(!b){printf("nil %zu\n",n);exit(1);} [keep addObject:b]; return b; }
static void fill_bf(id<MTLBuffer>b,size_t n,unsigned seed){ unsigned short*p=(unsigned short*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; unsigned e=124u+(s>>24)%5u; p[i]=(unsigned short)((((s>>28)&1u)<<15)|(e<<7)|((s>>16)&0x7fu)); } }
static void fill_blk(id<MTLBuffer>b,long rowbytes,long N,int ty,unsigned seed){ unsigned char*p=(unsigned char*)[b contents]; unsigned s=seed;
  const long bb=ty==0?34:ty==1?176:210;
  for(long n=0;n<N;n++) for(long blk=0;blk*bb<rowbytes;blk++){ unsigned char* qq=p+n*rowbytes+blk*bb; for(long i=0;i<bb;i++){ s=s*1103515245u+12345u; qq[i]=(unsigned char)(s>>16); }
    if(ty==0){ qq[0]=0x00; qq[1]=0x3c; }                       /* q8_0: d=1.0 f16 */
    else if(ty==1){ qq[0]=0x00; qq[1]=0x3c; qq[2]=0x00; qq[3]=0x3c; } /* q5_K: d=dmin=1.0 */
    else { qq[208]=0x00; qq[209]=0x3c; }                      /* q6_K: d=1.0 f16 */
  } }
static id<MTLComputePipelineState> pipe(id<MTLLibrary> lib,const char* name){ id<MTLFunction> fn=[lib newFunctionWithName:[NSString stringWithUTF8String:name]]; if(!fn){printf("missing %s\n",name);exit(1);} NSError*e=nil; id<MTLComputePipelineState> p=[dev newComputePipelineStateWithFunction:fn error:&e]; if(!p){printf("pipe err %s %s\n",name,e.localizedDescription.UTF8String);exit(1);} return p; }
static double med(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }
static long bitdiff_u16(id<MTLBuffer>a,id<MTLBuffer>b,size_t n){ unsigned short*x=(unsigned short*)[a contents],*y=(unsigned short*)[b contents]; long d=0; for(size_t i=0;i<n;i++) if(x[i]!=y[i]) d++; return d; }
static double rel_l2(id<MTLBuffer>a,id<MTLBuffer>b,size_t n){ unsigned short*x=(unsigned short*)[a contents],*y=(unsigned short*)[b contents]; double sn=0,sd=0; for(size_t i=0;i<n;i++){ float fx=0,fy=0; memcpy(&fx,x+i,4); memcpy(&fy,y+i,4); /* bf16 top bits in u16: decode */ uint ux=((uint)x[i])<<16, uy=((uint)y[i])<<16; memcpy(&fx,&ux,4); memcpy(&fy,&uy,4); double d=(double)fx-(double)fy; sn+=d*d; sd+=(double)fx*(double)fx; } return sd>0?sqrt(sn/sd):0.0; }
static double time_run(id<MTLComputePipelineState> p, id<MTLBuffer> __strong *bufs, const void* args, size_t asz, int gx, int tpt, int reps){
    id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; [e setComputePipelineState:p];
    for(int i=0;i<3;i++)[e setBuffer:bufs[i] offset:0 atIndex:i]; [e setBytes:args length:asz atIndex:3];
    for(int r=0;r<reps;r++) [e dispatchThreadgroups:MTLSizeMake(gx,1,1) threadsPerThreadgroup:MTLSizeMake(tpt,1,1)];
    [e endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("err %s\n",cb.error.localizedDescription.UTF8String);
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps; }
static void run_once(id<MTLComputePipelineState> p, id<MTLBuffer> __strong *bufs, const void* args, size_t asz, int gx, int tpt){
    id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder]; [e setComputePipelineState:p];
    for(int i=0;i<3;i++)[e setBuffer:bufs[i] offset:0 atIndex:i]; [e setBytes:args length:asz atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(gx,1,1) threadsPerThreadgroup:MTLSizeMake(tpt,1,1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; if(cb.error) printf("err %s\n",cb.error.localizedDescription.UTF8String); }
struct Sh { long N,K; int ty; const char* name; };
int main(int argc,char**argv){ @autoreleasepool{
  setbuf(stdout,NULL); keep=[NSMutableArray new]; dev=MTLCreateSystemDefaultDevice(); q=[dev newCommandQueue];
  NSString* srcD=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:nil];
  NSString* srcG=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[2]] encoding:NSUTF8StringEncoding error:nil];
  NSError*err=nil; MTLCompileOptions*opt=[MTLCompileOptions new]; opt.languageVersion=(MTLLanguageVersion)(4<<16);
  id<MTLLibrary> ld=[dev newLibraryWithSource:srcD options:opt error:&err]; if(!ld){printf("lib dec %s\n",err.localizedDescription.UTF8String);return 1;}
  id<MTLLibrary> lg=[dev newLibraryWithSource:srcG options:opt error:&err]; if(!lg){printf("lib ggml %s\n",err.localizedDescription.UTF8String);return 1;}
  id<MTLComputePipelineState> nbp[3]={pipe(ld,"gg_nb_q8_bf16"),pipe(ld,"gg_nb_q5_bf16"),pipe(ld,"gg_nb_q6_bf16")};
  id<MTLComputePipelineState> warr[5],mma_q8=pipe(ld,"gg_mmawk8_q8_bf16");
  const char* wn[5]={"gg_warr_m2_bf16","gg_warr_m3_bf16","gg_warr_m4_bf16","gg_warr_m5_bf16","gg_warr_m6_bf16"};
  for(int m=0;m<5;m++) warr[m]=pipe(lg,wn[m]);
  id<MTLComputePipelineState> mv[5]; const char* mvn[5]={"gg_mv32_256_bf16","gg_mv16_512_bf16","gg_mv12_640_bf16","gg_mv10_768_bf16","gg_mv8_1024_bf16"};
  for(int m=0;m<5;m++) mv[m]=pipe(lg,mvn[m]);
  const Sh shapes[] = {
    {5120,8192,2,"o_b_5120x8192_q6"}, {5120,8192,1,"o_b_5120x8192_q5"},
    {5120,2304,2,"down_5120x2304_q6"}, {5120,2304,0,"down_5120x2304_q8"},
    {4608,5120,0,"gate_up_4608x5120_q8"}, {25600,6144,2,"engram_25600x6144_q6"}
  };
  for (int M : {1,2,3,4,5,6}) {
    double sum_old=0,sum_new=0;
    for (const Sh& s : shapes) {
      const long rb = s.ty==0 ? (s.K/32)*34 : (s.K/256)*(s.ty==1?176:210);
      id<MTLBuffer> x=mk((size_t)M*s.K*2), w=mk((size_t)s.N*rb), yo=mk((size_t)M*s.N*2), yn=mk((size_t)M*s.N*2), yn2=mk((size_t)M*s.N*2);
      fill_bf(x,(size_t)M*s.K,100+M); fill_blk(w,rb,s.N,s.ty,200+M+1000*s.ty);
      GgMatArgs ga{}; ga.x_ld=s.K; ga.w_ld=rb; ga.y_ld=s.N; ga.M=M; ga.N=s.N; ga.K=s.K; ga.type=s.ty;
      id<MTLBuffer> bo[3]={x,w,yo}, bn[3]={x,w,yn}, bn2[3]={x,w,yn2};
      // production old kernel for this M/shape.
      id<MTLComputePipelineState> po; int pg, pt;
      if (M==1) { const long ng=s.K/8; const int wh=ng<=256?0:ng<=512?1:ng<=640?2:ng<=768?3:4;
        const long R=wh==0?32:wh==1?16:wh==2?12:wh==3?10:8; po=mv[wh]; pg=(int)((s.N+R-1)/R); pt=(int)(R*32); }
      else if (s.ty==0 && M==6) { po=mma_q8; pg=(int)((s.N+7)/8); pt=256; }
      else { po=warr[M-2]; pg=(int)s.N; pt=32; }
      run_once(po,bo,&ga,sizeof ga,pg,pt);
      run_once(nbp[s.ty],bn,&ga,sizeof ga,(int)((s.N+31)/32),128);
      run_once(nbp[s.ty],bn2,&ga,sizeof ga,(int)((s.N+31)/32),128);
      const long bd=bitdiff_u16(yo,yn,(size_t)M*s.N), det=bitdiff_u16(yn,yn2,(size_t)M*s.N);
      const double rl=rel_l2(yo,yn,(size_t)M*s.N);
      const int reps = (s.N*s.K > 1e8L) ? 8 : 20;
      time_run(po,bo,&ga,sizeof ga,pg,pt,3); time_run(nbp[s.ty],bn,&ga,sizeof ga,(int)((s.N+31)/32),128,3);
      std::vector<double> ta,tb; for(int r=0;r<5;r++){ ta.push_back(time_run(po,bo,&ga,sizeof ga,pg,pt,reps)); tb.push_back(time_run(nbp[s.ty],bn,&ga,sizeof ga,(int)((s.N+31)/32),128,reps)); }
      const double to=med(ta), tn=med(tb); sum_old+=to; sum_new+=tn;
      printf("R150 M=%d %-22s old=%.4f new=%.4f ratio=%.2fx bitdiff=%ld rel_l2=%.2e det=%ld\n",
             M, s.name, to, tn, to/tn, bd, rl, det);
    }
    printf("R150_SUM M=%d old=%.4f new=%.4f ratio=%.2fx cut=%.1f%%\n", M, sum_old, sum_new, sum_old/sum_new, 100.0*(1.0-sum_new/sum_old));
  }

  return 0; } }
