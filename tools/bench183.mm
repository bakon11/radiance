// bench183: index_score candidate-block gather ds_index_score_q4 (slice 145) vs
// ds_index_score_nax_gather_wide (slice 183, wide BF16 NAX 16x32x32 MMA on kept blocks).
// macOS/Metal only, row kernels directly, no radiance build needed. From repo root:
//   xcrun clang++ -O2 -std=c++17 -framework Metal -framework Foundation \
//     tools/bench183.mm -o /tmp/bench183
//   /tmp/bench183 libr4d/r4d_ds41_attn.metal [reps=9]
// Prints q4 gather (host parts 32, plus 145's parts 8) vs wide medians at M=256, ctx
// 64150/130099, ratio 1/2, and exactness: kept max |d| / max rel to max(1,|q4|), violated
// 1e-3 cells, unkept != -inf, q4-gather kept/unkept sanity, finite counts, NaN/Inf, top-512
// selected index sorted-set diff (wide vs q4 gather).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
struct ScoreA { int64_t qr, wr, wc, btr, btc, ps, cs, sr, scs, nblk, cbs, row0;
    int32_t nbt, S, M, Mv, C, H, ratio, slot, kf8; float wscale; int32_t parts;
    int32_t block, bshift, has_keep, pad; int64_t kr, kcs; };
static id<MTLDevice> dev; static id<MTLCommandQueue> q; static NSMutableArray* keepbufs;
static id<MTLBuffer> mk(size_t n){ id<MTLBuffer> b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared]; [keepbufs addObject:b]; return b; }
static void dispatch1(id<MTLComputePipelineState> p, id<MTLBuffer>* b, ScoreA* a, int gx, int gy){
  id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
  [e setComputePipelineState:p]; for(int i=0;i<8;i++)[e setBuffer:b[i] offset:0 atIndex:i];
  [e setBytes:a length:sizeof(*a) atIndex:8];
  [e dispatchThreadgroups:MTLSizeMake(gx,gy,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
  [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
  if(cb.error) printf("err %s\n",cb.error.localizedDescription.UTF8String);
}
static double tmed(id<MTLComputePipelineState> p, id<MTLBuffer>* b, ScoreA* a, int gx, int gy, int reps){
  for(int i=0;i<2;i++) dispatch1(p,b,a,gx,gy);
  std::vector<double> v;
  for(int i=0;i<reps;i++){ auto t0=std::chrono::steady_clock::now(); dispatch1(p,b,a,gx,gy);
    v.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()); }
  std::sort(v.begin(), v.end()); return v[v.size()/2];
}
static long setdiff512(const std::vector<int>& a, const std::vector<int>& b, long M){
  long diff=0;
  std::vector<int> x(512), y(512);
  for(long m=0;m<M;m++){
    for(int k=0;k<512;k++){ x[k]=a[(size_t)m*512+k]; y[k]=b[(size_t)m*512+k]; }
    std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end());
    long i=0,j=0;
    while(i<512 && j<512){ if(x[i]==y[j]){i++;j++;} else if(x[i]<y[j]){diff++;i++;} else {diff++;j++;} }
    diff += (512-i)+(512-j);
  }
  return diff;
}
static void top512(const float* s, long M, long C, std::vector<int>& out){
  out.assign((size_t)M*512, 0);
  std::vector<int> idx((size_t)C);
  for(long m=0;m<M;m++){
    const float* row = s + (size_t)m*C;
    for(long j=0;j<C;j++) idx[j]=(int)j;
    auto cmp=[row](int x,int y){ float a=row[x], b=row[y]; if(a!=b) return a>b; return x<y; };
    std::nth_element(idx.begin(), idx.begin()+512, idx.end(), cmp);
    std::sort(idx.begin(), idx.begin()+512, cmp);
    for(int k=0;k<512;k++) out[(size_t)m*512+k]=idx[k];
  }
}
int main(int argc,char**argv){@autoreleasepool{setbuf(stdout,NULL);keepbufs=[NSMutableArray new];dev=MTLCreateSystemDefaultDevice();q=[dev newCommandQueue];
  NSError* e=nil;
  const char* mpath = argc>1 ? argv[1] : "/Users/hlabs1/ai/src/radiance-mac-183/libr4d/r4d_ds41_attn.metal";
  int reps = argc>2 ? atoi(argv[2]) : 9;
  NSString* s=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:mpath] encoding:NSUTF8StringEncoding error:&e];
  MTLCompileOptions* o=[MTLCompileOptions new]; o.languageVersion=(MTLLanguageVersion)(4<<16);
  id<MTLLibrary> lib=[dev newLibraryWithSource:s options:o error:&e];
  if(!lib){printf("lib err %s\n",e.localizedDescription.UTF8String);return 1;}
  id<MTLComputePipelineState> p4=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ds_index_score_q4"] error:&e];
  if(!p4){printf("pipe q4 err %s\n",e.localizedDescription.UTF8String);return 1;}
  id<MTLComputePipelineState> pw=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ds_index_score_nax_gather_wide"] error:&e];
  if(!pw){printf("pipe wide gather err %s\n",e.localizedDescription.UTF8String);return 1;}
  long ctxs[]={64150, 130099}; int ratios[]={1,2};
  int bad=0;
  for(int ci=0;ci<2;ci++){
    for(int ri=0;ri<2;ri++){
      long ctx=ctxs[ci], ratio=ratios[ri], M=256, IH=32, IDIM=128, C=ctx/ratio;
      long cbs=ratio, slot=144/ratio, nblk=C;
      long nb=(C+7)/8, nwords=(nb+31)/32;
      id<MTLBuffer> iq=mk(M*IH*IDIM*2), iw=mk(M*IH*2), ikc=mk((size_t)nblk*144), ibt=mk(C*4), ipos=mk(M*4), icu=mk(8), isc=mk(M*C*4), ikeep=mk(M*nwords*4);
      unsigned short* qh=(unsigned short*)[iq contents]; unsigned sd=11; for(long i=0;i<M*IH*IDIM;i++){sd=sd*1103515245u+12345u; qh[i]=(unsigned short)(0x3800u|((sd>>16)&0xff));}
      unsigned short* wh=(unsigned short*)[iw contents]; for(long i=0;i<M*IH;i++) wh[i]=(unsigned short)(0x3c00u + (unsigned)(i*7 & 0x70));
      unsigned char* kb=(unsigned char*)[ikc contents]; for(long i=0;i<nblk*144;i++){sd=sd*1103515245u+12345u; kb[i]=(unsigned char)((sd>>16)&0x7e);}
      int* bt=(int*)[ibt contents]; for(long i=0;i<C;i++) bt[i]=(int)i;
      int* pp=(int*)[ipos contents]; for(long m=0;m<M;m++) pp[m]=(int)(ratio*C-1);
      int* cp=(int*)[icu contents]; cp[0]=0; cp[1]=(int)M;
      /* keep: 2048 blocks a row (like index_candidates topk_blocks=2048), spread like bench145 */
      int ksel = 2048 < nb ? 2048 : (int)nb;
      int* kw=(int*)[ikeep contents]; memset(kw,0,(size_t)M*nwords*4);
      std::vector<uint8_t> iskept((size_t)C, 0);
      for(int m=0;m<M;m++) for(int i=0;i<ksel;i++){ long b=(long)i*nb/ksel; kw[(size_t)m*nwords + b/32] |= (int)(1u<<(b&31)); }
      for(int i=0;i<ksel;i++){ long b=(long)i*nb/ksel; for(int u=0;u<8;u++){ long j=b*8+u; if(j<C) iskept[(size_t)j]=1; } }
      ScoreA a{}; a.qr=IH*IDIM; a.wr=IH; a.wc=1; a.btr=nblk; a.btc=1; a.ps=1; a.cs=1; a.sr=C; a.scs=1;
      a.nblk=nblk; a.cbs=(int)cbs; a.row0=0; a.nbt=(int)C; a.S=1; a.M=(int)M; a.Mv=(int)M; a.C=(int)C;
      a.H=(int)IH; a.ratio=(int)ratio; a.slot=(int)slot; a.kf8=1; a.wscale=1.0f/64.0f;
      a.kr=nwords; a.kcs=1; a.bshift=3; a.has_keep=1;
      id<MTLBuffer> b[8]={iq,iw,ikc,ibt,ipos,icu,isc,ikeep};
      float* oo=(float*)[isc contents];
      /* ground truth: q4 full scan (block 0) */
      a.block=0; a.parts=32;
      memset(oo,0,(size_t)M*C*4);
      dispatch1(p4,b,&a,(int)M,(int)a.parts);
      std::vector<float> full(oo, oo+(size_t)M*C);
      /* q4 gather arm (parts 32 = host gather grid; parts 8 = bench145's 2.064 ms row) */
      a.block=8; a.parts=32;
      memset(oo,0,(size_t)M*C*4);
      double m4g=tmed(p4,b,&a,(int)M,(int)a.parts,reps);
      std::vector<float> g4(oo, oo+(size_t)M*C);
      a.parts=8;
      double m4g8=tmed(p4,b,&a,(int)M,8,reps);
      /* wide gather arm: init NaN so a missing column is caught */
      a.parts=1;
      for(size_t i=0;i<(size_t)M*C;i++) oo[i]=NAN;
      double mwg=tmed(pw,b,&a,(int)M,1,reps);
      size_t nkept=0, nqfin=0, nwfin=0, naninf=0, unkept_bad=0, q4g_unkept_bad=0;
      size_t q4g_keptbad=0, nviol=0;
      double maxabs=0.0, maxrel=0.0;
      float inf=-INFINITY; unsigned infbits; memcpy(&infbits,&inf,4);
      for(long m=0;m<M;m++){
        for(long j=0;j<C;j++){
          const size_t i=(size_t)m*C+j;
          const float u=oo[i], v=full[i], g=g4[i];
          unsigned uu,gg; memcpy(&uu,&u,4); memcpy(&gg,&g,4);
          bool ufin=std::isfinite(u), gfin=std::isfinite(g);
          if(gfin) nqfin++;
          if(ufin) nwfin++;
          if(std::isfinite(u) || u==-INFINITY){} else naninf++;
          if(iskept[(size_t)j]){
            nkept++;
            unsigned vv; memcpy(&vv,&v,4);
            if(gg!=vv) q4g_keptbad++;
            if(!ufin){ nviol++; continue; }
            double d=fabs((double)u-(double)v);
            double rel=d/((fabs((double)v)>1.0)?fabs((double)v):1.0);
            if(d>maxabs) maxabs=d;
            if(rel>maxrel) maxrel=rel;
            if(rel>1e-3) nviol++;
          } else {
            if(uu!=infbits) unkept_bad++;
            if(gg!=infbits) q4g_unkept_bad++;
          }
        }
      }
      std::vector<int> tw, tq; top512(oo,M,C,tw); top512(g4.data(),M,C,tq);
      long tdiff=0, rowdiff=0; for(long m=0;m<M;m++){ bool rd=false; for(int k=0;k<512;k++) if(tq[(size_t)m*512+k]!=tw[(size_t)m*512+k]){ tdiff++; rd=true; } if(rd) rowdiff++; }
      long sdiff=setdiff512(tq,tw,M);
      printf("ctx=%6ld ratio=%ld C=%6ld M=%ld q4g32=%7.3f q4g8=%7.3f wide=%7.3f speed32=%.2fx speed8=%.2fx maxabs=%.6g maxrel=%.3g viol=%zu kept=%zu unkept_bad=%zu q4g_keptbad=%zu q4g_unkeptbad=%zu fin(q4g=%zu,wide=%zu) naninf=%zu top512_posdiff=%ld setdiff=%ld rowsdiff=%ld\n",
             ctx,ratio,C,M,m4g,m4g8,mwg,m4g/mwg,m4g8/mwg,maxabs,maxrel,nviol,nkept,unkept_bad,q4g_keptbad,q4g_unkept_bad,nqfin,nwfin,naninf,tdiff,sdiff,rowdiff);
      fflush(stdout);
      if(nviol||unkept_bad||q4g_keptbad||q4g_unkept_bad||sdiff||nqfin!=nwfin||naninf||nwfin!=nkept) bad++;
    }
  }
  printf("bad_cases=%d\n",bad);
  return 0;
}}
