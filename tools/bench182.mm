// bench182: index_score ds_index_score_q4 full scan vs ds_index_score_nax_wide (wide BF16 NAX
// 32x32x128 MMA). macOS/Metal only, row kernels directly, no radiance build needed. From repo root:
//   clang++ -O2 -std=c++17 -framework Metal -framework Foundation \
//     tools/bench182.mm -o /tmp/bench182
//   /tmp/bench182 libr4d/r4d_ds41_attn.metal [reps=9] [it_n=4]
// Prints q4 (block=0 full scan, M=256, parts=32) vs wide medians at ctx 64150/130099, ratio 1/2,
// and exactness: max |d|, max rel to max(1,|q4|), violated 1e-3 cells, unequal cells, nonfinite
// counts, top-512 selected indices equal per row.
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
  const char* mpath = argc>1 ? argv[1] : "/Users/hlabs1/ai/src/radiance-mac/libr4d/r4d_ds41_attn.metal";
  int reps = argc>2 ? atoi(argv[2]) : 9;
  int it_n = argc>3 ? atoi(argv[3]) : 4;
  NSString* s=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:mpath] encoding:NSUTF8StringEncoding error:&e];
  MTLCompileOptions* o=[MTLCompileOptions new]; o.languageVersion=(MTLLanguageVersion)(4<<16);
  id<MTLLibrary> lib=[dev newLibraryWithSource:s options:o error:&e];
  if(!lib){printf("lib err %s\n",e.localizedDescription.UTF8String);return 1;}
  id<MTLComputePipelineState> p4=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ds_index_score_q4"] error:&e];
  if(!p4){printf("pipe q4 err %s\n",e.localizedDescription.UTF8String);return 1;}
  id<MTLComputePipelineState> pw=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ds_index_score_nax_wide"] error:&e];
  if(!pw){printf("pipe wide err %s\n",e.localizedDescription.UTF8String);return 1;}
  long ctxs[]={64150, 130099}; int ratios[]={1,2};
  int bad=0;
  for(int ci=0;ci<2;ci++){
    for(int ri=0;ri<2;ri++){
      long ctx=ctxs[ci], ratio=ratios[ri], M=256, IH=32, IDIM=128, C=ctx/ratio;
      long cbs=ratio, slot=144/ratio, nblk=C;
      long nb=C, nwords=(nb+31)/32;
      id<MTLBuffer> iq=mk(M*IH*IDIM*2), iw=mk(M*IH*2), ikc=mk((size_t)nblk*144), ibt=mk(C*4), ipos=mk(M*4), icu=mk(8), isc=mk(M*C*4), ikeep=mk(M*nwords*4);
      unsigned short* qh=(unsigned short*)[iq contents]; unsigned sd=11; for(long i=0;i<M*IH*IDIM;i++){sd=sd*1103515245u+12345u; qh[i]=(unsigned short)(0x3800u|((sd>>16)&0xff));}
      unsigned short* wh=(unsigned short*)[iw contents]; for(long i=0;i<M*IH;i++) wh[i]=(unsigned short)(0x3c00u + (unsigned)(i*7 & 0x70));
      unsigned char* kb=(unsigned char*)[ikc contents]; for(long i=0;i<nblk*144;i++){sd=sd*1103515245u+12345u; kb[i]=(unsigned char)((sd>>16)&0x7e);}
      int* bt=(int*)[ibt contents]; for(long i=0;i<C;i++) bt[i]=(int)i;
      int* pp=(int*)[ipos contents]; for(long m=0;m<M;m++) pp[m]=(int)(ratio*C-1);
      int* cp=(int*)[icu contents]; cp[0]=0; cp[1]=(int)M;
      memset([ikeep contents],0,(size_t)M*nwords*4);
      ScoreA a{}; a.qr=IH*IDIM; a.wr=IH; a.wc=1; a.btr=nblk; a.btc=1; a.ps=1; a.cs=1; a.sr=C; a.scs=1;
      a.nblk=nblk; a.cbs=(int)cbs; a.row0=0; a.nbt=(int)C; a.S=1; a.M=(int)M; a.Mv=(int)M; a.C=(int)C;
      a.H=(int)IH; a.ratio=(int)ratio; a.slot=(int)slot; a.kf8=1; a.wscale=1.0f/64.0f;
      a.kr=nwords; a.kcs=1; a.bshift=3; a.has_keep=0; a.block=0;
      id<MTLBuffer> b[8]={iq,iw,ikc,ibt,ipos,icu,isc,ikeep};
      a.parts=32; a.block=0;
      memset([isc contents],0,(size_t)M*C*4);
      double m0=tmed(p4,b,&a,(int)M,a.parts,reps);
      std::vector<float> full((float*)[isc contents], (float*)[isc contents]+(size_t)M*C);
      a.parts=it_n;
      int gx=(int)((C + it_n*32 - 1)/(it_n*32)), gy=(int)((M+23)/24);
      memset([isc contents],0,(size_t)M*C*4);
      double m1=tmed(pw,b,&a,gx,gy,reps);
      float* oo=(float*)[isc contents];
      size_t cells=(size_t)M*C;
      size_t nqfin=0,nwfin=0,neq=0,nviol=0; double maxabs=0.0,maxrel=0.0;
      for(size_t i=0;i<cells;i++){
        float u=oo[i], v=full[i];
        bool ufin=std::isfinite(u), vfin=std::isfinite(v);
        if(vfin) nqfin++;
        if(ufin) nwfin++;
        if(vfin && ufin) {
          unsigned ui,vi; memcpy(&ui,&u,4); memcpy(&vi,&v,4); if(ui!=vi) neq++;
          double d=fabs((double)u-(double)v);
          double rel=d/((fabs((double)v)>1.0)?fabs((double)v):1.0);
          if(d>maxabs) maxabs=d;
          if(rel>maxrel) maxrel=rel;
          if(rel>1e-3) nviol++;
        } else if(vfin!=ufin) { neq++; nviol++; }
        else { unsigned ui,vi; memcpy(&ui,&u,4); memcpy(&vi,&v,4); if(ui!=vi) neq++; }
      }
      std::vector<int> tq, tw; top512(full.data(),M,C,tq); top512(oo,M,C,tw);
      long tdiff=0, rowdiff=0; for(long m=0;m<M;m++){ bool rd=false; for(int k=0;k<512;k++) if(tq[(size_t)m*512+k]!=tw[(size_t)m*512+k]){ tdiff++; rd=true; } if(rd) rowdiff++; }
      long sdiff=setdiff512(tq,tw,M);
      printf("ctx=%6ld ratio=%ld C=%6ld M=%ld it_n=%d q4=%7.3f wide=%7.3f speed=%.2fx maxabs=%.6g maxrel=%.3g viol=%zu neq=%zu fin(q4=%zu,wide=%zu) top512_posdiff=%ld setdiff=%ld rowsdiff=%ld\n",
             ctx,ratio,C,M,it_n,m0,m1,m0/m1,maxabs,maxrel,nviol,neq,nqfin,nwfin,tdiff,sdiff,rowdiff);
      fflush(stdout);
      if(nviol||sdiff||nqfin!=nwfin) bad++;
    }
  }
  printf("bad_cases=%d\n",bad);
  return 0;
}}
