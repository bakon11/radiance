// bench145: index_score ds_index_score_q4 candidate-block gather exactness and timing.
// macOS/Metal only, row kernel directly, no radiance build needed. From the repo root:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench145.mm -o /tmp/bench145
//   /tmp/bench145 libr4d/r4d_ds41_attn.metal [reps=9]
// Prints full (block 0) vs gather (block 8) medians at ctx 22147 and 130099, parts 8/32,
// and a bitdiff: kept positions 0 diffs vs the full scan, unkept positions exactly -inf.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
int main(int argc,char**argv){@autoreleasepool{setbuf(stdout,NULL);keepbufs=[NSMutableArray new];dev=MTLCreateSystemDefaultDevice();q=[dev newCommandQueue];
  NSError* e=nil;
  const char* mpath = argc>1 ? argv[1] : "/Users/hlabs1/ai/src/radiance-mac/libr4d/r4d_ds41_attn.metal";
  int reps = argc>2 ? atoi(argv[2]) : 11;
  NSString* s=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:mpath] encoding:NSUTF8StringEncoding error:&e];
  MTLCompileOptions* o=[MTLCompileOptions new]; o.languageVersion=(MTLLanguageVersion)(4<<16);
  id<MTLLibrary> lib=[dev newLibraryWithSource:s options:o error:&e];
  if(!lib){printf("lib err %s\n",e.localizedDescription.UTF8String);return 1;}
  id<MTLComputePipelineState> p4=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ds_index_score_q4"] error:&e];
  if(!p4){printf("pipe err %s\n",e.localizedDescription.UTF8String);return 1;}
  long ctxs[]={22147, 130099}; int plist[]={8,32};
  for(int ci=0;ci<2;ci++){
    long ctx=ctxs[ci], ratio=1, M=256, IH=32, IDIM=128, C=ctx/ratio;
    long cbs=ratio, slot=144/ratio, nblk=C;
    long nb=(C+7)/8, nwords=(nb+31)/32;
    id<MTLBuffer> iq=mk(M*IH*IDIM*2), iw=mk(M*IH*2), ikc=mk((size_t)nblk*144), ibt=mk(C*4), ipos=mk(M*4), icu=mk(8), isc=mk(M*C*4), ikeep=mk(M*nwords*4);
    unsigned short* qh=(unsigned short*)[iq contents]; unsigned sd=11; for(long i=0;i<M*IH*IDIM;i++){sd=sd*1103515245u+12345u; qh[i]=(unsigned short)(0x3800u|((sd>>16)&0xff));}
    unsigned short* wh=(unsigned short*)[iw contents]; for(long i=0;i<M*IH;i++) wh[i]=0x3c00;
    unsigned char* kb=(unsigned char*)[ikc contents]; for(long i=0;i<nblk*144;i++){sd=sd*1103515245u+12345u; kb[i]=(unsigned char)((sd>>16)&0x7e);}
    int* bt=(int*)[ibt contents]; for(long i=0;i<C;i++) bt[i]=(int)i;
    int* pp=(int*)[ipos contents]; for(long m=0;m<M;m++) pp[m]=(int)(ratio*C-1);
    int* cp=(int*)[icu contents]; cp[0]=0; cp[1]=(int)M;
    /* keep: 2048 blocks a row (like index_candidates topk_blocks=2048), spread deterministically */
    int ksel = 2048 < nb ? 2048 : (int)nb;
    int* kw=(int*)[ikeep contents]; memset(kw,0,(size_t)M*nwords*4);
    for(int m=0;m<M;m++) for(int i=0;i<ksel;i++){ long b=(long)i*nb/ksel; kw[m*nwords + b/32] |= (int)(1u<<(b&31)); }
    ScoreA a{}; a.qr=IH*IDIM; a.wr=IH; a.wc=1; a.btr=nblk; a.btc=1; a.ps=1; a.cs=1; a.sr=C; a.scs=1;
    a.nblk=nblk; a.cbs=(int)cbs; a.row0=0; a.nbt=(int)C; a.S=1; a.M=(int)M; a.Mv=(int)M; a.C=(int)C;
    a.H=(int)IH; a.ratio=(int)ratio; a.slot=(int)slot; a.kf8=1; a.wscale=1.0f/64.0f;
    a.kr=nwords; a.kcs=1; a.bshift=3; a.has_keep=1;
    id<MTLBuffer> b[8]={iq,iw,ikc,ibt,ipos,icu,isc,ikeep};
    for(int pi=0;pi<2;pi++){
      a.parts=plist[pi]; a.block=0;
      memset([isc contents],0,M*C*4);
      double m0=tmed(p4,b,&a,(int)M,a.parts,reps);
      std::vector<float> full((float*)[isc contents], (float*)[isc contents]+M*C);
      a.block=8;
      memset([isc contents],0,M*C*4);
      double m1=tmed(p4,b,&a,(int)M,a.parts,reps);
      float* oo=(float*)[isc contents];
      long badkept=0, badunkept=0, nkept=0;
      for(long m=0;m<M;m++){
        int* km = kw + m*nwords;
        for(long j=0;j<C;j++){
          long bk=j/8; int ok=((km[bk/32]>>(bk&31))&1);
          float u; memcpy(&u,&oo[m*C+j],4); float v=full[m*C+j];
          if(ok){ nkept++; unsigned u1,u2; memcpy(&u1,&u,4); memcpy(&u2,&v,4); if(u1!=u2) badkept++; }
          else { unsigned hu; float inf=-INFINITY; memcpy(&hu,&u,4); unsigned hi; memcpy(&hi,&inf,4); if(hu!=hi) badunkept++; }
        }
      }
      printf("ctx=%6ld parts=%2d full=%7.3f gather=%7.3f speed=%.2fx kept=%ld badkept=%ld badunkept=%ld\n", ctx, a.parts, m0, m1, m0/m1, nkept, badkept, badunkept);
      fflush(stdout);
      a.block=0;
    }
  }
  return 0;
}}
