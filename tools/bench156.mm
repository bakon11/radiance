// bench156: slice 156 decode attention — ds_attn_dec_sgmm (base f3ae9dcd) vs
// ds_attn_dec_sgmm_h16 (16-head key-sharing tile), same process, two
// compiled .metal libraries, medians of alternating 20-dispatch runs, bitdiff/rel_l2.
// macOS/Metal only, row kernels directly, no radiance build needed. From the repo root:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench156.mm -o /tmp/bench156
//   git show f3ae9dcd:libr4d/r4d_ds41_attn.metal > /tmp/base156.metal
//   /tmp/bench156 /tmp/base156.metal libr4d/r4d_ds41_attn.metal [M] [splitsOld] [splitsNew] [tile=16|0]
// Prints sha256 of both .metal files, then for shared (verify-band) and per-row selections:
// FOLD (fuse=1, o_rope_rot=64: the daily attn_sparse_sink_fold path), UNFUSED (kernel + merge),
// and KERNEL (fuse=0 kernel alone) medians and new/old ratios, with the output bitdiff/rel_l2
// at the fold path (new vs base, M*H*512 bf16 elements).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
struct DsAttnA {
    long qr, outr, wbtr, wbtc, nwblk, cbtr, cbtc, ncblk, selr, selc, wus, ps, cs, sks;
    int nwbt, bs, ncbt, cbs, ratio, S, M, H, win, nk, cslot, lf8, comp;
    float scale;
    int splits;
    long o_cp, o_cst, o_tab, ops;
    int o_rot, o_off, o_block;
    int fuse;
    int vec;
};
static_assert(sizeof(DsAttnA) == 232, "DsAttnA layout drift");
static id<MTLDevice> dev; static id<MTLCommandQueue> q; static NSMutableArray* keep;
static id<MTLBuffer> mk(size_t n){ id<MTLBuffer> b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared]; if(!b){printf("nil %zu\n",n);exit(1);} [keep addObject:b]; return b; }
static void fill_bytes(id<MTLBuffer>b,size_t n,unsigned seed){ unsigned char*p=(unsigned char*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; p[i]=(unsigned char)(s>>16); } }
static void fill_bf(id<MTLBuffer>b,size_t n,unsigned seed){ unsigned short*p=(unsigned short*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; unsigned e=124u+(s>>24)%5u; p[i]=(unsigned short)((((s>>28)&1u)<<15)|(e<<7)|((s>>16)&0x7fu)); } }
static void fill_lf8(id<MTLBuffer>b,size_t n,unsigned seed){ unsigned char*p=(unsigned char*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; p[i]=(unsigned char)(0x20u+((s>>16)%0x30u)); } }
static void fill_f(id<MTLBuffer>b,size_t n,float amp,unsigned seed){ float*p=(float*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; p[i]=amp*((float)((s>>8)&0xffff)/32768.0f-1.0f); } }
static id<MTLComputePipelineState> pipe(id<MTLLibrary> lib,const char* name){ id<MTLFunction> fn=[lib newFunctionWithName:[NSString stringWithUTF8String:name]]; if(!fn){printf("missing %s\n",name);exit(1);} NSError*e=nil; id<MTLComputePipelineState> p=[dev newComputePipelineStateWithFunction:fn error:&e]; if(!p){printf("pipe err %s %s\n",name,e.localizedDescription.UTF8String);exit(1);} return p; }
static double med(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }
static long bitdiff_u16(id<MTLBuffer>a,id<MTLBuffer>b,size_t n){ unsigned short*x=(unsigned short*)[a contents],*y=(unsigned short*)[b contents]; long d=0; for(size_t i=0;i<n;i++) if(x[i]!=y[i]) d++; return d; }
static double rel_l2(id<MTLBuffer>a,id<MTLBuffer>b,size_t n){ unsigned short*x=(unsigned short*)[a contents],*y=(unsigned short*)[b contents]; double sn=0,sd=0; for(size_t i=0;i<n;i++){ uint ux=((uint)x[i])<<16, uy=((uint)y[i])<<16; float fx,fy; memcpy(&fx,&ux,4); memcpy(&fy,&uy,4); double d=(double)fx-(double)fy; sn+=d*d; sd+=(double)fx*(double)fx; } return sd>0?sqrt(sn/sd):0.0; }
static void sha256_file(const char* path, char* out){
    FILE* f = fopen(path, "rb"); if (!f) { strcpy(out, "?"); return; }
    unsigned char buf[65536]; CC_SHA256_CTX c; CC_SHA256_Init(&c); size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) CC_SHA256_Update(&c, buf, (CC_LONG)n);
    fclose(f); unsigned char d[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_Final(d, &c);
    static const char* hx = "0123456789abcdef"; char* p = out;
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) { *p++ = hx[d[i] >> 4]; *p++ = hx[d[i] & 15]; }
    *p = 0;
}
static id<MTLBuffer> g_bufs[15];
static void set_common(id<MTLComputeCommandEncoder> e, int nb){
    for(int i=0;i<nb;i++) [e setBuffer:g_bufs[i] offset:0 atIndex:i];
}
static double time_one(id<MTLComputePipelineState> p1, id<MTLComputePipelineState> p2,
                       __unsafe_unretained id<MTLBuffer> *bufs, const DsAttnA* a, size_t asz,
                       int gx1,int gy1,int tpt1, int gx2,int gy2,int tpt2, int reps, bool merge){
    id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    for(int r=0;r<reps;r++){
        [e setComputePipelineState:p1];
        for(int i=0;i<15;i++) [e setBuffer:bufs[i] offset:0 atIndex:i];
        [e setBytes:a length:asz atIndex:15];
        [e dispatchThreadgroups:MTLSizeMake(gx1,gy1,1) threadsPerThreadgroup:MTLSizeMake(tpt1,1,1)];
        if (merge) {
            [e setComputePipelineState:p2];
            [e setBuffer:bufs[11] offset:0 atIndex:0];
            [e setBuffer:bufs[9] offset:0 atIndex:1];
            [e setBuffer:bufs[10] offset:0 atIndex:2];
            [e setBytes:a length:asz atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(gx2,gy2,1) threadsPerThreadgroup:MTLSizeMake(tpt2,1,1)];
        }
    }
    [e endEncoding]; auto t0=std::chrono::steady_clock::now(); [cb commit]; [cb waitUntilCompleted];
    if(cb.error) printf("err %s\n",cb.error.localizedDescription.UTF8String);
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps;
}
static void run_once(id<MTLComputePipelineState> p1, id<MTLComputePipelineState> p2,
                     __unsafe_unretained id<MTLBuffer> *bufs, const DsAttnA* a, size_t asz,
                     int gx1,int gy1,int tpt1, int gx2,int gy2,int tpt2, bool merge){
    id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    [e setComputePipelineState:p1];
    for(int i=0;i<15;i++) [e setBuffer:bufs[i] offset:0 atIndex:i];
    [e setBytes:a length:asz atIndex:15];
    [e dispatchThreadgroups:MTLSizeMake(gx1,gy1,1) threadsPerThreadgroup:MTLSizeMake(tpt1,1,1)];
    if (merge) {
        [e setComputePipelineState:p2];
        [e setBuffer:bufs[11] offset:0 atIndex:0];
        [e setBuffer:bufs[9] offset:0 atIndex:1];
        [e setBuffer:bufs[10] offset:0 atIndex:2];
        [e setBytes:a length:asz atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(gx2,gy2,1) threadsPerThreadgroup:MTLSizeMake(tpt2,1,1)];
    }
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if(cb.error) printf("err %s\n",cb.error.localizedDescription.UTF8String);
}
int main(int argc,char**argv){ @autoreleasepool{
  setbuf(stdout,NULL); keep=[NSMutableArray new]; dev=MTLCreateSystemDefaultDevice(); q=[dev newCommandQueue];
  if(argc<3){printf("usage: bench156 base.metal new.metal [M=4] [splitsOld=16] [splitsNew=16] [tile=16]\n");return 2;}
  NSError*err=nil;
  NSString* so=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:nil];
  NSString* sn=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[2]] encoding:NSUTF8StringEncoding error:nil];
  MTLCompileOptions*opt=[MTLCompileOptions new]; opt.languageVersion=(MTLLanguageVersion)(4<<16);
  id<MTLLibrary> la=[dev newLibraryWithSource:so options:opt error:&err]; if(!la){printf("lib base %s\n",err.localizedDescription.UTF8String);return 1;}
  id<MTLLibrary> lb=[dev newLibraryWithSource:sn options:opt error:&err]; if(!lb){printf("lib new %s\n",err.localizedDescription.UTF8String);return 1;}
  const long M=argc>3?atol(argv[3]):4, splitsOld=argc>4?atol(argv[4]):16, splitsNew=argc>5?atol(argv[5]):16;
  const long tile=argc>6?atol(argv[6]):16;
  const long H=64,D=512,win=128,topk=512,ratio=2,NE=22528,bs=16,nwbt=16;
  const long cslots=544,cslot=cslots/ratio,nk=win+topk; const long tab=NE+8;
  char hso[65],hsn[65]; sha256_file(argv[1],hso); sha256_file(argv[2],hsn);
  printf("SHA256 base=%s new=%s\n",hso,hsn);
  printf("GEOM M=%ld H=%ld D=%ld win=%ld topk=%ld ratio=%ld lf8=1 NE=%ld splitsOld=%ld splitsNew=%ld tile=%ld\n",
         M,H,D,win,topk,ratio,NE,splitsOld,splitsNew,tile);
  const long maxsp = splitsOld>splitsNew?splitsOld:splitsNew;
  id<MTLBuffer> aq=mk(M*H*D*2), awc=mk(nwbt*bs*D*2), awbt=mk(nwbt*4), awu=mk(4), acc=mk(NE*cslots), acbt=mk(NE*4), asel=mk(M*topk*4), apos=mk(M*4), acu=mk(8), asink=mk(H*4), aout_a=mk(M*H*D*2), aout_b=mk(M*H*D*2), aparts_a=mk((size_t)M*maxsp*H*514*4), aparts_b=mk((size_t)M*maxsp*H*514*4), acs=mk(tab*64*4), acnt_a=mk(4096), acnt_b=mk(4096);
  fill_bf(aq,M*H*D,11); fill_bf(awc,nwbt*bs*D,22); fill_lf8(acc,NE*cslots,33);
  for(int i=0;i<nwbt;i++) ((int*)[awbt contents])[i]=i; ((int*)[awu contents])[0]=(int)win;
  for(long i=0;i<NE;i++) ((int*)[acbt contents])[i]=(int)i;
  for(long m=0;m<M;m++) ((int*)[apos contents])[m]=(int)(NE-1+m);
  ((int*)[acu contents])[0]=0; ((int*)[acu contents])[1]=(int)M;
  fill_f(asink,H,0.5f,44); fill_f(acs,tab*64,0.5f,55);
  id<MTLComputePipelineState> p_old=pipe(la,"ds_attn_dec_sgmm"), p_new=pipe(lb,tile==0?"ds_attn_dec_sgmm":"ds_attn_dec_sgmm_h16");
  id<MTLComputePipelineState> p_mold=pipe(la,"ds_attn_dec_sgmm_merge"), p_mnew=pipe(lb,"ds_attn_dec_sgmm_merge");
  DsAttnA a{}; a.qr=H*D; a.outr=H*D; a.wbtr=nwbt; a.wbtc=1; a.nwblk=nwbt; a.cbtr=NE; a.cbtc=1; a.ncblk=NE;
  a.selr=topk; a.selc=1; a.wus=1; a.ps=1; a.cs=1; a.sks=1; a.nwbt=nwbt; a.bs=bs; a.ncbt=NE; a.cbs=ratio; a.ratio=ratio;
  a.S=1; a.M=(int)M; a.H=(int)H; a.win=(int)win; a.nk=(int)nk; a.cslot=(int)cslot; a.lf8=1; a.comp=1;
  a.scale=0.0441942f; a.ops=1; a.o_cp=64; a.o_cst=1; a.o_tab=tab; a.o_off=D-64; a.o_block=32; a.vec=1;
  const long gxOld = M*(H/8), gxNew = tile==0 ? gxOld : M*(H/tile);
  const int tptNew = 128;
  for (int selmode = 0; selmode < 2; ++selmode) {
    printf("SELMODE=%d %s\n", selmode, selmode==0 ? "shared (verify rows: same selected list)" : "per-row random selection");
    { unsigned s=777u; for(long k=0;k<topk;k++){ s=s*1103515245u+12345u; const int c=(int)((s>>8)%NE);
        for(long m=0;m<M;m++) ((int*)[asel contents])[m*topk+k]=c; } }
    if (selmode==1) { unsigned s=999u; for(long m=0;m<M;m++) for(long k=0;k<topk;k++){ s=s*1103515245u+12345u; ((int*)[asel contents])[m*topk+k]=(int)((s>>8)%NE); } }
    // three arms: fold (fuse=1, o_rope_rot=64), unfused (kernel+merge), kernel alone (fuse=0)
    for (int arm = 0; arm < 3; ++arm) {
      const char* nm = arm==0 ? "FOLD" : arm==1 ? "UNFUSED" : "KERNEL";
      const bool fuse = arm == 0;
      const bool merge = arm == 1;
      const int ofold = arm == 0 ? 64 : 0;
      DsAttnA ao=a, an=a;
      ao.fuse = fuse ? 1 : 0; an.fuse = fuse ? 1 : 0;
      ao.splits = (int)splitsOld; an.splits = (int)splitsNew;
      ao.o_rot = ofold; an.o_rot = ofold;
      id<MTLBuffer> ba[15]={aq,awc,awbt,awu,acc,acbt,asel,apos,acu,asink,aout_a,aparts_a,acs,acnt_a,apos};
      id<MTLBuffer> bb[15]={aq,awc,awbt,awu,acc,acbt,asel,apos,acu,asink,aout_b,aparts_b,acs,acnt_b,apos};
      memset([acnt_a contents],0,4096); memset([acnt_b contents],0,4096);
      run_once(p_old,p_mold,ba,&ao,sizeof ao,(int)gxOld,(int)splitsOld,128,(int)(H*4),(int)M,32,merge);
      run_once(p_new,p_mnew,bb,&an,sizeof an,(int)splitsNew,(int)gxNew,tptNew,(int)(H*4),(int)M,32,merge);
      const long bd=bitdiff_u16(aout_a,aout_b,(size_t)M*H*D);
      const double rl=rel_l2(aout_a,aout_b,(size_t)M*H*D);
      // warm + alternating median of 5 x 20 dispatches
      std::vector<double> ta,tb;
      time_one(p_old,p_mold,ba,&ao,sizeof ao,(int)gxOld,(int)splitsOld,128,(int)(H*4),(int)M,32,10,merge);
      time_one(p_new,p_mnew,bb,&an,sizeof an,(int)splitsNew,(int)gxNew,tptNew,(int)(H*4),(int)M,32,10,merge);
      for(int r=0;r<5;r++){
        ta.push_back(time_one(p_old,p_mold,ba,&ao,sizeof ao,(int)gxOld,(int)splitsOld,128,(int)(H*4),(int)M,32,20,merge));
        tb.push_back(time_one(p_new,p_mnew,bb,&an,sizeof an,(int)splitsNew,(int)gxNew,tptNew,(int)(H*4),(int)M,32,20,merge));
      }
      printf("%-7s M=%ld old=%.4f new=%.4f ms ratio=%.3fx bitdiff=%ld/%ld rel_l2=%.3e\n",
             nm, M, med(ta), med(tb), med(ta)/med(tb), bd, (long)M*H*D, rl);
    }
  }
  return 0; } }
