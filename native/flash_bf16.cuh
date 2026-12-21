// SPDX-License-Identifier: MIT
#pragma once
// Causal BF16 attention. A warp owns 16 rows, visiting only visible tiles.
// See the PTX ISA m16n8k16 fragment layout: each group of four lanes
// holds two rows eight apart, with a pair of adjacent columns per lane.
namespace {
namespace tile {
using B = __nv_bfloat16;
using U = unsigned;
struct Frag { U x[4]; };
struct Score { float x[2][4]; };

__device__ __forceinline__ U pack(float x, float y) {
    U out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(y), "f"(x));
    return out;
}

__device__ __forceinline__ U transpose(U x) {
    U y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ void mma(float* c, Frag a, U b0, U b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b0), "r"(b1));
}

// Tail loads reuse the last valid row. Masks below exclude all padded lanes.
template<int D>
__device__ __forceinline__ U load(const B* x, int t, int length, int col) {
    return *reinterpret_cast<const U*>(x + min(t,length-1)*D + col);
}

template<int D>
__device__ __forceinline__ void read_tile(Frag* a, const B* x, int r, int t, int col) {
    #pragma unroll
    for (int i=0; i<D/16; ++i) {
        #pragma unroll
        for (int j=0; j<4; ++j)
            a[i].x[j] = load<D>(x,r+(j%2)*8,t,col+16*i+(j/2)*8);
    }
}

template<int D>
__device__ __forceinline__ Score dot(const Frag* a, const B* b, int r, int t, int col) {
    Score s{};
    #pragma unroll
    for (int i=0; i<D/16; ++i) {
        #pragma unroll
        for (int j=0; j<2; ++j) {
            U lo = load<D>(b,r+j*8,t,col+16*i);
            U hi = load<D>(b,r+j*8,t,col+16*i+8);
            mma(s.x[j],a[i],lo,hi);
        }
    }
    return s;
}

// Multiply a 16x16 tile by a row-major 16xD operand, transposing the
// operand in registers for MMA. Accumulators stay FP32 across tiles.
template<int D>
__device__ __forceinline__ void product(float acc[][4], const Score& s,
                                         const B* b, int r, int t, int col) {
    Frag a;
    #pragma unroll
    for (int j=0; j<4; ++j)
        a.x[j] = pack(s.x[j/2][j%2*2],s.x[j/2][j%2*2+1]);
    #pragma unroll
    for (int j=0; j<D/8; ++j) {
        U lo = transpose(load<D>(b,r,t,col+j*8));
        U hi = transpose(load<D>(b,r+8,t,col+j*8));
        mma(acc[j],a,lo,hi);
    }
}

template<int D>
__device__ __forceinline__ void store_tile(float* dst, float acc[][4], int r, int t, int col) {
    #pragma unroll
    for (int i=0; i<2; ++i) if (r+8*i<t) {
        #pragma unroll
        for (int j=0; j<D/8; ++j)
            *reinterpret_cast<float2*>(dst+(r+8*i)*D+col+8*j) =
                make_float2(acc[j][2*i],acc[j][2*i+1]);
    }
}

template<bool Max>
__device__ __forceinline__ float reduce4(float x) {
    #pragma unroll
    for (int i=1; i<=2; i*=2) {
        float y=__shfl_xor_sync(0xffffffff,x,i);
        x=Max ? fmaxf(x,y) : x+y;
    }
    return x;
}

struct Data {
    const B *q, *k, *v;
    float *out, *lse, *delta, *dq, *dk, *dv;
    B* dy;
    int t, group, heads;
    const int* doc_ids;
    int heads_per_batch;
};

// The head index is flattened over batch. GQA shares packed K and V
// between query heads. The existing layout backward folds dK and dV.
template<int D>
__global__ void forward(Data a) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x)/32*16;
    int head = blockIdx.y, t = a.t, r = threadIdx.x%32/4, col = threadIdx.x%4*2;
    if (row>=t) return;
    int off = head*t, kv = head/a.group*t*D;
    const int* doc = a.doc_ids ? a.doc_ids + (head/a.heads_per_batch)*t : nullptr;
    Frag q[D/16];
    read_tile<D>(q,a.q+off*D,row+r,t,col);
    float acc[D/8][4]{}, hi[2]={-FLT_MAX,-FLT_MAX}, z[2]{};
    constexpr float scale = 1.4426950408889634f * (D==64 ? 0.125f : 0.08838834764831845f);
    for (int start=0; start<=row; start+=16) {
        if (doc && doc[min(start+15,t-1)] < doc[row]) continue;
        Score s=dot<D>(q,a.k+kv,start+r,t,col);
        #pragma unroll
        for (int i=0; i<2; ++i) {
            int query = row+r+i*8;
            float top=hi[i];
            #pragma unroll
            for (int j=0; j<4; ++j) {
                float& v=s.x[j/2][2*i+j%2];
                int key=start+col+j/2*8+j%2;
                bool visible = key<=query && key<t && (!doc || doc[key]==doc[min(query,t-1)]);
                v = visible ? v*scale : -FLT_MAX;
                top=fmaxf(top,v);
            }
            top=reduce4<true>(top);
            float rescale=exp2f(hi[i]-top), sum=0;
            hi[i]=top;
            #pragma unroll
            for (int j=0; j<4; ++j) {
                float& v=s.x[j/2][2*i+j%2];
                v=exp2f(v-top);
                sum+=v;
            }
            z[i]=z[i]*rescale+reduce4<false>(sum);
            #pragma unroll
            for (int j=0; j<D/8; ++j) {
                acc[j][2*i]*=rescale;
                acc[j][2*i+1]*=rescale;
            }
        }
        product<D>(acc,s,a.v+kv,start+r,t,col);
    }
    #pragma unroll
    for (int i=0; i<2; ++i) {
        if (!col && row+r+i*8<t) a.lse[off+row+r+i*8]=hi[i]+log2f(z[i]);
        float inv=1.f/z[i];
        #pragma unroll
        for (int j=0; j<D/8; ++j) {
            acc[j][2*i]*=inv;
            acc[j][2*i+1]*=inv;
        }
    }
    store_tile<D>(a.out+off*D,acc,row+r,t,col);
}

// One reduction per query, reused in both reverse sweeps.
template<int D>
__global__ void prepare(Data a, const float* dy) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (i>=a.heads*a.t) return;
    float x=0;
    #pragma unroll
    for (int j=0;j<D;j+=32) {
        int p=i*D+j+lane;
        a.dy[p]=__float2bfloat16(dy[p]);
        x+=dy[p]*a.out[p];
    }
    for (int j=16;j;j>>=1) x+=__shfl_xor_sync(0xffffffff,x,j);
    if (!lane) a.delta[i]=x;
}

// dQ visits preceding key tiles. dK and dV visit subsequent queries,
// using K Q^T and V dO^T so each warp writes its own rows without atomics.
// Split dV off at width 128 to limit register pressure on Ampere.
enum Sweep { Q, KV, K, V };
template<int D, Sweep S>
__global__ void backward(Data a) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32*16;
    int head=blockIdx.y, t=a.t, r=threadIdx.x%32/4, col=threadIdx.x%4*2;
    if (row>=t) return;
    int off=head*t, kv=head/a.group*t*D;
    const int* doc = a.doc_ids ? a.doc_ids + (head/a.heads_per_batch)*t : nullptr;
    [[maybe_unused]] Frag x[D/16], y[D/16];
    read_tile<D>(x,S==Q ? a.q+off*D : a.k+kv,row+r,t,col);
    if constexpr (S!=V) read_tile<D>(y,S==Q ? a.dy+off*D : a.v+kv,row+r,t,col);
    [[maybe_unused]] float grad[D/8][4]{}, dv[D/8][4]{};
    constexpr float scale = D==64 ? 0.125f : 0.08838834764831845f;
    for (int start=S==Q ? 0 : row; start<(S==Q ? row+1 : t); start+=16) {
        if constexpr (S==Q) {
            if (doc && doc[min(start+15,t-1)] < doc[row]) continue;
        } else {
            if (doc && doc[start] > doc[min(row+15,t-1)]) break;
        }
        Score prob=dot<D>(x,S==Q ? a.k+kv : a.q+off*D,start+r,t,col);
        [[maybe_unused]] Score ds;
        if constexpr (S!=V) ds=dot<D>(y,S==Q ? a.v+kv : a.dy+off*D,start+r,t,col);
        #pragma unroll
        for (int i=0; i<2; ++i) {
            #pragma unroll
            for (int j=0; j<4; ++j) {
                int u=row+r+i*8, w=start+col+j/2*8+j%2;
                int query=S==Q ? u : w, key=S==Q ? w : u;
                int idx=off+min(query,t-1);
                float& p=prob.x[j/2][2*i+j%2];
                bool visible = query<t && key<=query && (!doc || doc[min(key,t-1)]==doc[min(query,t-1)]);
                p = visible ? exp2f(p*(scale*1.4426950408889634f)-a.lse[idx]) : 0.f;
                if constexpr (S!=V) {
                    float& g=ds.x[j/2][2*i+j%2];
                    g=p*(g-a.delta[idx])*scale;
                }
            }
        }
        if constexpr (S!=V) product<D>(grad,ds,S==Q ? a.k+kv : a.q+off*D,start+r,t,col);
        if constexpr (S==KV || S==V) product<D>(dv,prob,a.dy+off*D,start+r,t,col);
    }
    if constexpr (S!=V) store_tile<D>((S==Q ? a.dq : a.dk)+off*D,grad,row+r,t,col);
    if constexpr (S==KV || S==V) store_tile<D>(a.dv+off*D,dv,row+r,t,col);
}

template<int D>
void run(Data a, cudaStream_t stream, const float* dy=nullptr) {
    dim3 grid((a.t+63)/64,a.heads);
    if (!dy) {
        forward<D><<<grid,128,0,stream>>>(a);
        return;
    }
    prepare<D><<<blocks(a.heads*a.t*32),256,0,stream>>>(a,dy);
    backward<D,Q><<<grid,128,0,stream>>>(a);
    if constexpr (D==64) backward<D,KV><<<grid,128,0,stream>>>(a);
    else {
        backward<D,K><<<grid,128,0,stream>>>(a);
        backward<D,V><<<grid,128,0,stream>>>(a);
    }
}
} // namespace tile
} // namespace
