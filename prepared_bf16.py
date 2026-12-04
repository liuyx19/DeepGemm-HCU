"""Shape-specialized BF16 prefill projection for the gfx936 DeepGEMM port."""
import torch
import triton
import triton.language as tl


@triton.jit
def _projection(x, weight, out, N: tl.constexpr, K: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                GROUP: tl.constexpr, TRANSPOSED: tl.constexpr):
    tile = tl.program_id(0)
    ntiles = N // BN
    if TRANSPOSED:
        region = tile // 16
        pos = tile % 16
        mt = region // (ntiles // 4) * 4 + (pos // 2) % 4
        nt = region % (ntiles // 4) * 4 + (pos // 8) * 2 + pos % 2
        row = mt * BM + tl.arange(0, BM)
        col = nt * BN + tl.arange(0, BN)
    else:
        row = (tile // (ntiles * GROUP) * GROUP + tile % GROUP) * BM + tl.arange(0, BM)
        col = (tile // GROUP % ntiles) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    xp = x + row[:, None] * K + k[None, :]
    if TRANSPOSED:
        wp = weight + k[:, None] * N + col[None, :]
    else:
        wp = weight + col[:, None] * K + k[None, :]
    accum = tl.full((BM, BN), 0, tl.float32)
    for _ in range(K // BK):
        a = tl.load(xp)
        w = tl.load(wp)
        if TRANSPOSED:
            accum = tl.dot(a, w, accum)
            wp += BK * N
        else:
            accum = tl.dot(a, tl.trans(w), accum)
            wp += BK
        xp += BK
    tl.store(out + row[:, None] * N + col[None, :], accum.to(tl.bfloat16))


@triton.jit
def paired(a,b,c,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,ALONG_N:tl.constexpr):
    tile=tl.program_id(0)
    if ALONG_N:
        stepm:tl.constexpr=BM
        stepn:tl.constexpr=2*BN
    else:
        stepm:tl.constexpr=2*BM
        stepn:tl.constexpr=BN
    nt:tl.constexpr=7168//stepn
    region=tile//16
    pos=tile%16
    mr=(region//(nt//4)*4+(pos//2)%4)*stepm+tl.arange(0,BM)
    nc=(region%(nt//4)*4+(pos//8)*2+pos%2)*stepn+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    px=a+mr[:,None]*16384+kk[None,:]
    pw=b+kk[:,None]*7168+nc[None,:]
    c0=tl.full((BM,BN),0,tl.float32)
    c1=tl.full((BM,BN),0,tl.float32)
    for _ in range(16384//BK):
        x=tl.load(px)
        w=tl.load(pw)
        c0=tl.dot(x,w,c0)
        if ALONG_N:
            other=tl.load(pw+BN)
            c1=tl.dot(x,other,c1)
        else:
            other=tl.load(px+BM*16384)
            c1=tl.dot(other,w,c1)
        px+=BK
        pw+=BK*7168
    dest=c+mr[:,None]*7168+nc[None,:]
    tl.store(dest,c0.to(tl.bfloat16))
    if ALONG_N:
        tl.store(dest+BN,c1.to(tl.bfloat16))
    else:
        tl.store(dest+BM*7168,c1.to(tl.bfloat16))




def _paired_binary(compiled):
    from hashlib import sha256
    from pathlib import Path
    from triton.compiler.compiler import CompiledKernel

    root = Path(__file__).resolve().parent
    binary = root / "paired_bf16_gfx936.hsaco"
    digest = sha256(binary.read_bytes()).hexdigest()
    if digest != "a0752730f6a4e16c054ba7031f743ea198ad74de325353540be48c435d40556a" or compiled.name != "paired":
        raise RuntimeError("Unexpected gfx936 paired BF16 code object")
    if compiled.metadata.num_warps != 8 or compiled.metadata.shared != 32768:
        raise RuntimeError("Incompatible launch configuration for paired BF16")
    files = dict(compiled.metadata_group)
    for suffix in (".hsaco", ".amdgcn"):
        matches = [key for key in files if key.endswith(suffix)]
        if len(matches) != 1:
            raise RuntimeError("Unexpected Triton artifact layout for paired BF16")
        files[matches[0]] = str(binary.with_suffix(suffix))
    bound = CompiledKernel(compiled.src, files, digest)
    if sha256(bound.kernel).hexdigest() != digest:
        raise RuntimeError("Selected machine code differs from the paired BF16 artifact")
    return bound


def vector_permutation():
    inverse = [-1] * 1024
    for t in range(512):
        base = (((t << 9) & 0x3800) | ((t & 3) << 4)) ^ (
            ((-((t >> 6) & 1)) & 0x90) | ((t << 1) & 0x340))
        for half in range(2):
            physical = base + 1024 * half
            physical ^= ((physical >> 11) & 1) << 6
            assert physical % 16 == 0 and inverse[physical // 16] == -1
            inverse[physical // 16] = t + 512 * half
    assert sorted(inverse) == list(range(1024))
    return inverse


def pack_fixed_b(weight_kn, group=28, out=None):
    import torch
    assert tuple(weight_kn.shape) == (16384, 7168)
    view = weight_kn.view(512, 32, 28, 32, 8)
    assert group in (1,2,4,28)
    shape=(28//group,512,group,1024,8)
    packed=weight_kn.new_empty(shape) if out is None else out.view(shape)
    index = torch.tensor(vector_permutation(), device=weight_kn.device)
    for first in range(0, 512, 8):
        vectors = view[first:first+8].transpose(1, 2).reshape(8, 28, 1024, 8)
        target=packed[:,first:first+8]
        if group==28:
            torch.index_select(vectors, 2, index, out=target.view(8,28,1024,8))
        else:
            ordered=torch.index_select(vectors,2,index).view(8,28//group,group,1024,8)
            target.copy_(ordered.transpose(0,1))
    return packed


class PreparedBF16NT:
    """Opt-in fixed-weight callable. Construct on the consumer stream before reuse."""

    @torch.inference_mode()
    def __init__(self, weight):
        if weight.ndim != 2 or not weight.is_cuda or weight.dtype != torch.bfloat16:
            raise ValueError("Expected a two-dimensional BF16 gfx936 weight")
        self.device = weight.device
        self.n, self.k = weight.shape
        configs = {(7168, 16384): (4096, 128, 256, 64, 4, 8, True),
                   (128, 512): (16384, 128, 128, 64, 1, 4, False)}
        if (self.n, self.k) not in configs:
            raise ValueError("Weight shape is outside the verified gfx936 prefill cases")
        self.m, bm, bn, bk, group, self.waves, transpose = configs[self.n, self.k]
        with torch.cuda.device(self.device):
            if not torch.cuda.get_device_properties(self.device).gcnArchName.startswith("gfx936"):
                raise ValueError("This backend requires gfx936")
            self.weight = pack_fixed_b(weight.T,group=28).view(self.k,self.n) if transpose else weight.contiguous()
        if self.weight.data_ptr() % 16:
            raise ValueError("Prepared weight must be aligned to 16 bytes")
        self.constants = (self.n, self.k, bm, bn, bk, group, transpose)
        self.grid = (self.m // bm * (self.n // bn), 1, 1)
        self.kernel = _projection
        if transpose:
            self.kernel = paired
            self.constants = (128, 256, 32, False)
            self.grid = (160, 1, 1)
        self.runner = None

    @torch.inference_mode()
    def __call__(self, x, out=None):
        if (x.shape != (self.m, self.k) or x.device != self.device
                or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16):
            raise ValueError("Input shape, layout or dtype differs from prepared projection")
        if out is None:
            out = x.new_empty((self.m, self.n))
        elif (out.shape != (self.m, self.n) or out.device != self.device
              or out.dtype != torch.bfloat16 or not out.is_contiguous() or out.data_ptr() % 16
              or torch._C._overlaps(out, x) or torch._C._overlaps(out, self.weight)):
            raise ValueError("Invalid output buffer")
        with torch.cuda.device(self.device):
            if self.runner is None:
                compiled = self.kernel.warmup(x, self.weight, out, *self.constants,
                                              grid=self.grid, num_warps=self.waves, num_stages=1)
                if self.kernel is paired:
                    compiled = _paired_binary(compiled)
                self.runner = compiled[self.grid]
            self.runner(x, self.weight, out, *self.constants,
                        stream=torch.cuda.current_stream(self.device).cuda_stream)
        return out
