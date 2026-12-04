"""DeepGEMM NT calls backed by an independently built gfx936 HIP library."""
import ctypes
import hashlib
from pathlib import Path

import torch


class NativeGemm:
    def __init__(self, library, sha256):
        path = Path(library).resolve(strict=True)
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if self.sha256 != sha256:
            raise ValueError("gfx936 library hash differs from the build receipt")
        self.package = ctypes.CDLL(str(path))
        pointer, integer = ctypes.c_void_p, ctypes.c_int
        self.launch = self.package.dg936_dense_nt
        self.launch.argtypes = [pointer] * 5 + [integer] * 10 + [pointer]
        self.launch.restype = integer
        self.quant = self.package.dg936_quantize_bf16
        self.quant.argtypes = [pointer] * 3 + [integer] * 3 + [pointer]
        self.quant.restype = integer
        inode = path.stat().st_ino
        for function in (self.launch, self.quant):
            address = ctypes.cast(function, pointer).value
            entries = (line.split(maxsplit=5) for line in Path("/proc/self/maps").read_text().splitlines())
            if not any(len(e)==6 and e[5]==str(path) and int(e[4])==inode and
                       int(e[0].split("-")[0],16)<=address<int(e[0].split("-")[1],16)
                       for e in entries):
                raise RuntimeError("native launcher is not mapped from the verified library")

    def bf16_gemm_nt(self, a, b, d, c=None, *, rounded_fp32=False, variant=1):
        if c is not None:
            raise ValueError("the gfx936 projection scope has no bias or accumulation input")
        kind = 2 if rounded_fp32 else 1 if d.dtype==torch.float32 else 0
        self._call(a,b,d,None,None,False,kind,0,variant)
        return d

    def int8_gemm_nt(self, a, b, d, *, order=0, variant=1):
        x, sa = a
        w, sb = b
        kind = 3 if d.dtype == torch.int32 else 1 if d.dtype == torch.float32 else 0
        self._call(x,w,d,sa,sb,True,kind,order,variant)
        return d

    def _call(self,x,w,d,sa,sb,integer,kind,order,variant):
        dtype = torch.int8 if integer else torch.bfloat16
        expected = (torch.bfloat16,torch.float32,torch.float32,torch.int32)[kind]
        device = x.device
        if (x.ndim!=2 or w.ndim!=2 or d.ndim!=2 or x.dtype!=dtype or w.dtype!=dtype
            or x.shape[-1]!=w.shape[-1] or d.shape!=(x.shape[0],w.shape[0])
            or d.dtype!=expected or x.stride(-1)!=1 or w.stride(-1)!=1 or d.stride(-1)!=1
            or not x.is_cuda or w.device!=device or d.device!=device):
            raise ValueError("unsupported gfx936 NT GEMM layout or dtype")
        if integer and kind!=3:
            for scale, count in ((sa,x.shape[0]),(sb,w.shape[0])):
                if (scale is None or scale.dtype!=torch.float32 or scale.device!=device
                    or scale.numel()!=count or not scale.is_contiguous()):
                    raise ValueError("W8A8 requires contiguous FP32 row/channel scales")
        if not d.numel():
            return
        stream = torch.cuda.current_stream(device)
        with torch.cuda.device(device):
            error=self.launch(x.data_ptr(),w.data_ptr(),sa.data_ptr() if sa is not None else None,
                sb.data_ptr() if sb is not None else None,d.data_ptr(),x.shape[0],w.shape[0],x.shape[1],
                x.stride(0),w.stride(0),d.stride(0),integer,kind,order,variant,stream.cuda_stream)
        if error:
            raise RuntimeError(f"gfx936 NT launcher returned HIP status {error}")

    def quantize_int8(self, x):
        if x.dtype!=torch.bfloat16 or not x.is_cuda or x.ndim!=2 or x.stride(-1)!=1:
            raise ValueError("gfx936 quantizer requires BF16 rows with unit inner stride")
        q=torch.empty(x.shape,device=x.device,dtype=torch.int8)
        scale=torch.empty((x.shape[0],1),device=x.device,dtype=torch.float32)
        if x.numel():
            with torch.cuda.device(x.device):
                stream=torch.cuda.current_stream(x.device)
                error=self.quant(x.data_ptr(),q.data_ptr(),scale.data_ptr(),x.shape[0],x.shape[1],
                                 x.stride(0),stream.cuda_stream)
            if error:
                raise RuntimeError(f"gfx936 row quantizer returned HIP status {error}")
        return q,scale


class ReplicatedLinear(torch.nn.Module):
    """Dense DeepInfer-style BF16 or W8A8 projection with an immutable weight."""

    def __init__(self, engine, weight, scale=None, *, transpose_weight=False,
                 dtype=torch.bfloat16, rounded_fp32=False, variant=1, order=0,
                 quantizer=None):
        super().__init__()
        self.engine=engine
        self.weight=(weight.mT if transpose_weight else weight).contiguous()
        self.scale=scale.reshape(-1).contiguous() if scale is not None else None
        self.dtype=dtype
        self.rounded_fp32=rounded_fp32
        self.variant=variant
        self.order=order
        self.quantizer=engine.quantize_int8 if quantizer is None else quantizer

    def forward(self,x):
        base=x[0] if isinstance(x,tuple) else x
        flat=base.reshape(-1,base.shape[-1])
        out=torch.empty((flat.shape[0],self.weight.shape[0]),device=flat.device,dtype=self.dtype)
        if self.weight.dtype==torch.int8:
            q,scale=x if isinstance(x,tuple) else self.quantizer(flat)
            self.engine.int8_gemm_nt((q.reshape(flat.shape),scale),(self.weight,self.scale),out,
                                     order=self.order,variant=self.variant)
        else:
            self.engine.bf16_gemm_nt(flat,self.weight,out,rounded_fp32=self.rounded_fp32,
                                     variant=self.variant)
        return out.view(*base.shape[:-1],out.shape[-1])
