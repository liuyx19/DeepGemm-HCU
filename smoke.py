"""Validate lane mapping, strides, native quantization, and both epilogues."""
import argparse
import json
from pathlib import Path

import torch
from api import NativeGemm


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--lib",required=True)
    parser.add_argument("--sha",required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--check-lightop", action="store_true")
    args=parser.parse_args()
    torch.cuda.set_device(args.device)
    arch=torch.cuda.get_device_properties(args.device).gcnArchName
    assert arch.startswith("gfx936")
    rng=torch.Generator().manual_seed(9362026)
    native=NativeGemm(args.lib,args.sha)
    rows=[]
    for m,n,k in [(1,121,136),(17,77,40),(32,128,128),(33,145,264)]:
        xa=torch.randint(-128,128,(m,k),dtype=torch.int8,generator=rng)
        wb=torch.randint(-128,128,(n,k),dtype=torch.int8,generator=rng)
        ref=(xa.to(torch.int64)@wb.to(torch.int64).T).int()
        sa,sb=(torch.rand(size,generator=rng)*0.02+0.001 for size in (m,n))
        q,w=xa.cuda(),wb.cuda()
        for variant in ((0,1,2,3) if m==1 else (0,1,2)):
            dest=torch.empty((m,n+7),dtype=torch.int32,device=q.device)[:,:n]
            native.int8_gemm_nt((q,None),(w,None),dest,variant=variant)
            int_ok=bool(torch.equal(dest.cpu(),ref))
            scales=(sa.cuda(),sb.cuda())
            res=torch.empty_like(dest,dtype=torch.bfloat16)
            native.int8_gemm_nt((q,scales[0]),(w,scales[1]),res,variant=variant)
            scaled=(ref.float()*sa[:,None]*sb[None,:]).bfloat16()
            w8_ok=bool(torch.equal(res.cpu(),scaled))
            rows.append(dict(kind="integer",shape=[m,n,k],variant=variant,accumulator=int_ok,scaled=w8_ok))
            print(rows[-1],flush=True)
    for m,n,k in [(3,9,36),(33,139,260),(64,64,128)]:
        a=torch.randint(-20,21,(m,k),generator=rng).bfloat16()/8
        b=torch.randint(-20,21,(n,k),generator=rng).bfloat16()/8
        a,b=a.cuda(),b.cuda()
        ref=(a.cpu().float()@b.cpu().float().T)
        for variant in (0,1,2):
            dest=torch.empty((m,n+3),dtype=torch.float32,device=a.device)[:,:n]
            native.bf16_gemm_nt(a,b,dest,variant=variant)
            fp32=bool(torch.equal(dest.cpu(),ref))
            native.bf16_gemm_nt(a,b,dest,rounded_fp32=True,variant=variant)
            rounded=bool(torch.equal(dest.cpu(),ref.bfloat16().float()))
            rows.append(dict(kind="bf16",shape=[m,n,k],variant=variant,accumulator=fp32,scaled=rounded))
            print(rows[-1],flush=True)
    quant=[]
    if args.check_lightop:
        from lightop.quant import per_token_quant_int8
        for k in (1280,2304,5120,6144,15360):
            a=torch.randn((8,k),generator=rng).bfloat16().cuda()
            qa,sa=per_token_quant_int8(a)
            qb,sb=native.quantize_int8(a)
            quant.append(dict(k=k,q_exact=bool(torch.equal(qa,qb)),scales_exact=bool(torch.equal(sa,sb))))
    out=dict(status="complete",lib=args.lib,sha=args.sha,arch=arch,
             passed=all(r["accumulator"] and r["scaled"] for r in rows),cases=rows,quant=quant)
    Path("result.json").write_text(json.dumps(out,indent=2))
    assert out["passed"]


if __name__=="__main__":
    with torch.inference_mode():
        main()
