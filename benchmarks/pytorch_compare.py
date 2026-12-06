import time
try:
 import torch
except ImportError:
 print("PyTorch not installed; comparison skipped")
 raise SystemExit(0)
n=256
a=torch.randn(n,n); b=torch.randn(n,n)
for _ in range(3): torch.mm(a,b)
t0=time.perf_counter(); c=torch.mm(a,b); torch.cuda.synchronize() if c.is_cuda else None
print(f"PyTorch CPU matmul {n}x{n}: {(time.perf_counter()-t0)*1000:.3f} ms; checksum={c[0,0].item():.6f}; device={c.device}")
