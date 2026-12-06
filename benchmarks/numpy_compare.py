import time, statistics
import numpy as np
n=256;i=np.arange(n*n,dtype=np.int64)
a=((i*17)%101-50).astype(np.float32).reshape(n,n)/50
b=((i*31)%97-48).astype(np.float32).reshape(n,n)/48
for _ in range(5): a@b
samples=[]
for _ in range(25):
 t=time.perf_counter();c=a@b;samples.append((time.perf_counter()-t)*1e3)
print(f"NumPy {np.__version__} 256x256 median ms={statistics.median(samples):.4f} checksum={c[0,0]:.6f}; same deterministic inputs")
