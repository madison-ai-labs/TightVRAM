from kvsweep import *
K=1024
cfg("b27-f16-16k-QT", "b27", 16*K, "f16", quality="tools")
cfg("b27-q4_0-64k-Q", "b27", 64*K, "q4_0", quality="tools")
b=ladder("mtp", "mtp", "q4_0", [32*K, 40*K, 48*K], "tools")
cfg("mtp-q8_0-28k", "mtp", 28*K, "q8_0")
print("FERTIG2", flush=True)
