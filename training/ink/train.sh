# The runs behind readers/ink-paris4.pt. Arm P learns from the organisers' ink pictures alone.
T=t7,t6,t8,t12
# The first run used tr.py, an earlier form of tr2.py (500 steps from nothing): python3 tr.py P $T 0 500 4 G/pilot.pt
python3 -u tr2.py P $T 1 2000 4 G/base.pt G/pilot.pt 3e-3
python3 -u tr4.py P $T,h5,h4,h3,e14,e15,e10 3 3000 4 G/4A.pt G/base.pt 2e-3 > G/4A.log
python3 -u tr4.py P $T,h13,e2,e14,e15,e10 3 3000 4 G/4B.pt G/base.pt 2e-3 > G/4B.log
python3 -u tr4.py P $T,h13,e2,h5,h4,h3 3 3000 4 G/4C.pt G/base.pt 2e-3 > G/4C.log
