T=t7,t6,t8,t12
go(){ cat $2 G/t*.c.npy > /dev/null; python3 -u tr6.py P $T 3 3000 4 G/6$1.pt G/base.pt 2e-3 $3 > G/6$1.log 2>&1; }
go A "$(ls G/d_*.npy | grep -E '151041|151729|152443|153216|1647|1652|1657|1703')" B
go B "$(ls G/d_*.npy | grep -E '144224|144957|145652|150417|154006|154617|155240|164141')" A
python3 d1.py new > G/d1new.log 2>&1
python3 d2.py G/6A.pt,G/6B.pt 7 > G/d2.log 2>&1
python3 d1.py old > G/d1old.log 2>&1
