cd /home/claude/work/tj; . ../venv/bin/activate; export QMBL_DATA=$PWD/data OMP_NUM_THREADS=4 NT=4 MEM=5 DUR=/mnt/project-files/hubbard-strips/tj616b PIN=3:1,11:1 NPIN=6
nohup setsid python -u cyl.py run tJ/rectangular-6x16_96_PO_h8_J0.35 tj616 colfold 300:9n,500:5n,500:12,500:4n,800:4n,800:6,1200:3n,1200:6,1800:3n,1800:6 >> tj616b.log 2>&1 < /dev/null &
