"""Match Triton binary ranges to driver calls and enclosing model NVTX ranges."""
import os,sqlite3
from pathlib import Path

for name in ['qwen','binary','ops']:
    file = Path(os.environ['KF_WORK'])/(name+'.sqlite')
    if not file.is_file(): raise FileNotFoundError(file)
    db = sqlite3.connect(file)
    gpu = db.execute("select count(*) from sqlite_master where name='CUPTI_ACTIVITY_KIND_KERNEL'").fetchone()[0]
    print(name,'GPU kernel table present',bool(gpu))
    for row in db.execute("""
      select n.text,s.value,count(*),round(avg(r.end-r.start)/1000,3)
      from NVTX_EVENTS n join CUPTI_ACTIVITY_KIND_RUNTIME r
      on r.start>=n.start and r.end<=n.end and n.globalTid=r.globalTid
      join StringIds s on r.nameId=s.id
      where s.value like '%LaunchKernel%' and n.text not like 'binary/%'
      group by n.text,s.value order by n.start
    """):
        print('range, API, count, mean API us',*row)
    if name=='binary':
        counts = {}
        for mode,binary,num in db.execute("""
          select n.text,b.text,count(*) from NVTX_EVENTS n join NVTX_EVENTS b
          on b.start>=n.start and b.end<=n.end and n.globalTid=b.globalTid
          join CUPTI_ACTIVITY_KIND_RUNTIME r on r.start>=b.start and r.end<=b.end and r.globalTid=b.globalTid
          join StringIds s on r.nameId=s.id where s.value='cuLaunchKernel'
          and b.text like 'binary/%' and n.text in ('stock','FlagGems','KF','KF-round')
          and r.returnValue=0 group by n.text,b.text
        """):
            print('successful launches',mode,binary,num)
            counts[mode]=num
        assert counts=={'FlagGems':48,'KF':48,'KF-round':48},counts
