from portfolio import *
import subprocess
tasks=['B0','rank','L01','L02','L04','L07','L09','L08','L03','L05','L06','L10','L11','L12']+[f'{g}0{i}' for g in 'EC' for i in range(1,6)]+['ridge64']
def ready(loss,s):
    return all((ART/f'{y}-{s}-{loss}.json').exists() for y in years)
def call(script,*args):
    subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve().with_name(script)),*args],cwd=OUT,check=True)
if __name__=='__main__':
    mode=sys.argv[1]
    pending=list(tasks)
    while pending:
        for loss in pending.copy():
            if not ready(loss,4):continue
            print(time.ctime(),mode,loss,flush=True)
            if mode=='search':
                for method in ['B','raw']:call('search.py',loss,method)
                for s in [0,4]:
                    for stage in ['continuous','reset']:compare(loss,s,stage,tuned=True)
            else:
                for s in [0,4]:
                    for stage in ['continuous','reset']:compare(loss,s,stage)
                call('report.py')
                for s in [0,4]:
                    for stage in ['continuous','reset']:
                        for sl in [.5,2,3,5]:compare(loss,s,stage,sl)
                        for size in [5,10,30,50,100,200,500]:compare(loss,s,stage,1,size,.001)
            pending.remove(loss)
        if pending:time.sleep(20)
    print('DONE',mode)

