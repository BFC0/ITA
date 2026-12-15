from portfolio import *
from grid import losses
if __name__=='__main__':
    if len(sys.argv)>1:losses=losses[int(sys.argv[1])::3]
    todo=[(k,s) for s in (0,4) for k in losses]
    while todo:
        for k,s in todo.copy():
            if not all((ART/f'{y}-{s}-{k}.json').exists() for y in years):continue
            for sl in ([1,.5,3] if not s else [1]):
                compare(k,s,sl=sl)
            if not s:
                for size in [10,50,100]:compare(k,s,size=size,impact=.001)
            todo.remove((k,s))
        if todo:time.sleep(10)
