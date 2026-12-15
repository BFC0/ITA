from portfolio import *
losses='B0 E04 C05 C04 L07 mix03 P1 P12'.split()
if __name__=='__main__':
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
