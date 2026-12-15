grid={f'H{n}':float(n) for n in (15,20,25,40,50,75)}
weights={'P1':0.,'H01':.1,'H03':.3,'H05':.5,'P12':1.,'H2':2.,'H3':3.,'H10':10.,'H30':30.,'H100':100.,**grid,'B0':float('inf')}
extra={'E04':'VA-Rank','C05':'IC + Pairwise','C04':'Huber + Pairwise','L07':'IC Loss','mix03':'L1 + 0.3 L2'}
losses=sorted(weights,key=weights.get)+list(extra)+['VAL','ridge64']
