grid=dict(H01=.1,H03=.3,H05=.5,H2=2.,H3=3.,H10=10.,H30=30.,H100=100.)
weights={'P1':0.,**grid,'P12':1.,'B0':float('inf')}
losses=sorted(weights,key=weights.get)
