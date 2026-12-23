import hashlib, inspect, sys, importlib.metadata as m
if len(sys.argv)>1: import policyengine_us
from policyengine_core.simulations import Simulation
import policyengine_core.simulations.simulation as s
f=Simulation._calculate
src=inspect.getsource(f)
print(m.version('policyengine-core'), 'us imported' if len(sys.argv)>1 else 'core only', hashlib.sha256(src.encode()).hexdigest(), len(src.splitlines()), src.splitlines()[0].strip())
n=0
while hasattr(f,'__wrapped__'): print('  wrapper from', f.__module__, f.__code__.co_filename.split('site-packages/')[-1], f.__code__.co_firstlineno); f=f.__wrapped__; n+=1
print('  wrappers',n,'innermost', f.__module__, f.__code__.co_firstlineno)
