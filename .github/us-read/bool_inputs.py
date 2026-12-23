"""Which boolean input forms each core accepts. policyengine_core only, one toy variable."""
import importlib.metadata as md, warnings
import numpy as np, pandas as pd
from policyengine_core.entities import build_entity
from policyengine_core.taxbenefitsystems import TaxBenefitSystem
from policyengine_core.variables import Variable
from policyengine_core.simulations import SimulationBuilder
warnings.simplefilter("ignore")
Person=build_entity(key="person",plural="people",label="p",is_person=True)
Home=build_entity(key="household",plural="households",label="h",roles=[{"key":"member","plural":"members","label":"m"}])
class flag(Variable):
    value_type=bool; entity=Person; definition_period="year"; label="f"
class amount(Variable):
    value_type=int; entity=Person; definition_period="month"; label="a"
from policyengine_core import holders
amount.set_input=holders.set_input_divide_by_period
class level(Variable):
    value_type=float; entity=Person; definition_period="month"; label="l"
level.set_input=holders.set_input_divide_by_period
system=TaxBenefitSystem([Person,Home]); system.add_variables(flag,amount,level)
print(md.version("policyengine-core"))
def sim(): return SimulationBuilder().build_default_simulation(system,count=3)
forms={"bool":np.array([True,False,True]),"int8":np.array([1,0,1],dtype="int8"),"int64":np.array([1,0,1]),"float 0/1":np.array([1.0,0.0,1.0]),"object of bool":np.array([True,False,True],dtype=object),"object of int":np.array([1,0,1],dtype=object),"pandas boolean":pd.array([True,False,True],dtype="boolean"),"Series boolean":pd.Series([True,False,True],dtype="boolean"),"text True/False":np.array(["True","False","True"]),"float 2.0":np.array([2.0,0.0,1.0]),"float 0.4":np.array([0.4,0.0,1.0]),"float nan":np.array([np.nan,0.0,1.0]),"object None":np.array([None,False,True],dtype=object),"pandas NA":pd.array([pd.NA,False,True],dtype="boolean")}
for k,v in forms.items():
    s=sim()
    try: s.set_input("flag",2024,v); print(f"{k:16}",s.calculate("flag",2024).tolist())
    except Exception as e: print(f"{k:16} REFUSED {type(e).__name__}: {str(e)[:90]}")
for name,v in (("amount",np.array([24,12,0])),("amount",np.array([25,12,0])),("level",np.array([100.0,1.0,0.1])),("level",np.array([100.0,1.0,0.1],dtype="float32"))):
    s=sim()
    try:
        s.set_input(name,2024,v); m=[s.calculate(name,f"2024-{i:02d}") for i in (1,12)]; print(name,v.dtype,v.tolist(),"month",[repr(x) for x in m[0].tolist()],"year",[repr(x) for x in np.asarray(s.calculate(name,2024)).tolist()])
    except Exception as e: print(name,v.tolist(),f"REFUSED {type(e).__name__}: {str(e)[:120]}")
