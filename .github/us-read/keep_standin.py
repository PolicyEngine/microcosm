import os, sys
code = 0 if "--second" in sys.argv else int(open(os.environ["RUN"] + "/answer").read()); print({0: "KEEP", 3: "SOLVE AGAIN AT 10", 4: "HOLD"}.get(code, "CAN'T TELL")); sys.exit(code)
