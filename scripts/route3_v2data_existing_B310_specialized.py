"""Run native frozen still-image adapters on B310 with isolated dependencies."""
import argparse
from pathlib import Path
from time import monotonic

from route3_v2data_bokeh_dev15 import render_frozen
from route3_v2data_existing_B310 import MAIN, OPTIONAL, OUT, packets, read


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=(*MAIN[:3],*OPTIONAL))
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--pilot-only",action="store_true")
    a=parser.parse_args()
    pilot=read(a.output/"plan.json")["pilot"] if a.pilot_only else ()
    start=monotonic()
    render_frozen(a.output,a.method,"native",packet_source=packets(a.output,pilot,training_only=True),
                  optical_support=a.output/"optical-support",memory_gib=20,
                  inventory_tag="-pilot" if a.pilot_only else "")
    print("B310_METHOD_WALL",a.method,round(monotonic()-start,2),flush=True)
