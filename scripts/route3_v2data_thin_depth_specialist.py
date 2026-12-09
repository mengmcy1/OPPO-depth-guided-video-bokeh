"""Run the registered specialist adapters in their original environment."""
import argparse
from pathlib import Path
from route3_v2data_bokeh_dev15 import render_frozen,packets,read,write

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--method',choices=('bokehme','mpib','drbokeh'),required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--support',type=Path,required=True)
a=p.parse_args()
a.output=a.output.resolve();a.support=a.support.resolve()
render_frozen(a.output,a.method,'shared-depth',
              packet_source=((path.parent.name,30,path,read(path)) for path in sorted((a.output/'inputs').glob('development-*/f030.json'))),
              optical_support=a.support,memory_gib=8)
receipt=a.output/'inventory'/f'{a.method}-shared-depth.json'
data=read(receipt);data['depth']='frozen A 1b 30k EMA R1, native 512'
write(receipt,data)
