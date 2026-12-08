"""Reproduce ALS preparation with explicit paths and the stored calibration."""
from pathlib import Path
import argparse,os,sys,json,hashlib,importlib.metadata
V=Path(__file__).resolve().parents[1];sys.path.insert(0,str(V))
p=argparse.ArgumentParser();p.add_argument('--assets-root',type=Path,required=True);p.add_argument('--aligned-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
os.environ['LIDAR_RECONSTRUCTION_ASSETS']=str(args.assets_root.resolve())
from portable_reconstruction import io
io.ROOT=out;io.DATA=args.aligned_root.resolve()
from portable_reconstruction import geodetic_audit
geodetic_audit.run(out)
(out/'environment.json').write_text(json.dumps({'python':sys.version,'executable':sys.executable,'packages':{n:importlib.metadata.version(n) for n in ['numpy','laspy','lazrs','pyproj']},'code_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (V/'portable_reconstruction').glob('*.py')}},indent=2))
