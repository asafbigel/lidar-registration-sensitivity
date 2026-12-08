"""Recreate original tables and figures from saved poses without training or registration."""
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path
repo=Path(__file__).resolve().parent
base=Path(os.environ.get('LIDAR_ARCHIVE', repo)).expanduser().resolve()
code=repo/'study'
experiment=code/'final_evaluation/course_extension_20261125'
study=base/'study'
src=study/'final_evaluation/course_extension_20261125'
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    if not __debug__: raise RuntimeError('Run Python without -O')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,help='New directory, outside the archive')
    args=parser.parse_args()
    dst=args.output.resolve()
    if dst.is_relative_to(base) or dst.is_relative_to(repo): raise ValueError('Choose a sibling directory outside the package')
    if not (base/'SHA256.json').is_file():
        parser.error('Set LIDAR_ARCHIVE to the extracted core or main directory containing SHA256.json')
    # Verify shipped copies first. Original freeze includes unbundled weights.
    manifest=json.loads((base/'SHA256.json').read_text())
    bad=[p for p,h in manifest.items() if digest(base/p)!=h]
    if bad: raise ValueError(f'Changed files: {bad[:10]}')
    dst.mkdir(parents=True,exist_ok=False)
    os.environ['MPLCONFIGDIR']=str(dst/'mpl-cache')
    sys.dont_write_bytecode=True
    sys.path[:0]=[str(experiment),str(code/'src')]
    # Import from a fresh working tree because analyze creates its tables directory on import.
    run=dst/'study/final_evaluation/reanalysis'
    run.mkdir(parents=True)
    for f in experiment.glob('*.py'): shutil.copy2(f,run/f.name)
    for name in ['sites.json','schedule.json']: shutil.copy2(src/name,run/name)
    for name in ['inputs','labels','local','global','control']:
        shutil.copytree(src/name,run/name)
    old=dst/'study/outputs/study_20_locations_20261102'
    old.mkdir(parents=True)
    shutil.copy2(study/'outputs/study_20_locations_20261102/locations.json',old)
    prev=next((study/'final_evaluation').glob('20261116T*'))
    target=run.parent/prev.name
    target.mkdir()
    shutil.copy2(code/'final_evaluation'/prev.name/'pipeline.py',target)
    shutil.copytree(prev/'tables',target/'tables')
    for f in (run/'global').glob('*/*/*/decision.json'):
        r=json.loads(f.read_text())
        p=run/'global'/Path(*Path(r['descriptor']).parts[-4:])
        if not p.is_file():raise FileNotFoundError(p)
        r['descriptor']=str(p)
        f.write_text(json.dumps(r))
    # This new working manifest covers relocated analysis files. Preserve the original separately.
    (run/'freeze.json').write_text(json.dumps({'hashes':{str(p):digest(p) for p in run.glob('*.py')},'scope':'relocated analysis scripts only'}))
    sys.path.insert(0,str(run))
    import analyze,secondary_tables,paired_local,failure_review
    for module in [analyze,secondary_tables,paired_local,failure_review]:module.main()
    files=[*src.glob('tables/*.csv'),*src.glob('figures/*.png'),src/'failure_examples.json',src/'geography.json']
    differences=[str(p.relative_to(src)) for p in files if digest(p)!=digest(run/p.relative_to(src))]
    print('Compared',len(files),'outputs. Byte differences:',differences)
    print('Results:',run)
    if differences:raise SystemExit('Inspect numeric, library and rendering differences before using these outputs')
if __name__=='__main__':main()
