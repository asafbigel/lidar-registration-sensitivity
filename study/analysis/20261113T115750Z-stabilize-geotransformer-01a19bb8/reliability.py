"""Development-only geometric ambiguity guard, no labels; thresholds are not calibrated confidence."""
import numpy as np
from scipy.spatial.transform import Rotation

def assess(candidates,source_centroid,relative_margin=.10):
 valid=sorted([r for r in candidates if r['status']=='ok'],key=lambda r:(r['final_geometry']['capped_mse_3m'],r['candidate']))
 if not valid:return {'status':'no_solution','transform':None,'proposal':None,'modes':[]}
 center=np.asarray(source_centroid);modes=[]
 for r in valid:
  T=np.array(r['final']['transform']);p=T[:3,:3]@center+T[:3,3]
  for m in modes:
   R=np.array(m['transform']);q=R[:3,:3]@center+R[:3,3]
   angle=np.rad2deg(Rotation.from_matrix(T[:3,:3]@R[:3,:3].T).magnitude())
   if np.linalg.norm(p-q)<1 and angle<5:
    m['candidates'].append(r['candidate']);break
  else:modes.append({'transform':T.tolist(),'score':r['final_geometry']['capped_mse_3m'],'candidates':[r['candidate']]})
 margin=(modes[1]['score']-modes[0]['score'])/max(modes[0]['score'],1e-12) if len(modes)>1 else None
 accepted=margin is None or margin>=relative_margin
 return {'status':'accepted_uncalibrated' if accepted else 'ambiguous','transform':modes[0]['transform'] if accepted else None,'proposal':modes[0]['transform'],'relative_distinct_mode_margin':margin,'required_margin':relative_margin,'mode_translation_tolerance_m':1,'mode_rotation_tolerance_deg':5,'modes':modes,'confidence_calibrated':False,'reference_used':False}
