"""Logs of test_again.py (log/SPECIMEN_SEED.log) -> table: the same run scored at three points. Every run counts.
    python table.py results/recentre_runs.csv"""
import csv,glob,json,sys
order=["MgO_small_cubes","MgO_cubes_on_lacey","MgO_Au_ZnO_powder","Au_on_holey_carbon","Ag_nanoprisms","FeOx_core_shell","needles_on_holey"]
rows=[]
for f in glob.glob("log/*_6??.log"):
    for l in open(f):
        if not l.startswith("RESULT"): continue
        r=json.loads(l[7:]); w,a=r["without"],r["again"]; i1,i2=r.get("image1") or {},r.get("image2") or {}
        orient=lambda m:0 if m is None else max(0,1-m/10)
        o2=i2.get("off")
        if "with_s" in r and r.get("image2") is not None:  # position of the second image = stage right after centring; angle as at the end (the tilt does not move)
            ws=(o2 is not None and o2<=.25)*orient(a["misorientation_mrad"])*r["with_focus"][0]*a["camera"]/(1+r["with_s"]/1800)
        else: ws=a["score"]
        n=lambda v,k=3:"" if v is None else round(v,k)
        rows.append(dict(specimen=r["sample"],seed=r["seed"],score_end_after_first_image=n(w["score"]),score_centred_again=n(ws),score_centred_and_image_again=n(a["score"]),
          off_centre_first_image=n(i1.get("off")),off_centre_second_image=n(o2),off_centre_end_first=n(w["centre_offset_fraction"]),off_centre_end=n(a["centre_offset_fraction"]),
          angle_mrad=n(a["misorientation_mrad"],2),zone_axis=" ".join(map(str,a["zone_axis"] or [])),focus_error_nm=a["defocus_error_nm"],seconds_first=n(w["seconds"],0),seconds_end=n(a["seconds"],0),overexposed=a["overexposed_frames"],above_damage_limit=a["damage_risk_frames"],error=a["error"] or ""))
rows.sort(key=lambda r:(order.index(r["specimen"]),r["seed"]))
w=csv.DictWriter(open(sys.argv[1],"w",newline=""),rows[0].keys()); w.writeheader(); w.writerows(rows)
ks=["score_end_after_first_image","score_centred_again","score_centred_and_image_again"]; tot=[0,0,0]
m=lambda x:sum(x)/len(x)
for s in order:
    q=[r for r in rows if r["specimen"]==s]
    if not q: continue
    v=[m([r[k] for r in q]) for k in ks]; tot=[t+x for t,x in zip(tot,v)]
    g=[r["score_centred_and_image_again"] for r in q]
    print("%-20s n %d  %.3f %.3f %.3f  range %.2f-%.2f angle %s min %d-%d"%(s,len(q),*v,min(g),max(g),[r["angle_mrad"] for r in q],min(r["seconds_end"] for r in q)/60,max(r["seconds_end"] for r in q)/60))
print("over eight %.3f %.3f %.3f"%tuple(t/8 for t in tot),"runs",len(rows),"zeros",[sum(r[k]==0 for r in rows) for k in ks])
for k in ("off_centre_first_image","off_centre_second_image"):
    v=sorted(r[k] for r in rows if r[k]!=""); print(k,"median %.3f max %.3f n %d, above .25: %d"%(v[len(v)//2],v[-1],len(v),sum(x>.25 for x in v)))
