"""Per-configuration mean and SD of validation AUC, sensitivity, specificity, accuracy and MCC over folds 0-1 and
folds 0-4, from the best-validation rows of results/**/results_mcnn_all.csv.
"""
import glob, re, pandas as pd, numpy as np
fs=glob.glob("results/**/results_mcnn_all.csv",recursive=True); print(fs)
d=pd.concat([pd.read_csv(f,usecols=["tag","row_type","split","auc","sensitivity","specificity","accuracy","mcc"]) for f in fs])
d=d[(d.row_type=="best_val")&(d.split=="val")]
d["cfg"]=d.tag.str.replace(r"_f\d$","",regex=True); d["fold"]=d.tag.str.extract(r"_f(\d)$")[0]
d=d.dropna(subset=["fold"]).drop_duplicates(["tag"],keep="last"); d["fold"]=d.fold.astype(int)
for cfg in ["s4_h500","l_rank","nomcnn_rank","r8_rank_esmrand","e35_rank","fz8_rank","fz35_rank","fzank_rank"]:
    for fl,name in (([0,1],"folds01"),([0,1,2,3,4],"folds0-4")):
        x=d[(d.cfg==cfg)&d.fold.isin(fl)]
        if len(x)==len(fl): print(cfg,name,"auc %.4f ± %.4f"%(x.auc.mean(),x.auc.std()),"sens %.4f spec %.4f acc %.4f mcc %.4f"%(x.sensitivity.mean(),x.specificity.mean(),x.accuracy.mean(),x.mcc.mean()))
