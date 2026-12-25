"""ST002251 paired feature comparisons from the archived ion-mode records."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

SECTION = Path(__file__).resolve().parents[1]
ROOT = SECTION.parent
INPUTS = SECTION / "inputs"
CURRENT = SECTION / "outputs/current"
CASES = ROOT / "02_case_studies/outputs"


def verify():
    records = {}
    for name in ("inputs", "stage_inputs", "extra_inputs"):
        for path, expected in json.loads((INPUTS / f"{name}.json").read_text()).items():
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Input mismatch for {path}")
            records[path] = expected
    assert len(records) == 20
    return len(records)


def run_steps(folder, fit=False):
    for name in ("inputs.json", "stage_inputs.json", "extra_inputs.json",
                 "lookup.csv", "table_ii.csv", "Table_E4_mapping.csv"):
        shutil.copy2(INPUTS / name, folder / name)
    steps = ["summarize.py", "check_results.py"]
    if fit:
        steps = ["prepare.py", "fit.R", *steps, "compare_strategies.py", "check_final_output.py"]
    else:
        (folder / "report").mkdir()
        shutil.copytree(CURRENT / "work", folder / "work")
    for step in steps:
        command = ([os.environ.get("PIMQC_RSCRIPT") or "Rscript", "--vanilla"]
                   if step.endswith(".R") else [sys.executable, "-X", "utf8"])
        proc = subprocess.run(command + [str(SECTION / "scripts" / step)], cwd=folder,
                              stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        if proc.returncode:
            raise RuntimeError(f"{step} failed\n{proc.stdout[-1200:]}")


def read(folder, name):
    return pd.read_csv(folder / "report" / f"{name}.csv", float_precision="round_trip", keep_default_na=False)


def load_results():
    verify()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        run_steps(folder)
        data = {}
        for name in ("Label_key", "Name_inventory", "main_names", "ics_names", "ics_records",
                     "Joint_support", "Paired_feature_counts", "Set_comparisons", "Peak_candidates"):
            data[name] = read(folder, name)
            pd.testing.assert_frame_equal(data[name], read(CURRENT, name), check_dtype=False,
                                          rtol=1e-9, atol=1e-12)
    for name in ("Filter_records", "Stage_records", "Stage_summary", "Arm_published", "Arm_summary"):
        data[name] = read(CURRENT, name)
    f, z = data["Filter_records"], data["Stage_records"]
    assert f.full_decision.value_counts().to_dict() == dict(retained=505, removed_blank_qc=23, removed_qc_rsd=5)
    r = f.loc[f.full_decision.eq("retained")].copy()
    r["final_rsd"] = r.final_rsd.astype(float)
    assert set(r.key) == set(z.key) and len(z) == 505
    for mode, part in r.groupby("mode"):
        case = "ST002251_" + mode
        base = ROOT / "data/processed" / case
        meta = pd.read_csv(base / "project_meta.csv", index_col="Sample Name")
        qc = meta.index[meta["Sample Type"].eq("QC")]
        assert len(qc) == 36
        for label, path in [("raw", base / "project_intensity.csv"),
                            ("final", CASES / "summary/cases" / case / (case + "_normalized.csv"))]:
            matrix = pd.read_csv(path, index_col=0, float_precision="round_trip").loc[part.feature_id, qc]
            if label == "final":
                matrix = 2 ** matrix
            rsd = matrix.std(axis=1) / matrix.mean(axis=1)
            np.testing.assert_allclose(rsd, part[label+"_rsd"], rtol=1e-10)
            r.loc[part.index, label+"_rsd"] = rsd.to_numpy()
    data["retained"] = r
    return data


def table_s11(data):
    z = data["Stage_records"]
    k = data["Label_key"]
    joined = k.merge(z, on=["mode","feature_id","key","label","Table_II"], validate="one_to_one")
    assert joined.raw_hit.equals(joined.raw_main_named) and joined.final_hit.equals(joined.final_main_named)
    names = data["Name_inventory"]
    final = names.final_significant.ne("None")
    groups = np.select([names.Table_II.eq("Yes") & final, final & names.raw_significant.ne("None"),
                        final, names.Table_II.eq("Yes")], ["A","B","C","D"], default="")
    joined["Group"] = joined.label.map(dict(zip(names.label, groups))).fillna("")
    records = []
    for mode, ion in [("Pos","ESI+"),("Neg","ESI−")]:
        folder = CASES / ("ST002251_" + mode)
        track = pd.read_csv(folder / "04_Quality_Filtered/Filtering_Tracking_Low-quality_Features.csv").set_index("Feature_ID")
        mat = pd.read_csv(folder / "03_Corrected_Data/Inter-batch_QC-SVR.csv", index_col=0, engine="python")
        for row in joined.loc[joined["mode"].eq(mode) & joined.Group.ne("")].itertuples():
            tr = track.loc[row.feature_id]
            x = mat.loc[row.feature_id]
            q,s = (pd.to_numeric(x[mat.loc["Sample Type"].eq(role)],errors="coerce").dropna()
                   for role in ("QC","Sample"))
            assert len(q)==36 and tr.Ratio_Check==tr.RSD_Check=="Passed"
            assert abs(q.std()/q.mean()-tr.RSD_Value)<.00005
            hits = " / ".join("Yes" if flag else "No" for flag in (row.raw_hit,row.final_hit))
            records.append([row.Group,row.label,ion+"\n"+row.feature_id,hits,
                            f"{tr.Base_Type} / {tr.Ratio_Value:.4f}",f"{100*tr.RSD_Value:.2f}",
                            f"{100*s.std()/s.mean():.2f} [{len(s)}]"])
    result = pd.DataFrame(records,columns=["Group","Annotation","Feature record","Input / π-MetaboQC hit",
                                          "Route / Blank:QC ratio","Corrected QC-RSD (%)","Sample-RSD (%) [n]"])
    assert result.Group.value_counts().sort_index().tolist()==[55,59,16,5] and result.Annotation.nunique()==102
    return (result.assign(ion=result["Feature record"].str[:4])
            .sort_values(["Group","ion","Annotation","Feature record"]).drop(columns="ion").reset_index(drop=True))


def table_s10(data):
    r, z, n = (data[k] for k in ("retained", "Stage_records", "main_names"))
    qc = r.groupby("mode", sort=False).agg(peaks=("key","size"), deposited=("raw_rsd","median"),
                                           normalized=("final_rsd","median"))
    qc[["deposited","normalized"]] *= 100
    counts = data["Paired_feature_counts"].query("analysis == 'main'").drop(columns="analysis")
    total = counts.groupby("family", sort=False).sum(numeric_only=True)
    paired = pd.concat([counts, total.reset_index().assign(mode="Both")], ignore_index=True)
    paired = paired.sort_values(["family", "mode"], ascending=False).reset_index(drop=True)
    joint = data["Joint_support"]
    pub = set(n.name)
    extra = set(z.loc[z.final_hit, "label"]) - pub
    subset = n.loc[n.pub32]
    rows = []
    for stage in ("raw", "final"):
        hits = set(z.loc[z[stage+"_hit"], "label"])
        numeric = subset[stage+"_named_pass"]
        categorical = subset[stage+"_named_cat_pass"]
        rows.append({
          ("Significant annotation names in either mode", z.loc[z.label.ne(""), "label"].nunique()): len(hits),
          ("Table II names in either mode", len(pub)): len(hits & pub),
          ("Additional final names outside Table II", len(extra)): len(hits & extra),
          ("Table II log₂ fold change, Spearman ρ", len(pub)): round(spearmanr(n.pub_fc,n[stage+"_fc"]).statistic,4),
          ("Table II names in reported modes", len(pub)): n[stage+"_hit"].sum(),
          ("Table II peaks in reported modes", z.Table_II.sum()): z.loc[z.Table_II,stage+"_hit"].sum(),
          ("Concordant effect direction", len(pub)): np.sign(n.pub_fc).eq(np.sign(n[stage+"_fc"])).sum(),
          ("Published 32, main analysis", len(subset)): subset[stage+"_hit"].sum(),
          ("Published 32, numeric cohort screen", len(subset)): numeric.sum(),
          ("Published 32, categorical cohort screen", len(subset)): categorical.sum(),
          ("Published 32, both screens", len(subset)): (numeric & categorical).sum(),
          ("Table E4 names", len(data["ics_names"])): data["ics_names"][stage+"_hit"].sum(),
          ("Table E4 peaks", len(data["ics_records"])): data["ics_records"][stage+"_ics_named"].sum(),
          ("Table II and E4, main analysis", joint.pubE4.sum()): joint[stage+"_main_and_e4"].sum(),
          **{("Published 32 and E4, "+test,(joint.pub32 & joint.pubE4).sum()):
             joint[stage+"_"+test+"_in_32_and_e4"].sum() for test in ("numeric","categorical","both")},
          ("Table II, BH across all retained peaks per mode", len(pub)): n[stage+"_hit_all"].sum(),
          ("Published 32, fixed-hit sensitivity analysis", len(subset)): subset[stage+"_fixed_hits_pass"].sum()
        })
    endpoints = pd.DataFrame([[key[0],key[1],str(value),str(rows[1][key])] for key,value in rows[0].items()],
                             columns=["Endpoint","n","Deposited input","π-MetaboQC"])
    sensitivity = pd.DataFrame([
        ["Named peaks",total.loc["named","tested"],total.loc["named","input"],total.loc["named","final"]],
        ["Named peaks passing the cohort screen",len(r),data["Label_key"].raw_named_pass.sum(),
         data["Label_key"].final_named_pass.sum()],
        ["All retained peaks",total.loc["all","tested"],total.loc["all","input"],total.loc["all","final"]]],
        columns=["Family","n","Deposited input","π-MetaboQC"])
    return qc.round(2), paired, endpoints, sensitivity


if __name__ == "__main__":
    verify()
    run = SECTION / "outputs/runs" / sys.argv[1]
    if run.resolve().parent != (SECTION / "outputs/runs").resolve():
        raise ValueError("Use a new folder name.")
    run.mkdir(exist_ok=False, parents=True)
    run_steps(run, fit=True)
    result = table_s11({name:read(run,name) for name in ("Stage_records","Label_key","Name_inventory")})
    result.to_csv(run / "Table_S11.csv",index=False,encoding="utf-8-sig")
