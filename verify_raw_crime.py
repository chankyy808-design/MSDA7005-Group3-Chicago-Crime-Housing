"""Optional: reproduce crime clean table from the original Dataset.zip (not bundled)."""
from pathlib import Path
import argparse, zipfile, re
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
def run(path):
    pieces=[]
    yearly=[]
    with zipfile.ZipFile(path) as z:
        for year in range(2022,2026):
            names=[n for n in z.namelist() if not n.startswith("__MACOSX") and re.search(fr"Chicago_Crimes_{year}(?:\(\d+\))?\.csv$",n)]
            if len(names)!=1: raise ValueError(f"Expected one crime CSV for {year}: {names}")
            a=pd.read_csv(z.open(names[0]),usecols=["community_area","fbi_code","year","primary_type"],dtype={"fbi_code":str})
            assert a.year.eq(year).all()
            valid=a.community_area.between(1,77)&a.community_area.mod(1).eq(0)
            b=a.loc[valid].copy()
            noncriminal=b.primary_type.eq("NON-CRIMINAL")
            clean=b.loc[~noncriminal].copy()
            clean["community_area"]=clean.community_area.astype(int)
            clean["category"]=np.select([clean.fbi_code.isin(["01A","02","03","04A","04B"]),
                clean.fbi_code.isin(["05","06","07","09"])],["violent_crime","property_crime"],default="other_crime")
            pieces.append(clean.groupby(["community_area","year","category"]).size().unstack(fill_value=0))
            yearly.append({"year":year,"raw":len(a),"invalid_community":int((~valid).sum()),"noncriminal":int(noncriminal.sum()),"clean":len(clean)})
    aggregate=pd.concat(pieces).reset_index()
    aggregate["total_crime"]=aggregate[["violent_crime","property_crime","other_crime"]].sum(axis=1)
    ref=pd.read_csv(ROOT/"data/crime_community_year.csv").sort_values(["community_area","year"]).reset_index(drop=True)
    aggregate=aggregate[ref.columns].sort_values(["community_area","year"]).reset_index(drop=True)
    aggregate.columns.name = None
    pd.testing.assert_frame_equal(aggregate,ref,check_dtype=False)
    audit=pd.DataFrame(yearly)
    assert audit[["raw","invalid_community","noncriminal","clean"]].sum().tolist()==[1002357,1429,14,1000914]
    audit.to_csv(ROOT/"output/raw_crime_audit.csv",index=False)
    print("PASS: all 308 cleaned crime rows reproduced from raw files.")
    print(audit.to_string(index=False))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset_zip",type=Path)
    run(parser.parse_args().dataset_zip)
