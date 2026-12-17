"""Construct the socioeconomic inputs from the included CMAP release snapshots."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
COLS={"GEOID":"community_area","TOT_POP":"population","F2020_POP":"population_2020",
      "IN_LBFRC":"in_labor_force","EMP":"employed","UNEMP":"unemployed",
      "MEDINC":"median_household_income","MED_HV":"median_home_value"}
def extract():
    frames=[]
    for year in range(2022,2026):
        raw=pd.read_csv(ROOT/"data"/"CMAP"/f"CCA_{year}.csv")
        selected=raw[list(COLS)].rename(columns=COLS)
        selected.insert(1,"year",year)
        selected.insert(2,"cmap_release_year",year)
        selected.insert(3,"acs_reference_period",f"{year-6}-{year-2}")
        frames.append(selected)
    soc=pd.concat(frames,ignore_index=True).sort_values(["community_area","year"])
    assert len(soc)==308 and not soc.duplicated(["community_area","year"]).any()
    assert not soc.isna().any().any()
    soc.to_csv(ROOT/"data"/"cmap_socioeconomic.csv",index=False)
    print("CMAP: generated 308 socioeconomic rows from four supplied release snapshots.")
if __name__=="__main__":
    extract()
