"""Assemble the FINAL all-housing panel from cleaned inputs and CMAP fields."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
KEYS = ["community_area", "year"]
EXPECTED = {(a, y) for a in range(1,78) for y in range(2022,2026)}

def validate_keys(df):
    assert not df.duplicated(KEYS).any(), "Duplicate area-year"
    assert set(map(tuple, df[KEYS].to_numpy())) == EXPECTED, "Incomplete panel"

def build_panel():
    crime = pd.read_csv(DATA / "crime_community_year.csv")
    houses = pd.read_csv(DATA / "housing_community_year.csv")
    soc = pd.read_csv(DATA / "cmap_socioeconomic.csv")
    for df in (crime, houses, soc):
        validate_keys(df)
    assert crime.total_crime.eq(crime[["violent_crime","property_crime","other_crime"]].sum(axis=1)).all()
    panel = houses.merge(crime, on=KEYS, validate="one_to_one").merge(soc,on=KEYS,validate="one_to_one")
    assert panel[["median_sale_price","population","median_household_income","in_labor_force"]].gt(0).all().all()
    assert panel[["unemployed","population_2020"]].notna().all().all()
    assert panel.sales_count.sum()==97052 and panel.sales_count.gt(0).all()
    panel["unemployment_rate"] = 100*panel.unemployed/panel.in_labor_force
    for category in ("total","violent","property","other"):
        panel[f"{category}_crime_rate"] = 1000*panel[f"{category}_crime"]/panel.population
    panel["log_price"] = np.log(panel.median_sale_price)
    panel["log_income"] = np.log(panel.median_household_income)
    panel = panel.sort_values(KEYS)
    panel.to_csv(DATA / "community_year_panel_final.csv",index=False)
    print("FINAL panel:",len(panel),"area-years;",panel.sales_count.sum(),"transactions")
    return panel

if __name__=="__main__":
    build_panel()
