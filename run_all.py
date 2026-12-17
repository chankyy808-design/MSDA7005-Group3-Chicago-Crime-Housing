"""One-command reproduction of the final report using included cleaned data."""
import subprocess, sys
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
for script in ["extract_cmap.py","verify_descriptive.py","verify_regression.py","make_spatial_maps.py"]:
    subprocess.run([sys.executable,str(ROOT/script)],cwd=ROOT,check=True)
out=ROOT/"output"
annual=pd.read_csv(out/"annual_trends.csv")
annual[["year","sales_count","median_sale_price","mean_sale_price"]].to_csv(out/"Table_1_annual_housing.csv",index=False)
assert annual.sales_count.tolist()==[29005,22933,22446,22668]
assert annual.total_crime.tolist()==[240165,263486,259351,237912]
assert annual.median_sale_price.tolist()==[309000,300000,325000,340000]
assert annual.mean_sale_price.round().tolist()==[400480,389227,429801,465282]
corr=pd.read_csv(out/"annual_correlations.csv")
table2=corr.pivot(index="category",columns="year",values="spearman_rho").loc[["violent_crime","property_crime"]]
table2.to_csv(out/"Table_2_spearman.csv")
np.testing.assert_allclose(table2.round(3).to_numpy(),[[-.297,-.288,-.343,-.366],[-.009,-.024,.008,-.028]],atol=1e-12)
s=pd.read_csv(out/"validation_summary.csv",index_col=0).value
assert int(s["crime_records"])==1000914 and int(s["sales"])==97052
assert int(s["eligible_communities"])==76 and round(s["change_spearman_rho"],3)==-.077
assert int(s["usable_floor_area"])==53481 and round(s["mean_price_per_sqm"],2)==2952.41
print("PASS: Tables 1–3, Figure 1 data, 308 area-years, all report descriptive checks.")
