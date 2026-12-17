"""Create maps from official community boundaries and final data, without GIS dependencies."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
from matplotlib.colors import Normalize
ROOT=Path(__file__).resolve().parent
def run():
    geo=json.loads((ROOT/"source/housing/data/raw/geo/community_areas.geojson").read_text())
    panel=pd.read_csv(ROOT/"data/community_year_panel_final.csv")
    sales=pd.read_csv(ROOT/"data/housing_transactions_clean.csv",usecols=["sale_price","community_area"])
    pooled=sales.groupby("community_area").sale_price.median()
    cr=panel[panel.year.eq(2025)].set_index("community_area")
    props=geo["features"][0]["properties"]
    key=next(k for k in props if k.lower() in {"area_num_1","area_numbe","area_number","community_area","area_num"})
    polygons=[]; ids=[]
    for f in geo["features"]:
        a=int(f["properties"][key]); geom=f["geometry"]
        rings=geom["coordinates"] if geom["type"]=="MultiPolygon" else [geom["coordinates"]]
        for poly in rings:
            # Community shapes are drawn from exterior rings at geographic scale.
            polygons.append(Polygon(np.asarray(poly[0]),closed=True));ids.append(a)
    assert set(ids)==set(range(1,78))
    fig,axs=plt.subplots(1,3,figsize=(12,5.5))
    for ax,series,title,lab,cmap in [
        (axs[0],pooled,"Median sale price, 2022–2025","Nominal USD","Blues"),
        (axs[1],cr.violent_crime_rate,"Violent crime rate, 2025","Incidents / 1,000 residents","OrRd"),
        (axs[2],cr.property_crime_rate,"Property crime rate, 2025","Incidents / 1,000 residents","Purples")]:
        vals=np.array([series.loc[i] for i in ids])
        pc=PatchCollection(polygons,cmap=cmap,edgecolor="white",linewidth=.25,norm=Normalize(series.min(),series.max()))
        pc.set_array(vals);ax.add_collection(pc);ax.autoscale_view()
        ax.set_aspect(1/np.cos(np.deg2rad(41.85)));ax.axis("off"); ax.set_title(title,fontsize=12)
        fig.colorbar(pc,ax=ax,orientation="horizontal",fraction=.034,pad=.035,label=lab)
    fig.tight_layout();fig.savefig(ROOT/"output/spatial_patterns.png",dpi=210);plt.close(fig)
    print("Generated final combined-housing and 2025 crime-rate maps.")
if __name__=="__main__":
    run()
