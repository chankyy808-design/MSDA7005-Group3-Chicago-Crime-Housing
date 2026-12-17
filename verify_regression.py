"""Replicate Member 5's clustered pooled OLS with FINAL housing data.

All rows have equal weight. Cluster covariance follows statsmodels' small-sample
correction, and tests use Student t with G-1 degrees of freedom. The implementation
uses NumPy/SciPy so the final analysis requires no compiled statsmodels dependency.
The original statsmodels notebook is retained in archive/member5_detached_only.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from build_panel import DATA, KEYS, build_panel

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"output"
FORMULAS = {
    "M1": ["total_crime_rate"],
    "M2": ["violent_crime_rate","property_crime_rate"],
    "M3": ["violent_crime_rate","property_crime_rate","log_income","unemployment_rate","year_effects"],
}

def fit_model(data, model, outcome="log_price"):
    predictors=FORMULAS[model]
    columns={"Intercept": np.ones(len(data))}
    for name in predictors:
        if name=="year_effects":
            for year in (2023,2024,2025):
                columns[f"C(year)[T.{year}]"]=(data.year==year).astype(float).to_numpy()
        else:
            columns[name]=data[name].to_numpy(dtype=float)
    X=np.column_stack(list(columns.values()))
    y=data[outcome].to_numpy(dtype=float)
    groups=data.community_area.to_numpy()
    assert np.isfinite(X).all() and np.isfinite(y).all()
    n,k=X.shape
    assert np.linalg.matrix_rank(X)==k
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    e=y-X@beta
    g=len(np.unique(groups))
    inv=np.linalg.inv(X.T@X)
    scores=np.stack([X[groups==g0].T@e[groups==g0] for g0 in np.unique(groups)])
    cov=(g/(g-1))*((n-1)/(n-k))*inv@(scores.T@scores)@inv
    se=np.sqrt(np.diag(cov))
    crit=student_t.ppf(.975,g-1)
    lo,hi=beta-crit*se,beta+crit*se
    p=2*student_t.sf(np.abs(beta/se),g-1)
    r2=1-(e@e)/((y-y.mean())@(y-y.mean()))
    result=pd.DataFrame({"model": model,"term": list(columns),"beta":beta,
        "cluster_se":se,"ci_low":lo,"ci_high":hi,"p_value":p,"n":n,
        "communities":g,"inference_df":g-1,"r_squared":r2,
        "adjusted_r_squared":1-(1-r2)*(n-1)/(n-k)})
    is_rate=result.term.str.endswith("_crime_rate")
    for source,dest in [("beta","price_difference_pct"),("ci_low","pct_ci_low"),("ci_high","pct_ci_high")]:
        result[dest]=np.nan
        result.loc[is_rate,dest]=100*np.expm1(result.loc[is_rate,source])
    return result

def rate_rows(results):
    return results[results.term.str.endswith("_crime_rate")].copy()

def run():
    OUT.mkdir(exist_ok=True)
    panel=build_panel()
    results=pd.concat([fit_model(panel,m) for m in FORMULAS],ignore_index=True)
    results.to_csv(OUT/"regression_results.csv",index=False)
    rates=rate_rows(results)
    # Table 3 retains the order and values of the submitted report.
    rows=[]
    for term in ("violent_crime_rate","property_crime_rate"):
        for model in ("M2","M3"):
            rows.append(rates.loc[(rates.term==term)&(rates.model==model)].iloc[0].to_dict())
    pd.DataFrame(rows).to_csv(OUT/"Table_3_OLS.csv",index=False)
    sales=pd.read_csv(DATA/"housing_transactions_clean.csv",usecols=KEYS+["property_type","sale_price"])
    med=sales.groupby(KEYS+["property_type"],as_index=False).sale_price.median()
    types=med.merge(panel,on=KEYS,validate="many_to_one")
    types["log_price"]=np.log(types.sale_price)
    type_results=pd.concat([fit_model(g,"M3").assign(property_type=typ)
        for typ,g in types.groupby("property_type")],ignore_index=True)
    type_results.to_csv(OUT/"housing_type_results.csv",index=False)
    paired=med.pivot(index=KEYS,columns="property_type",values="sale_price").dropna().reset_index()
    paired=paired.merge(panel,on=KEYS,validate="one_to_one")
    paired["log_price_gap"]=np.log(paired.detached)-np.log(paired.condo)
    pair_results=fit_model(paired,"M3",outcome="log_price_gap")
    pair_results.to_csv(OUT/"paired_comparison.csv",index=False)
    # Check mathematical equivalence to the original group's archived model.
    old_path=ROOT/"archive/member5_detached_only"
    old=pd.read_csv(old_path/"data/final/community_year_panel.csv").dropna(subset=["median_sale_price"]).copy()
    old["log_price"]=np.log(old.median_sale_price)
    old["log_income"]=np.log(old.median_household_income)
    old_fit=pd.concat([fit_model(old,m) for m in FORMULAS],ignore_index=True)
    original=pd.read_csv(old_path/"output/tables/regression_results.csv")
    comp=old_fit.merge(original,on=["model","term"],suffixes=("_new","_original"),validate="one_to_one")
    assert len(comp)==len(original)==len(old_fit)
    for name in ["beta","cluster_se","ci_low","ci_high","p_value","r_squared"]:
        np.testing.assert_allclose(comp[f"{name}_new"],comp[f"{name}_original"],rtol=1e-6,atol=1e-8)
    # Verify against the report, to its printed precision.
    expected={("M1","total_crime_rate"):(-.49,-.64,-.35,None),
      ("M2","violent_crime_rate"):(-3.51,-5.05,-1.96,None),
      ("M2","property_crime_rate"):(.34,-.25,.94,.251),
      ("M3","violent_crime_rate"):(.66,-1.40,2.77,.526),
      ("M3","property_crime_rate"):(-.20,-.66,.27,.407)}
    indexed=rates.set_index(["model","term"])
    for key,(b,lo,hi,p) in expected.items():
        v=indexed.loc[key]
        assert tuple(round(v[x],2) for x in ["price_difference_pct","pct_ci_low","pct_ci_high"])==(b,lo,hi), (key,v)
        if p is None: assert v.p_value<.001
        else: assert round(v.p_value,3)==p
    for model,r2 in {"M1":.413,"M2":.456,"M3":.699}.items():
        subset=results[results.model==model]
        assert subset.n.eq(308).all() and round(subset.r_squared.iloc[0],3)==r2
    for typ,n,est in [("detached",304,2.04),("condo",263,.74)]:
        r=type_results[(type_results.property_type==typ)&(type_results.term=="property_crime_rate")].iloc[0]
        assert r.n==n and round(r.price_difference_pct,2)==est
    pair=pair_results[pair_results.term=="property_crime_rate"].iloc[0]
    assert pair.n==259 and round(pair.p_value,4)==.0044
    print("PASS: all regression estimates, confidence intervals, p-values, R², housing types and paired test")
    print("PASS: clustered OLS implementation matches archived statsmodels output")
    print(rates[["model","term","n","price_difference_pct","pct_ci_low","pct_ci_high","p_value","r_squared"]].to_string(index=False))
    print("Paired comparison property crime p =",pair.p_value)
    # Coefficient plot, original report units.
    q=pd.DataFrame(rows)
    fig,ax=plt.subplots(figsize=(7.6,3.4))
    labels=["Violent · M2","Violent · M3","Property · M2","Property · M3"]
    for i,r in q.iterrows():
        color="#14596c" if r.model=="M2" else "#b36b3b"
        ax.errorbar(r.price_difference_pct,i,xerr=[[r.price_difference_pct-r.pct_ci_low],[r.pct_ci_high-r.price_difference_pct]],fmt="o",color=color,capsize=4)
    ax.axvline(0,color="gray",linestyle="--",linewidth=.9)
    ax.set(yticks=range(4),yticklabels=labels,xlabel="Estimated median-price difference (%) per additional incident / 1,000 residents")
    ax.invert_yaxis()
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT/"coefficient_plot.png",dpi=220); plt.close(fig)

if __name__=="__main__":
    run()
