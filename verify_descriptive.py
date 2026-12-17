"""Reproduce Group 3 descriptive results from the supplied cleaned tables."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'output'
OUT.mkdir(exist_ok=True)
KEYS = ['community_area', 'year']
crime = pd.read_csv(DATA / 'crime_community_year.csv')
housing = pd.read_csv(DATA / 'housing_community_year.csv')
sales = pd.read_csv(DATA / 'housing_transactions_clean.csv', dtype={'pin': str, 'sale_document_num': str})

# Confirm unique area-years and reconciliation of category counts.
expected = {(a, y) for a in range(1, 78) for y in range(2022, 2026)}
for frame in [crime, housing]:
    assert not frame.duplicated(KEYS).any()
    assert set(map(tuple, frame[KEYS].values)) == expected
assert not crime.isna().any().any()
assert (crime.total_crime == crime[['violent_crime','property_crime','other_crime']].sum(axis=1)).all()
assert not sales.sale_document_num.duplicated().any()
assert sales.sale_price.gt(0).all()
# Match the supplied annual housing table against transaction-level aggregates.
check = sales.groupby(KEYS).sale_price.agg(['size','median']).sort_index()
reference = housing.set_index(KEYS).sort_index()
assert check['size'].eq(reference.sales_count).all()
assert check['median'].eq(reference.median_sale_price).all()
panel = crime.merge(housing, on=KEYS, validate='one_to_one')

# Citywide prices are computed from transactions, not from unweighted area means.
annual = crime.groupby('year')[['total_crime','violent_crime','property_crime','other_crime']].sum()
annual = annual.join(sales.groupby('year').sale_price.agg(sales_count='size', mean_sale_price='mean', median_sale_price='median'))
annual.to_csv(OUT / 'annual_trends.csv')
correlations = []
for year, group in panel.groupby('year'):
    for category in ['violent_crime','property_crime']:
        correlations.append({'year':year,'category':category,'N':len(group), 'spearman_rho':group[category].corr(group.median_sale_price, method='spearman')})
pd.DataFrame(correlations).to_csv(OUT / 'annual_correlations.csv', index=False)
start = panel[panel.year == 2022].set_index('community_area')
end = panel[panel.year == 2025].set_index('community_area')
keep = (start.sales_count >= 10) & (end.sales_count >= 10)
changes = (end[['total_crime','median_sale_price']] / start[['total_crime','median_sale_price']] - 1)*100
changes['eligible'] = keep
changes.to_csv(OUT / 'community_changes.csv')
rho = changes.loc[keep, 'total_crime'].corr(changes.loc[keep, 'median_sale_price'], method='spearman')
area = sales.groupby('community_area').agg(median_sale_price=('sale_price','median'), sales_count=('sale_price','size'), mean_price_per_sqm=('price_per_sqm','mean'), valid_area=('price_per_sqm','count'))
area['area_coverage'] = area.valid_area / area.sales_count
area.to_csv(OUT / 'community_summary.csv')
summary = {'crime_records': int(crime.total_crime.sum()), 'sales': len(sales), 'community_years':len(panel), 'median_price':sales.sale_price.median(), 'usable_floor_area':int(sales.price_per_sqm.count()), 'mean_price_per_sqm':sales.price_per_sqm.mean(), 'eligible_communities':int(keep.sum()), 'change_spearman_rho':rho}
pd.Series(summary).to_csv(OUT/'validation_summary.csv',header=['value'])
print(pd.Series(summary)); print(annual.round(2)); print(pd.DataFrame(correlations).round(4))

# Plot an indexed comparison, so different units are not put on one raw scale.
idx = annual[['mean_sale_price','total_crime']] / annual[['mean_sale_price','total_crime']].iloc[0] * 100
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.plot(idx.index, idx.mean_sale_price, 'o-', label='Mean sale price')
ax.plot(idx.index, idx.total_crime, 's--', label='Reported crime count')
ax.axhline(100, color='gray', linewidth=.8, linestyle=':')
ax.set(xticks=idx.index, ylabel='Index (2022 = 100)', xlabel='Year')
ax.legend(frameon=False, loc='upper left'); ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / 'annual_index.png', dpi=200); plt.close(fig)
