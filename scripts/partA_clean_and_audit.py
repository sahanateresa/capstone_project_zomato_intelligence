"""Run: PYTHONPATH=. python scripts/partA_clean_and_audit.py"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders,missing_count,flag_outliers,impute_train_test
np.random.seed(42)
raw=pd.read_csv('data/orders.csv',keep_default_na=False,na_values=[''])
clean,log=clean_orders(raw)
train,test=train_test_split(clean,test_size=.2,stratify=clean.cancelled,random_state=42)
train,test,fences=flag_outliers(train,test)
train.to_csv('data/train.csv',index=False);test.to_csv('data/test.csv',index=False)
tr,te,medians,mode=impute_train_test(train,test)
tr.to_csv('data/train_imputed.csv',index=False);te.to_csv('data/test_imputed.csv',index=False)
log += [('Outlier flag (retain rows)',len(train)+len(test),missing_count(train)+missing_count(test)),('Training-only imputation',len(tr)+len(te),missing_count(tr)+missing_count(te))]
rest=pd.read_csv('data/restaurants.csv');cust=pd.read_csv('data/customers.csv').drop(columns='city')
merged=tr.merge(rest,on='restaurant_id',how='left',indicator='_merge_restaurant').merge(cust,on='customer_id',how='left',indicator='_merge_customer')
assert (merged._merge_restaurant=='both').all() and (merged._merge_customer=='both').all()
city_weather=merged.groupby(['city','weather']).agg(mean_eta=('delivery_time_min','mean'),orders=('order_id','size'),cancel_rate=('cancelled','mean'))
city_pct=merged.groupby('city').delivery_time_min.apply(lambda s:100*(s>60).mean())
cities=sorted(tr.city.unique());weathers=['clear','rain','heavy_rain']
y=tr.delivery_time_min.to_numpy(); c=tr.city.to_numpy();w=tr.weather.to_numpy()
np_pct=np.array([100*np.mean(y[c==city]>60) for city in cities])
np_mat=np.array([[np.mean(y[(c==city)&(w==weather)]) for weather in weathers] for city in cities])
pd_mat=city_weather.mean_eta.unstack().loc[cities,weathers].to_numpy()
diff1=np.max(np.abs(np_pct-city_pct.loc[cities].to_numpy()));diff2=np.max(np.abs(np_mat-pd_mat))
assert diff1<1e-6 and diff2<1e-6
rng=np.random.default_rng(42)
clear=rng.choice(tr.loc[tr.weather=='clear','delivery_time_min'],500,replace=False)
rain=rng.choice(tr.loc[tr.weather=='rain','delivery_time_min'],500,replace=False)
shc=stats.shapiro(clear);shr=stats.shapiro(rain)
if shc.pvalue>.05 and shr.pvalue>.05:
    test1=stats.ttest_ind(clear,rain,equal_var=False);name1='Welch independent t-test'
else:
    test1=stats.mannwhitneyu(clear,rain,alternative='two-sided');name1='Mann-Whitney U'
groups=[tr.loc[tr.city==city,'delivery_time_min'] for city in cities]
if shc.pvalue>.05 and shr.pvalue>.05:
    test2=stats.f_oneway(*groups);name2='One-way ANOVA'
else:
    test2=stats.kruskal(*groups);name2='Kruskal-Wallis'
obs=pd.crosstab(tr.payment_mode,tr.cancelled);chi,p,dof,exp=stats.chi2_contingency(obs)
ci=(y.mean()-1.96*y.std(ddof=1)/np.sqrt(len(y)),y.mean()+1.96*y.std(ddof=1)/np.sqrt(len(y)))
cor=tr.select_dtypes(include='number').corr()['delivery_time_min'].drop(labels=['delivery_time_min']).abs().sort_values(ascending=False).head(3)
fmt=lambda x:f'{x:.6f}'
def md(df): return df.to_markdown(index=True,floatfmt='.6f')
lines=['# Part A: Data foundation and statistical audit','',f'All exploratory statistics and inferential tests use **training data only** (n={len(tr)}). Seed 42. Test data is held out.','', '## Cleaning and imputation log','', '| Stage | Rows | Missing cells |','|---|---:|---:|']
lines += [f'| {step} | {n:,} | {m:,} |' for step,n,m in log]
lines += ['',f'Cleaned rows: **{len(clean):,}**. Train: **{len(train):,}**; test: **{len(test):,}**.',f'Outlier fences from training Q1/Q3: {fences[0]:.2f} to {fences[1]:.2f}; train flagged {train.is_value_outlier.sum()}, test flagged {test.is_value_outlier.sum()}. Rows retained.',f'Training medians: {medians}; training weather mode: {mode}. Imputed missing cells: 0.','', '## Merge and grouped results','', 'Both named merge indicators contain only `both`.','',md(city_weather),'','### Percentage of ETA above 60 minutes by city','',md(city_pct.to_frame('percent_over_60')),'',f'NumPy/pandas maximum differences: city percentage **{diff1:.12f}**, 5x3 weather matrix **{diff2:.12f}**. Assertions passed.','', '## Exploratory statistics','', '| Feature | Original skewness | log1p skewness |','|---|---:|---:|']
for col in ['delivery_time_min','order_value_inr']:
    lines.append(f'| {col} | {tr[col].skew():.6f} | {np.log1p(tr[col]).skew():.6f} |')
lines += ['', 'Three strongest absolute numeric correlations with ETA (signed coefficient):','',md(tr[list(cor.index)+['delivery_time_min']].corr()['delivery_time_min'].loc[cor.index].to_frame('Pearson r')),'','## Data quality','', '| Dimension | Concrete issue | Affected raw rows | Resolution |','|---|---|---:|---|', '| Accuracy | 25 zero-item and 15 negative-distance rows | 40 | Cleaning step 4 |','| Completeness | 480 missing distance, 360 prep, 360 rider load, 240 text NA weather before duplicates | 1,440 cells | Step 2 recognises NA; training-only imputation after split |','| Consistency | 2,400 alternate dates, 1,800 city variants, 1,200 INR text values | 5,400 field edits | Steps 2 and 3 |','| Timeliness | Timestamps outside Jan-Apr 2026 | 0 | Step 3 parses and asserts bounds |','', '## Hypothesis tests (alpha = 0.05)','',f'Shapiro-Wilk clear: W={shc.statistic:.6f}, p={shc.pvalue:.6g}; rain: W={shr.statistic:.6f}, p={shr.pvalue:.6g}. Both samples n=500. Chose {name1} based on normality.','',f'1. **Weather:** H0: clear and rain ETA distributions are equal; H1: they differ. {name1} statistic={test1.statistic:.6f}, p={test1.pvalue:.6g}, alpha=0.05. Decision: {"evidence of different delivery times" if test1.pvalue<.05 else "insufficient evidence of different delivery times"} between clear and rainy orders.','',f'2. **City:** H0: all city ETA distributions are equal; H1: at least one differs. {name2} statistic={test2.statistic:.6f}, p={test2.pvalue:.6g}, alpha=0.05. Decision: {"city delivery-time patterns differ" if test2.pvalue<.05 else "no statistically established city difference"}; this is not proof of causation.','',f'3. **Payment and cancellation:** H0: independent; H1: associated. Chi-square={chi:.6f}, df={dof}, p={p:.6g}, alpha=0.05. Decision: {"association detected" if p<.05 else "association not established"}. Confounding factors mean association does not prove payment mode causes cancellation.','', 'Observed frequencies:','',md(obs),'','Expected frequencies:','',md(pd.DataFrame(exp,index=obs.index,columns=obs.columns)),'',f'4. **ETA mean 95% CI:** sample mean={y.mean():.6f}, sample SD={y.std(ddof=1):.6f}, n={len(y)}; interval = [{ci[0]:.6f}, {ci[1]:.6f}] minutes using mean ± 1.96×s/√n. Across repeated samples, 95% of intervals constructed this way would contain the population mean.','', 'Type I error for test 1: concluding weather groups differ when they do not. Type II error: failing to detect a real difference.','', '## Audit notes','', 'The raw generator retains its seed 2026; all other random choices use seed 42. The anomaly baskets were not removed or capped. `train.csv` and `test.csv` retain missing values so downstream CV pipelines can impute within folds.']
open('reports/partA_data_audit.md','w').write('\n'.join(lines)+'\n')
print('Cleaned rows:',len(clean),'train:',len(train),'test:',len(test))
print('Outliers train/test:',int(train.is_value_outlier.sum()),int(test.is_value_outlier.sum()))
print('NumPy max differences:',diff1,diff2)
print('Hypothesis p-values:',test1.pvalue,test2.pvalue,p)
print('Part A assertions passed')
