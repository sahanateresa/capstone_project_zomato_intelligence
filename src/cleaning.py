"""Leakage-safe cleaning utilities. Caller handles reporting and persistence."""
import numpy as np
import pandas as pd
MISSING = ['distance_km','prep_time_min','rider_load','weather']
def missing_count(df):
    return int(df[MISSING].isna().sum().sum())
def clean_orders(df):
    log=[('Raw',len(df),missing_count(df))]
    df=df.drop_duplicates().copy()
    log.append(('1. Remove exact duplicates',len(df),missing_count(df)))
    df['city']=df['city'].str.strip().str.title().replace({'Bangalore':'Bengaluru'})
    df['weather']=df['weather'].str.strip().replace({'NA':np.nan})
    log.append(('2. Standardise strings',len(df),missing_count(df)))
    df['order_value_inr']=pd.to_numeric(df['order_value_inr'].astype(str).str.replace(r'INR\s*|,','',regex=True),errors='raise')
    raw=df['order_ts'].astype(str)
    yearfirst=raw.str.match(r'^\d{4}-')
    parsed=pd.Series(pd.NaT,index=df.index,dtype='datetime64[ns]')
    parsed.loc[yearfirst]=pd.to_datetime(raw.loc[yearfirst],format='%Y-%m-%d %H:%M',errors='raise')
    parsed.loc[~yearfirst]=pd.to_datetime(raw.loc[~yearfirst],format='%d/%m/%Y %H:%M',errors='raise')
    df['order_ts']=parsed
    log.append(('3. Correct types',len(df),missing_count(df)))
    df=df.loc[(df['items']>=1)&(df['distance_km'].isna()|(df['distance_km']>0))].copy()
    log.append(('4. Remove impossible values',len(df),missing_count(df)))
    assert not df.duplicated().any()
    assert set(df.city)=={'Bengaluru','Mumbai','Delhi','Hyderabad','Pune'}
    assert (df['items']>=1).all() and (df['distance_km'].dropna()>0).all()
    assert df.order_ts.notna().all() and df.order_ts.between('2026-01-01','2026-04-30 23:59').all()
    assert pd.api.types.is_numeric_dtype(df.order_value_inr)
    return df,log

def flag_outliers(train,test):
    q1,q3=train.order_value_inr.quantile([0.25,0.75]);iqr=q3-q1
    lower,upper=q1-1.5*iqr,q3+1.5*iqr
    outputs=[]
    for frame in (train,test):
        frame=frame.copy()
        frame['is_value_outlier']=(~frame.order_value_inr.between(lower,upper)).astype(int)
        outputs.append(frame)
    return *outputs,(float(lower),float(upper))

def impute_train_test(train,test):
    train=train.copy();test=test.copy()
    medians=train[['distance_km','prep_time_min','rider_load']].median()
    mode=train.weather.mode().iloc[0]
    for frame in (train,test):
        frame[list(medians.index)]=frame[list(medians.index)].fillna(medians)
        frame['weather']=frame.weather.fillna(mode)
        assert missing_count(frame)==0
    return train,test,medians.to_dict(),mode
