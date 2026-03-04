import numpy as np
import polars as pl
from features_gen import enhance_orderbook_features, feature_types, normalize_for_transformer
from utils import *
import os
import warnings
from qdata.core.dt import shift_n_td, get_td
import datetime as dt
import time
import joblib
from pymongo import MongoClient, DESCENDING

# warnings.filterwarnings('ignore')

import logging


import argparse
parser = argparse.ArgumentParser()

parser.add_argument('-sdate',help='starting date',default=str(dt.datetime.now().date()))
parser.add_argument('-edate',help='ending date',default=str(dt.datetime.now().date()))
parser.add_argument('-ob_l2_snapshot_path', help='data path', default='/data/AA/dump_5m/ob_l2/symbol_snapshot/')
parser.add_argument('-terms_path',help='terms path',default='/root/AA/AAA1/features/AAA_feature_selected_2020_2023.npy')
parser.add_argument('-model_path',help='model save path',default='/root/AA/AAA1/models/AAA1_T1d_20250707')
parser.add_argument('-alpha_path', help='alpha save path', default='/data/live/alpha/AAA1/')
parser.add_argument('-features_save_path', help='features save path', default='/data/live/AAA_features/')

parser.add_argument('-mode', help='running mode',choices=['prod','dev'], default='dev')

def mongo_auth(dbname,user,passcode):
    db = MongoClient('172.19.35.239', 2717, connectTimeoutMS=10000, connect=False)
    db[dbname].authenticate(user, passcode, mechanism='SCRAM-SHA-1')
    return db[dbname]



if __name__ == "__main__":
    args = parser.parse_args()
    path = args.ob_l2_snapshot_path
    sdate = dt.date.fromisoformat(args.sdate)
    edate = dt.date.fromisoformat(args.edate)
    terms_path = args.terms_path
    model_path = args.model_path
    alpha_path = args.alpha_path
    mode = args.mode
    alpha_name = 'AAA1'
    features_save_path = args.features_save_path
    Path(alpha_path).mkdir(parents=True,exist_ok=True)
    Path(features_save_path).mkdir(parents=True, exist_ok=True)

    
    itvls = get_itvls()
    columns = [f'uAskPrice{i}' for i in range(1,11)] + [f'uAskVol{i}' for i in range(1,11)] + [f'uBidPrice{i}' for i in range(1,11)] + [f'uBidVol{i}' for i in range(1,11)]
    features = feature_types['price'] + feature_types['ratio'] + feature_types['volume'] + feature_types['cat']
    features_selected = np.load(terms_path).flatten().tolist()
    model = joblib.load(model_path)
    rename_dict = {}
    for i in range(1,11):
        rename_dict[f'uAskPrice{i}'] = f'a{i}_p'
        rename_dict[f'uAskVol{i}'] = f'a{i}_v'
        rename_dict[f'uBidPrice{i}'] = f'b{i}_p'
        rename_dict[f'uBidVol{i}'] = f'b{i}_v'
    rename_dict['snapshot_time'] = 'timestamp'
    tdates = get_td(sdate, edate).to_numpy().flatten().tolist()
    db = mongo_auth('alpha','alpha','Wq1@db')
    for tdt in tdates:
        start_tdt = shift_n_td(tdt,2)
        
        if mode == 'dev':
            t = read_snapshot_data(path=path, start=dt.datetime.combine(start_tdt, dt.time(9,25,0)), end=dt.datetime.combine(shift_n_td(tdt,1), dt.time(15,31,0)), warm_up=True, columns=['nTime','code']+columns).rename(rename_dict)

            
            t = t.with_columns(
                    (pl.when(pl.col(f'a{i}_p')<1e-4).then(np.inf).otherwise(pl.col(f'a{i}_p')/1e4).cast(pl.Float32).alias(f'a{i}_p') for i in range(1,11))
                    )
            t = t.with_columns(
                    (pl.when(pl.col(f'b{i}_p')<1e-4).then(-np.inf).otherwise(pl.col(f'b{i}_p')/1e4).cast(pl.Float32).alias(f'b{i}_p') for i in range(1,11))
                    )
            
            t = t.with_columns(
                pl.col(col).cast(pl.Int64) for col in [f'a{i}_v' for i in range(1,11)] + [f'b{i}_v' for i in range(1,11)]
            )

            t = t.with_columns(
                ('00000'+pl.col('code')).str.slice(-6).alias('code')
            )
            t = t.filter(pl.col('code').str.starts_with('30')|pl.col('code').str.starts_with('0')|pl.col('code').str.starts_with('6'))
            t = t.sort(by=['timestamp','code'])
            itvls_generated = [dt.datetime.fromisoformat(i.split('.')[0]).time() for i in os.listdir(alpha_path) if str(tdt) in i]
            
            for tpt in itvls:
                # itvl = get_current_itvl(dt.datetime.now().time(), itvls)
                itvl = get_current_itvl(dt.datetime.combine(tdt, tpt), itvls)
                if itvl in itvls_generated:
                    logging.info(f'{itvl} alpha has already generated skip')
                    continue
                logging.info(f'now is {itvl}')
                if itvl == dt.time(11,30,0):
                    load_itvl = dt.time(11,31,0)
                elif itvl == dt.time(15,0,0):
                    load_itvl = dt.time(15,1,0)
                elif itvl == dt.time(9,30,0):
                    load_itvl = dt.time(9,26,0)
                else:
                    load_itvl = itvl
                try:
                    t_add = read_snapshot_data(path=path, start=dt.datetime.combine(start_tdt, dt.time(9,25,0)), end=dt.datetime.combine(tdt, load_itvl), warm_up=False, columns=['nTime','code']+columns).rename(rename_dict)

                    t_add = t_add.with_columns(
                            (pl.when(pl.col(f'a{i}_p')<1e-4).then(np.inf).otherwise(pl.col(f'a{i}_p')/1e4).cast(pl.Float32).alias(f'a{i}_p') for i in range(1,11))
                            )
                    t_add = t_add.with_columns(
                            (pl.when(pl.col(f'b{i}_p')<1e-4).then(-np.inf).otherwise(pl.col(f'b{i}_p')/1e4).cast(pl.Float32).alias(f'b{i}_p') for i in range(1,11))
                            )
                    t_add = t_add.with_columns(
                        pl.col(col).cast(pl.Int64) for col in [f'a{i}_v' for i in range(1,11)] + [f'b{i}_v' for i in range(1,11)]
                    )
                    t_add = t_add.with_columns(
                        ('00000'+pl.col('code')).str.slice(-6).alias('code')
                    )
                    t_add = t_add.filter(pl.col('code').str.starts_with('30')|pl.col('code').str.starts_with('0')|pl.col('code').str.starts_with('6'))

                    t= pl.concat([t,t_add])

                    t= t.sort(by=['timestamp','code'])
                    logging.info(f'files for {tdt} {itvl} loaded')
                except:
                    logging.error(f'files for {tdt} {itvl} not ready')
                    time.sleep(1.0)
                    continue
                
                logging.info(f'generating factors ')
                temp = enhance_orderbook_features(t,n_levels=10)
                all_features = [i for i in features if i in temp.columns]
                temp = temp.select(['code','timestamp','date']+all_features)

                temp = temp.with_columns(
                    pl.when(pl.col(i).is_infinite() | pl.col(i).is_nan()).then(None).otherwise(pl.col(i)).alias(i) for i in all_features
                )

                temp = normalize_for_transformer(temp,feature_types=feature_types, features=all_features)
                temp = temp.filter(pl.col('timestamp') == dt.datetime.combine(tdt, itvl))
                
                temp = temp.with_columns(
                    pl.when(pl.col(i).is_infinite() | pl.col(i).is_nan() | pl.col(i).is_null()).then(0.0).otherwise(pl.col(i)).cast(pl.Float32).alias(i) for i in all_features
                )

                logging.info(f'factors generated')
                X_ = temp.select(features_selected).to_numpy()
                preds = model.predict(X_)
                alpha = temp.select(['code','timestamp']).with_columns(
                    pl.lit(preds).alias(f'alpha_T1_{alpha_name}')
                )

                alpha = alpha.rename({'timestamp':'datetime'})
                alpha.write_parquet(os.path.join(alpha_path,str(dt.datetime.combine(tdt,itvl))+'.parquet'))
                logging.info(f'alpha saved for {tdt} {itvl}')
                temp.write_parquet(os.path.join(features_save_path,str(dt.datetime.combine(tdt,itvl))+'.parquet'))
                logging.info(f'features saved for {tdt} {itvl}')
                itvls_generated.append(itvl)
        elif mode == 'prod':
            logging.basicConfig(
                level=logging.INFO,  # 设置日志级别
                format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",  # 日志格式
                handlers=[
                    logging.FileHandler(f"prod_{tdt}.log"),  # 输出到文件
                    logging.StreamHandler()          # 输出到控制台
                ]
            )
            logger = logging.getLogger(__name__) 
            t = read_snapshot_data(path=path, start=dt.datetime.combine(start_tdt, dt.time(9,25,0)), end=dt.datetime.combine(tdt, dt.time(15,31,0)), warm_up=True, columns=['nTime','code']+columns).rename(rename_dict)
            t = t.with_columns(
                    (pl.when(pl.col(f'a{i}_p')<1e-4).then(np.inf).otherwise(pl.col(f'a{i}_p')/1e4).cast(pl.Float32).alias(f'a{i}_p') for i in range(1,11))
                    )
            t = t.with_columns(
                    (pl.when(pl.col(f'b{i}_p')<1e-4).then(-np.inf).otherwise(pl.col(f'b{i}_p')/1e4).cast(pl.Float32).alias(f'b{i}_p') for i in range(1,11))
                    )
            t = t.with_columns(
                    pl.col(col).cast(pl.Int64) for col in [f'a{i}_v' for i in range(1,11)] + [f'b{i}_v' for i in range(1,11)]
                    )
            t = t.with_columns(
                ('00000'+pl.col('code')).str.slice(-6).alias('code')
            )
            t = t.filter(pl.col('code').str.starts_with('30')|pl.col('code').str.starts_with('0')|pl.col('code').str.starts_with('6'))
            t = t.sort(by=['timestamp','code'])
            itvls_generated = [dt.datetime.fromisoformat(i.split('.')[0]).time() for i in os.listdir(alpha_path) if str(tdt) in i]
            while dt.datetime.now().time()<dt.time(15,5):
                itvl = get_current_itvl(dt.datetime.now().time(), itvls)
                if itvl in itvls_generated:
                    logging.info(f'{itvl} alpha has already generated skip')
                    time.sleep(1.0)
                    continue
                logging.info(f'now is {itvl}')
                
                if itvl == dt.time(11,30,0):
                    load_itvl = dt.time(11,31,0)
                elif itvl == dt.time(15,0,0):
                    load_itvl = dt.time(15,1,0)
                elif itvl == dt.time(9,30,0):
                    load_itvl = dt.time(9,26,0)
                else:
                    load_itvl = itvl
                try:
                    t_add = read_snapshot_data(path=path, start=dt.datetime.combine(start_tdt, dt.time(9,25,0)), end=dt.datetime.combine(tdt, load_itvl), warm_up=False, columns=['nTime','code']+columns).rename(rename_dict)

                    t_add = t_add.with_columns(
                            (pl.when(pl.col(f'a{i}_p')<1e-4).then(np.inf).otherwise(pl.col(f'a{i}_p')/1e4).cast(pl.Float32).alias(f'a{i}_p') for i in range(1,11))
                            )
                    t_add = t_add.with_columns(
                            (pl.when(pl.col(f'b{i}_p')<1e-4).then(-np.inf).otherwise(pl.col(f'b{i}_p')/1e4).cast(pl.Float32).alias(f'b{i}_p') for i in range(1,11))
                            )
                    t_add = t_add.with_columns(
                                pl.col(col).cast(pl.Int64) for col in [f'a{i}_v' for i in range(1,11)] + [f'b{i}_v' for i in range(1,11)]
                            )
                    t_add = t_add.with_columns(
                        ('00000'+pl.col('code')).str.slice(-6).alias('code')
                    )
                    t_add = t_add.filter(pl.col('code').str.starts_with('30')|pl.col('code').str.starts_with('0')|pl.col('code').str.starts_with('6'))

                    t= pl.concat([t,t_add])

                    t= t.sort(by=['timestamp','code'])
                    logging.info(f'files for {tdt} {itvl} loaded')
                except:
                    logging.error(f'files for {tdt} {itvl} not ready')
                    time.sleep(1.0)
                    continue

                logging.info(f'generating factors ')
                temp = enhance_orderbook_features(t,n_levels=10)
                all_features = [i for i in features if i in temp.columns]
                temp = temp.select(['code','timestamp','date']+all_features)

                temp = temp.with_columns(
                    pl.when(pl.col(i).is_infinite() | pl.col(i).is_nan()).then(None).otherwise(pl.col(i)).alias(i) for i in all_features
                )

                temp = normalize_for_transformer(temp,feature_types=feature_types, features=all_features)
                temp = temp.filter(pl.col('timestamp') == dt.datetime.combine(tdt, itvl))
                
                temp = temp.with_columns(
                    pl.when(pl.col(i).is_infinite() | pl.col(i).is_nan() | pl.col(i).is_null()).then(0.0).otherwise(pl.col(i)).cast(pl.Float32).alias(i) for i in all_features
                )

                logging.info(f'factors generated')
                X_ = temp.select(features_selected).to_numpy()
                preds = model.predict(X_)
                alpha = temp.select(['code','timestamp']).with_columns(
                    pl.lit(preds).alias(f'alpha_T1_{alpha_name}')
                )

                alpha = alpha.rename({'timestamp':'datetime'})
                db[alpha_name].insert_many(alpha.to_pandas().to_dict('records'))
                alpha.write_parquet(os.path.join(alpha_path,str(dt.datetime.combine(tdt,itvl))+'.parquet'))
                logging.info(f'alpha saved for {tdt} {itvl}')
                temp.write_parquet(os.path.join(features_save_path,str(dt.datetime.combine(tdt,itvl))+'.parquet'))
                logging.info(f'features saved for {tdt} {itvl}')
                itvls_generated.append(itvl)







