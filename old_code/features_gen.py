"""
Order Book L2 特征工程模块
可以直接集成到现有的训练pipeline中
"""

import numpy as np
import polars as pl
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import warnings
from scipy import stats
from qutils import files
from qdata.core.dt import get_td, shift_n_td
import datetime as dt
warnings.filterwarnings('ignore')


feature_types = {
    'price': ['mid_price','spread','microprice','multi_microprice','mid_price_ma6','mid_price_std6','mid_price_max6','mid_price_min6',
              'mid_price_ma12','mid_price_std12','mid_price_max12','mid_price_min12','mid_price_ma24','mid_price_std24','mid_price_max24','mid_price_min24','mid_price_ma49','mid_price_std49',
              'mid_price_max49','mid_price_min49',
              # 'mid_price_ma98','mid_price_std98','mid_price_max98','mid_price_min98','mid_price_ma245','mid_price_std245','mid_price_max245','mid_price_min245',
              'mid_price_momentum1','mid_price_momentum6','mid_price_momentum12','mid_price_momentum24','mid_price_momentum49','mid_price_intraday_high','mid_price_intraday_low',
              'spread_ma6','spread_std6','spread_max6','spread_min6',
              'spread_ma12','spread_std12','spread_max12','spread_min12',
              'spread_ma24','spread_std24','spread_max24','spread_min24',
              'spread_ma49','spread_std49','spread_max49','spread_min49',
              # 'spread_ma98','spread_std98','spread_max98','spread_min98',
              # 'spread_ma245','spread_std245','spread_max245','spread_min245',
              'spread_momentum1','spread_momentum6','spread_momentum12','spread_momentum24','spread_momentum49',
              'spread_intraday_high','spread_intraday_low',
              'microprice_ma6', 'microprice_std6', 'microprice_max6', 'microprice_min6',
                'microprice_ma12', 'microprice_std12', 'microprice_max12', 'microprice_min12',
                'microprice_ma24', 'microprice_std24', 'microprice_max24', 'microprice_min24',
                'microprice_ma49', 'microprice_std49', 'microprice_max49', 'microprice_min49',
                # 'microprice_ma98', 'microprice_std98', 'microprice_max98', 'microprice_min98',
                # 'microprice_ma245', 'microprice_std245', 'microprice_max245', 'microprice_min245',
                'microprice_momentum1', 'microprice_momentum6', 'microprice_momentum12', 
                'microprice_momentum24', 'microprice_momentum49',
                'microprice_intraday_high', 'microprice_intraday_low',
                'pressure_ratio_ma6', 'pressure_ratio_std6', 'pressure_ratio_max6', 'pressure_ratio_min6',
   'pressure_ratio_ma12', 'pressure_ratio_std12', 'pressure_ratio_max12', 'pressure_ratio_min12',
   'pressure_ratio_ma24', 'pressure_ratio_std24', 'pressure_ratio_max24', 'pressure_ratio_min24',
   'pressure_ratio_ma49', 'pressure_ratio_std49', 'pressure_ratio_max49', 'pressure_ratio_min49',
  #  'pressure_ratio_ma98', 'pressure_ratio_std98', 'pressure_ratio_max98', 'pressure_ratio_min98',
  #  'pressure_ratio_ma245', 'pressure_ratio_std245', 'pressure_ratio_max245', 'pressure_ratio_min245',
   'pressure_ratio_momentum1', 'pressure_ratio_momentum6', 'pressure_ratio_momentum12',
   'pressure_ratio_momentum24', 'pressure_ratio_momentum49',
   'pressure_ratio_intraday_high', 'pressure_ratio_intraday_low','high_6','low_6','high_12','low_12','high_24','low_24','high_49','low_49',
              ],
    'ratio': ['obi_1','obi_3','obi_5','weighted_obi','b_depth_0','b_depth_1','b_depth_2','a_depth_0','a_depth_1','a_depth_2','b_vol_cv','b_wall_ratio','b_wall_position',
              'b_concentration','b_gap_regularity','liquidity_ratio','mid_price_cv6','mid_price_position6','mid_price_cv12','mid_price_position12','mid_price_cv24','mid_price_position24',
              'mid_price_cv49','mid_price_position49','mid_price_return1','mid_price_return6','mid_price_return12',
              'mid_price_return24','mid_price_return49','mid_price_intraday_return','mid_price_intraday_position',
              'spread_cv6','spread_postion6',
              'spread_cv12','spread_postion12',
              'spread_cv24','spread_postion24',
              'spread_cv49','spread_postion49',
              # 'spread_cv98','spread_postion98',
              # 'spread_cv245','spread_postion245',
              'spread_return1','spread_return6','spread_return12','spread_return24','spread_return49','spread_intraday_return','spread_intraday_position',
              'obi_1_ma6', 'obi_1_std6', 'obi_1_max6', 'obi_1_min6', 'obi_1_cv6', 'obi_1_position6',
            'obi_1_ma12', 'obi_1_std12', 'obi_1_max12', 'obi_1_min12', 'obi_1_cv12', 'obi_1_position12',
            'obi_1_ma24', 'obi_1_std24', 'obi_1_max24', 'obi_1_min24', 'obi_1_cv24', 'obi_1_position24',
            'obi_1_ma49', 'obi_1_std49', 'obi_1_max49', 'obi_1_min49', 'obi_1_cv49', 'obi_1_position49',
            # 'obi_1_ma98', 'obi_1_std98', 'obi_1_max98', 'obi_1_min98', 'obi_1_cv98', 'obi_1_position98',
            # 'obi_1_ma245', 'obi_1_std245', 'obi_1_max245', 'obi_1_min245', 'obi_1_cv245', 'obi_1_position245',
            'obi_1_momentum1', 'obi_1_return1',
            'obi_1_momentum6', 'obi_1_return6',
            'obi_1_momentum12', 'obi_1_return12',
            'obi_1_momentum24', 'obi_1_return24',
            'obi_1_momentum49', 'obi_1_return49',
            'obi_1_intraday_return', 'obi_1_intraday_high', 'obi_1_intraday_low', 'obi_1_intraday_position',
            'microprice_cv6', 'microprice_position6',
            'microprice_cv12', 'microprice_position12',
            'microprice_cv24', 'microprice_position24',
            'microprice_cv49', 'microprice_position49',
            # 'microprice_cv98', 'microprice_position98',
            # 'microprice_cv245', 'microprice_position245',
            'microprice_return1', 'microprice_return6', 'microprice_return12',
            'microprice_return24', 'microprice_return49',
            'microprice_intraday_return', 'microprice_intraday_position',
            'pressure_ratio_cv6', 'pressure_ratio_position6',
   'pressure_ratio_cv12', 'pressure_ratio_position12',
   'pressure_ratio_cv24', 'pressure_ratio_position24',
   'pressure_ratio_cv49', 'pressure_ratio_position49',
  #  'pressure_ratio_cv98', 'pressure_ratio_position98',
  #  'pressure_ratio_cv245', 'pressure_ratio_position245',
   'pressure_ratio_return1', 'pressure_ratio_return6', 'pressure_ratio_return12',
   'pressure_ratio_return24', 'pressure_ratio_return49',
   'pressure_ratio_intraday_return', 'pressure_ratio_intraday_position',
   'instant_liquidity_cv6', 'instant_liquidity_position6',
   'instant_liquidity_cv12', 'instant_liquidity_position12',
   'instant_liquidity_cv24', 'instant_liquidity_position24',
   'instant_liquidity_cv49', 'instant_liquidity_position49',
  #  'instant_liquidity_cv98', 'instant_liquidity_position98',
  #  'instant_liquidity_cv245', 'instant_liquidity_position245',
   'instant_liquidity_return1', 'instant_liquidity_return6', 'instant_liquidity_return12',
   'instant_liquidity_return24', 'instant_liquidity_return49',
   'instant_liquidity_intraday_return', 'instant_liquidity_intraday_position',
   'weighted_obi_1_ma6', 'weighted_obi_1_std6', 'weighted_obi_1_max6', 'weighted_obi_1_min6', 'weighted_obi_1_cv6', 'weighted_obi_1_position6',
   'weighted_obi_1_ma12', 'weighted_obi_1_std12', 'weighted_obi_1_max12', 'weighted_obi_1_min12', 'weighted_obi_1_cv12', 'weighted_obi_1_position12',
   'weighted_obi_1_ma24', 'weighted_obi_1_std24', 'weighted_obi_1_max24', 'weighted_obi_1_min24', 'weighted_obi_1_cv24', 'weighted_obi_1_position24',
   'weighted_obi_1_ma49', 'weighted_obi_1_std49', 'weighted_obi_1_max49', 'weighted_obi_1_min49', 'weighted_obi_1_cv49', 'weighted_obi_1_position49',
  #  'weighted_obi_1_ma98', 'weighted_obi_1_std98', 'weighted_obi_1_max98', 'weighted_obi_1_min98', 'weighted_obi_1_cv98', 'weighted_obi_1_position98',
  #  'weighted_obi_1_ma245', 'weighted_obi_1_std245', 'weighted_obi_1_max245', 'weighted_obi_1_min245', 'weighted_obi_1_cv245', 'weighted_obi_1_position245',
   'weighted_obi_1_momentum1', 'weighted_obi_1_return1',
   'weighted_obi_1_momentum6', 'weighted_obi_1_return6',
   'weighted_obi_1_momentum12', 'weighted_obi_1_return12',
   'weighted_obi_1_momentum24', 'weighted_obi_1_return24',
   'weighted_obi_1_momentum49', 'weighted_obi_1_return49',
   'weighted_obi_1_intraday_return', 'weighted_obi_1_intraday_high', 'weighted_obi_1_intraday_low', 'weighted_obi_1_intraday_position',
   'b_vol_mean_cv6', 'b_vol_mean_position6',
   'b_vol_mean_cv12', 'b_vol_mean_position12',
   'b_vol_mean_cv24', 'b_vol_mean_position24',
   'b_vol_mean_cv49', 'b_vol_mean_position49',
  #  'b_vol_mean_cv98', 'b_vol_mean_position98',
  #  'b_vol_mean_cv245', 'b_vol_mean_position245',
   'b_vol_mean_return1', 'b_vol_mean_return6', 'b_vol_mean_return12',
   'b_vol_mean_return24', 'b_vol_mean_return49',
   'b_vol_mean_intraday_return', 'b_vol_mean_intraday_position',
   'a_vol_mean_cv6', 'a_vol_mean_position6',
   'a_vol_mean_cv12', 'a_vol_mean_position12',
   'a_vol_mean_cv24', 'a_vol_mean_position24',
   'a_vol_mean_cv49', 'a_vol_mean_position49',
  #  'a_vol_mean_cv98', 'a_vol_mean_position98',
  #  'a_vol_mean_cv245', 'a_vol_mean_position245',
   'a_vol_mean_return1', 'a_vol_mean_return6', 'a_vol_mean_return12',
   'a_vol_mean_return24', 'a_vol_mean_return49',
   'a_vol_mean_intraday_return', 'a_vol_mean_intraday_position',
   'obi_1_open_mean',
 'obi_1_close_mean',
 'obi_1_open_close_ratio',
 'weighted_obi_open_mean',
 'weighted_obi_close_mean',
 'weighted_obi_open_close_ratio',
 'pressure_ratio_open_mean',
 'pressure_ratio_close_mean',
 'pressure_ratio_open_close_ratio',
 'spread_pct_open_mean',
 'spread_pct_close_mean',
 'spread_pct_open_close_ratio',
   'spread_zscore',
   'obi_change',
   'obi_change_std','open_gap'
   'b_flow_ratio_l1','b_flow_ratio_l3','b_flow_ratio_l5',
   'a_flow_ratio_l1','a_flow_ratio_l3','a_flow_ratio_l5',
    'flow_imbalance_l1','flow_imbalance_l3','flow_imbalance_l5',
    'flow_imbalance_l1_ma6','flow_imbalance_l1_ma12','flow_imbalance_l1_ma24','flow_imbalance_l1_ma49',
'flow_imbalance_l3_ma6','flow_imbalance_l3_ma12','flow_imbalance_l3_ma24','flow_imbalance_l3_ma49',
'flow_imbalance_l5_ma6','flow_imbalance_l5_ma12','flow_imbalance_l5_ma24','flow_imbalance_l5_ma49',

              ],
    'volume': ['b_vol_mean','a_vol_mean','a_vol_cv','a_wall_ratio','a_wall_position',
              'a_concentration','a_gap_regularity','pressure_ratio','instant_liquidity','deep_liquidity','bid_pressure','ask_pressure',
              'instant_liquidity_ma6', 'instant_liquidity_std6', 'instant_liquidity_max6', 'instant_liquidity_min6',
   'instant_liquidity_ma12', 'instant_liquidity_std12', 'instant_liquidity_max12', 'instant_liquidity_min12',
   'instant_liquidity_ma24', 'instant_liquidity_std24', 'instant_liquidity_max24', 'instant_liquidity_min24',
   'instant_liquidity_ma49', 'instant_liquidity_std49', 'instant_liquidity_max49', 'instant_liquidity_min49',
  #  'instant_liquidity_ma98', 'instant_liquidity_std98', 'instant_liquidity_max98', 'instant_liquidity_min98',
  #  'instant_liquidity_ma245', 'instant_liquidity_std245', 'instant_liquidity_max245', 'instant_liquidity_min245',
   'instant_liquidity_momentum1', 'instant_liquidity_momentum6', 'instant_liquidity_momentum12',
   'instant_liquidity_momentum24', 'instant_liquidity_momentum49',
   'instant_liquidity_intraday_high', 'instant_liquidity_intraday_low',
   'b_vol_mean_ma6', 'b_vol_mean_std6', 'b_vol_mean_max6', 'b_vol_mean_min6',
   'b_vol_mean_ma12', 'b_vol_mean_std12', 'b_vol_mean_max12', 'b_vol_mean_min12',
   'b_vol_mean_ma24', 'b_vol_mean_std24', 'b_vol_mean_max24', 'b_vol_mean_min24',
   'b_vol_mean_ma49', 'b_vol_mean_std49', 'b_vol_mean_max49', 'b_vol_mean_min49',
  #  'b_vol_mean_ma98', 'b_vol_mean_std98', 'b_vol_mean_max98', 'b_vol_mean_min98',
  #  'b_vol_mean_ma245', 'b_vol_mean_std245', 'b_vol_mean_max245', 'b_vol_mean_min245',
   'b_vol_mean_momentum1', 'b_vol_mean_momentum6', 'b_vol_mean_momentum12',
   'b_vol_mean_momentum24', 'b_vol_mean_momentum49',
   'b_vol_mean_intraday_high', 'b_vol_mean_intraday_low',
   'a_vol_mean_ma6', 'a_vol_mean_std6', 'a_vol_mean_max6', 'a_vol_mean_min6',
   'a_vol_mean_ma12', 'a_vol_mean_std12', 'a_vol_mean_max12', 'a_vol_mean_min12',
   'a_vol_mean_ma24', 'a_vol_mean_std24', 'a_vol_mean_max24', 'a_vol_mean_min24',
   'a_vol_mean_ma49', 'a_vol_mean_std49', 'a_vol_mean_max49', 'a_vol_mean_min49',
  #  'a_vol_mean_ma98', 'a_vol_mean_std98', 'a_vol_mean_max98', 'a_vol_mean_min98',
  #  'a_vol_mean_ma245', 'a_vol_mean_std245', 'a_vol_mean_max245', 'a_vol_mean_min245',
   'a_vol_mean_momentum1', 'a_vol_mean_momentum6', 'a_vol_mean_momentum12',
   'a_vol_mean_momentum24', 'a_vol_mean_momentum49',
   'a_vol_mean_intraday_high', 'a_vol_mean_intraday_low',
   'b_vol_q90','b_vol_q95','b_vol_q99','a_vol_q90','a_vol_q95','a_vol_q99','b1_v_change','b_inflow_l1','b_outflow_l1',
 'b_netflow_l1','b3_v_change','b_inflow_l3','b_outflow_l3',
 'b_netflow_l3','b5_v_change','b_inflow_l5','b_outflow_l5',
 'a1_v_change','a_inflow_l1','a_outflow_l1',
 'a_netflow_l1','a3_v_change','a_inflow_l3','a_outflow_l3',
 'a_netflow_l3','a5_v_change','a_inflow_l5','a_outflow_l5',
 'a_netflow_l5','b_flow_momentum_l1_w6','a_flow_momentum_l1_w6','b_flow_momentum_l3_w6','a_flow_momentum_l3_w6','b_flow_momentum_l5_w6','a_flow_momentum_l5_w6',
 'b_flow_momentum_l1_w12','a_flow_momentum_l1_w12','b_flow_momentum_l3_w12','a_flow_momentum_l3_w12','b_flow_momentum_l5_w12','a_flow_momentum_l5_w12',
 'b_flow_momentum_l1_w24','a_flow_momentum_l1_w24','b_flow_momentum_l3_w24','a_flow_momentum_l3_w24','b_flow_momentum_l5_w24','a_flow_momentum_l5_w24',
 'b_flow_momentum_l1_w49','a_flow_momentum_l1_w49','b_flow_momentum_l3_w49','a_flow_momentum_l3_w49','b_flow_momentum_l5_w49','a_flow_momentum_l5_w49',
   ],
    'cat': [
            'is_open_30min',
 'is_morning_mid',
 'is_morning_close',
 'is_afternoon_open',
 'is_close_30min',
 'b_large_order_q90',
 'b_large_freq_q90_w6',
 'b_large_freq_q90_w12',
 'b_large_freq_q90_w24',
 'b_large_freq_q90_w49',
 'a_large_order_q90',
 'a_large_freq_q90_w6',
 'a_large_freq_q90_w12',
 'a_large_freq_q90_w24',
 'a_large_freq_q90_w49',
 'b_large_order_q95',
 'b_large_freq_q95_w6',
 'b_large_freq_q95_w12',
 'b_large_freq_q95_w24',
 'b_large_freq_q95_w49',
 'a_large_order_q95',
 'a_large_freq_q95_w6',
 'a_large_freq_q95_w12',
 'a_large_freq_q95_w24',
 'a_large_freq_q95_w49',
 'b_large_order_q99',
 'b_large_freq_q99_w6',
 'b_large_freq_q99_w12',
 'b_large_freq_q99_w24',
 'b_large_freq_q99_w49',
 'a_large_order_q99',
 'a_large_freq_q99_w6',
 'a_large_freq_q99_w12',
 'a_large_freq_q99_w24',
 'a_large_freq_q99_w49',
 'break_up_6',
 'break_down_6',
 'break_up_count_6',
 'break_down_count_6',
 'break_up_12',
 'break_down_12',
 'break_up_count_12',
 'break_down_count_12',
 'break_up_24',
 'break_down_24',
 'break_up_count_24',
 'break_down_count_24',
 'break_up_49',
 'break_down_49',
 'break_up_count_49',
 'break_down_count_49',
 'spread_shock',
 'spread_widen_shock',
 'spread_narrow_shock',
 'spread_shock_freq',
 'obi_shock',
 'obi_buy_shock',
 'obi_sell_shock',
 'obi_shock_freq',
 'gap_direction']
}


"""
Order Book L2 特征工程模块
可以直接集成到现有的训练pipeline中
"""

import numpy as np
import polars as pl
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import warnings
from scipy import stats

warnings.filterwarnings('ignore')



class OrderBookFeatureExtractor:
    """
    Order Book 特征提取器
    设计为可以直接在LoadData函数中调用
    """
    
    def __init__(self, n_levels: int = 10):
        self.n_levels = n_levels
        self.feature_names = []
        self.actual_levels = None
        
    def _detect_orderbook_columns(self, df: pl.DataFrame) -> int:
        """检测实际的订单簿档位数"""
        actual_levels = 0
        for i in range(1, 11):
            if f'b{i}_p' in df.columns and f'a{i}_p' in df.columns:
                actual_levels = i
            else:
                break
        return actual_levels
        
    def extract_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        从原始订单簿数据提取特征
        
        输入的df应该包含: a1_p, a1_v, ..., a10_p, a10_v, b1_p, b1_v, ..., b10_p, b10_v
        返回增加了新特征的DataFrame
        """
        # 检测实际档位数
        self.actual_levels = self._detect_orderbook_columns(df)
        if self.actual_levels == 0:
            raise ValueError("No order book columns found! Expected columns like 'b1_p', 'b1_v', 'a1_p', 'a1_v'...")
        
        print(f"Detected {self.actual_levels} levels of order book data")
        self.n_levels = min(self.n_levels, self.actual_levels)
        
        # 保存原始列
        original_cols = df.columns
        # 1. 计算基础特征
        df = self._add_basic_features(df)

        # 2. 计算OBI特征
        df = self._add_obi_features(df)

        # 3. 计算微观价格特征
        df = self._add_microprice_features(df)
        
        # 4. 计算订单簿深度特征
        df = self._add_depth_features(df)
        
        # 5. 计算订单簿形态特征
        df = self._add_shape_features(df)
        
        # 6. 计算压力指标
        df = self._add_pressure_features(df)

        # 7. 计算时序特征（需要按股票分组）
        df = self._add_temporal_features(df)
        
        # 记录新增的特征名
        self.feature_names = [col for col in df.columns if col not in original_cols]
        
        return df
    
    def _add_basic_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """添加基础特征"""
        # 中间价
        df = df.with_columns([
            ((pl.col('b1_p') + pl.col('a1_p')) / 2).alias('mid_price'),
            (pl.col('a1_p') - pl.col('b1_p')).alias('spread'),
            ((pl.col('a1_p') - pl.col('b1_p')) / ((pl.col('a1_p') + pl.col('b1_p')) / 2)).alias('spread_pct')
        ])
        
        return df
    
    def _add_obi_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """计算订单簿不平衡度特征"""
        # 不同层级的OBI
        for level in [1, 3, 5]:
            if level > self.n_levels:
                continue
                
            # 构建列名列表
            bid_cols = [f'b{i}_v' for i in range(1, level + 1) if f'b{i}_v' in df.columns]
            ask_cols = [f'a{i}_v' for i in range(1, level + 1) if f'a{i}_v' in df.columns]
            
            if not bid_cols or not ask_cols:
                continue
                
            bid_sum = pl.sum_horizontal(bid_cols)
            ask_sum = pl.sum_horizontal(ask_cols)
            total_sum = bid_sum + ask_sum
            
            obi = (bid_sum - ask_sum) / (total_sum + 1e-8)
            df = df.with_columns(obi.alias(f'obi_{level}'))
        
        # 加权OBI（距离加权）
        if 'mid_price' in df.columns:
            weighted_bid = pl.lit(0)
            weighted_ask = pl.lit(0)
            
            for i in range(1, min(6, self.n_levels + 1)):
                if f'b{i}_p' in df.columns and f'b{i}_v' in df.columns:
                    # 买单权重
                    bid_weight = 1 / (1 + (pl.col('mid_price') - pl.col(f'b{i}_p')).abs() / pl.col('mid_price'))
                    weighted_bid = weighted_bid + pl.col(f'b{i}_v') * bid_weight
                
                if f'a{i}_p' in df.columns and f'a{i}_v' in df.columns:
                    # 卖单权重
                    ask_weight = 1 / (1 + (pl.col(f'a{i}_p') - pl.col('mid_price')).abs() / pl.col('mid_price'))
                    weighted_ask = weighted_ask + pl.col(f'a{i}_v') * ask_weight
            
            weighted_obi = (weighted_bid - weighted_ask) / (weighted_bid + weighted_ask + 1e-8)
            df = df.with_columns(weighted_obi.alias('weighted_obi'))
        
        return df
    
    def _add_microprice_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """计算微观价格特征"""
        # 基础微观价格
        microprice = (pl.col('b1_p') * pl.col('a1_v') + pl.col('a1_p') * pl.col('b1_v')) / \
                    (pl.col('b1_v') + pl.col('a1_v') + 1e-8)
        df = df.with_columns(microprice.alias('microprice'))
        
        # 多档微观价格
        bid_weighted_sum = pl.lit(0)
        ask_weighted_sum = pl.lit(0)
        bid_volume_sum = pl.lit(0)
        ask_volume_sum = pl.lit(0)
        
        for i in range(1, min(6, self.n_levels + 1)):
            bid_weighted_sum = bid_weighted_sum + pl.col(f'b{i}_p') * pl.col(f'b{i}_v')
            ask_weighted_sum = ask_weighted_sum + pl.col(f'a{i}_p') * pl.col(f'a{i}_v')
            bid_volume_sum = bid_volume_sum + pl.col(f'b{i}_v')
            ask_volume_sum = ask_volume_sum + pl.col(f'a{i}_v')
        
        bid_wavg = bid_weighted_sum / (bid_volume_sum + 1e-8)
        ask_wavg = ask_weighted_sum / (ask_volume_sum + 1e-8)
        
        multi_microprice = (bid_wavg * ask_volume_sum + ask_wavg * bid_volume_sum) / \
                          (bid_volume_sum + ask_volume_sum + 1e-8)
        
        df = df.with_columns(multi_microprice.alias('multi_microprice'))
        
        return df
    
    
    def _add_depth_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """计算订单簿深度特征 - 纯 Polars 表达式优化版本（完全匹配原始逻辑）"""
        # 检查实际可用的档位数
        actual_levels = 0
        for i in range(1, 11):
            if f'b{i}_v' in df.columns and f'a{i}_v' in df.columns:
                actual_levels = i
            else:
                break
        
        if actual_levels == 0:
            print("Warning: No order book volume columns found!")
            return df
        
        levels_to_use = min(actual_levels, self.n_levels)
        depths = [1e6, 5e6, 1e7]
        
        # 构建表达式列表
        expressions = []
        
        for side in ['b', 'a']:
            # 构建累积金额数组
            cum_amounts = []
            for i in range(1, levels_to_use + 1):
                if i == 1:
                    cum_amounts.append(
                        # pl.col(f'{side}{i}_v') * pl.col(f'{side}{i}_p') * pl.col('hand')
                        pl.col(f'{side}{i}_v') * pl.col(f'{side}{i}_p')
                    )
                else:
                    cum_amounts.append(
                        # cum_amounts[-1] + pl.col(f'{side}{i}_v') * pl.col(f'{side}{i}_p') * pl.col('hand')
                        cum_amounts[-1] + pl.col(f'{side}{i}_v') * pl.col(f'{side}{i}_p')
                    )
            
            # 为每个深度级别创建表达式
            for j, depth in enumerate(depths):
                # 原始代码逻辑：从后向前检查，找到最后一个 < depth 的位置
                # depth_level 初始化为 levels_to_use
                depth_level = pl.lit(levels_to_use)
                
                # 从后向前遍历
                for i in range(len(cum_amounts) - 1, -1, -1):
                    depth_level = pl.when(cum_amounts[i] < depth).then(i + 1).otherwise(depth_level)
                
                # 构建价格选择表达式
                if side == 'b':
                    # 买单：计算 (b1_p - bN_p) / b1_p
                    # 构建 case when 结构
                    price_expr = pl.lit(0.0)  # 默认值
                    for level in range(1, levels_to_use + 1):
                        price_expr = pl.when(depth_level == level).then(
                            (pl.col('b1_p') - pl.col(f'b{level}_p')) / pl.col('b1_p')
                        ).otherwise(price_expr)
                    
                    # 如果深度超出范围，使用最大档位
                    price_expr = pl.when(depth_level > levels_to_use).then(
                        (pl.col('b1_p') - pl.col(f'b{levels_to_use}_p')) / pl.col('b1_p')
                    ).otherwise(price_expr)
                    
                else:
                    # 卖单深度
                    price_expr = pl.lit(0.0)  # 默认值
                    for level in range(1, levels_to_use + 1):
                        price_expr = pl.when(depth_level == level).then(
                            (pl.col(f'a{level}_p') - pl.col('a1_p')) / pl.col('a1_p')
                        ).otherwise(price_expr)
                    
                    # 如果深度超出范围，使用最大档位
                    price_expr = pl.when(depth_level > levels_to_use).then(
                        (pl.col(f'a{levels_to_use}_p') - pl.col('a1_p')) / pl.col('a1_p')
                    ).otherwise(price_expr)
                
                expressions.append(price_expr.alias(f'{side}_depth_{j}'))
        
        # 一次性添加所有列
        df = df.with_columns(expressions)
        
        return df
    
    
    
    def _add_shape_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """计算订单簿形态特征 - 终极优化版本"""
        max_levels = min(11, self.n_levels + 1)
        n_gaps = min(9, self.n_levels) - 1
        
        # 预构建所有列引用，避免重复创建
        b_vols = [pl.col(f'b{i}_v') for i in range(1, max_levels)]
        a_vols = [pl.col(f'a{i}_v') for i in range(1, max_levels)]
        
        # 预计算常量
        n_vols = len(b_vols)
        inv_n_vols = 1.0 / n_vols
        n_top = min(5, n_vols)
        
        # 批量构建所有表达式
        exprs = []
        
        # Buy side
        b_vol_arr = pl.concat_list(b_vols)
        b_vol_sum = pl.sum_horizontal(b_vols)
        b_vol_mean = b_vol_sum * inv_n_vols
        b_vol_mean_inv = pl.lit(1.0) / (b_vol_mean + 1e-8)
        
        exprs.extend([
            b_vol_mean.alias('b_vol_mean'),
            (b_vol_arr.list.std() * b_vol_mean_inv).alias('b_vol_cv'),
            (b_vol_arr.list.max() * b_vol_mean_inv).alias('b_wall_ratio'),
            b_vol_arr.list.arg_max().alias('b_wall_position')
        ])
        
        # HHI for buy side
        if n_top > 0:
            b_top_sum = pl.sum_horizontal(b_vols[:n_top])
            b_top_sum_inv = pl.lit(1.0) / (b_top_sum + 1e-8)
            b_hhi = pl.lit(0.0)
            for v in b_vols[:n_top]:
                b_hhi = b_hhi + (v * b_top_sum_inv) ** 2
            exprs.append(b_hhi.alias('b_concentration'))
        else:
            exprs.append(pl.lit(0.0).alias('b_concentration'))
        
        # Ask side
        a_vol_arr = pl.concat_list(a_vols)
        a_vol_sum = pl.sum_horizontal(a_vols)
        a_vol_mean = a_vol_sum * inv_n_vols
        a_vol_mean_inv = pl.lit(1.0) / (a_vol_mean + 1e-8)
        
        exprs.extend([
            a_vol_mean.alias('a_vol_mean'),
            (a_vol_arr.list.std() * a_vol_mean_inv).alias('a_vol_cv'),
            (a_vol_arr.list.max() * a_vol_mean_inv).alias('a_wall_ratio'),
            a_vol_arr.list.arg_max().alias('a_wall_position')
        ])
        
        # HHI for ask side
        if n_top > 0:
            a_top_sum = pl.sum_horizontal(a_vols[:n_top])
            a_top_sum_inv = pl.lit(1.0) / (a_top_sum + 1e-8)
            a_hhi = pl.lit(0.0)
            for v in a_vols[:n_top]:
                a_hhi = a_hhi + (v * a_top_sum_inv) ** 2
            exprs.append(a_hhi.alias('a_concentration'))
        else:
            exprs.append(pl.lit(0.0).alias('a_concentration'))
        
        # 价格间距 - 只在需要时计算
        if n_gaps > 0:
            b_gaps = [pl.col(f'b{i}_p') - pl.col(f'b{i+1}_p') for i in range(1, n_gaps + 1)]
            a_gaps = [pl.col(f'a{i+1}_p') - pl.col(f'a{i}_p') for i in range(1, n_gaps + 1)]
            
            b_gap_arr = pl.concat_list(b_gaps)
            a_gap_arr = pl.concat_list(a_gaps)
            
            exprs.extend([
                (b_gap_arr.list.std() / (b_gap_arr.list.mean() + 1e-8)).alias('b_gap_regularity'),
                (a_gap_arr.list.std() / (a_gap_arr.list.mean() + 1e-8)).alias('a_gap_regularity')
            ])
        else:
            exprs.extend([
                pl.lit(0.0).alias('b_gap_regularity'),
                pl.lit(0.0).alias('a_gap_regularity')
            ])
        
        return df.with_columns(exprs)

    
    
    def _add_pressure_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """计算买卖压力指标"""
        if 'mid_price' not in df.columns:
            return df
            
        # 买压（距离加权的金额）
        bid_pressure = pl.lit(0)
        ask_pressure = pl.lit(0)
        
        for i in range(1, min(6, self.n_levels + 1)):
            if f'b{i}_p' in df.columns and f'b{i}_v' in df.columns:
                distance_factor = 1 / (1 + (pl.col('mid_price') - pl.col(f'b{i}_p')).abs() / pl.col('mid_price'))
                bid_pressure = bid_pressure + pl.col(f'b{i}_v') * distance_factor * pl.col(f'b{i}_p')
            
            if f'a{i}_p' in df.columns and f'a{i}_v' in df.columns:
                distance_factor = 1 / (1 + (pl.col(f'a{i}_p') - pl.col('mid_price')).abs() / pl.col('mid_price'))
                ask_pressure = ask_pressure + pl.col(f'a{i}_v') * distance_factor * pl.col(f'a{i}_p')
        
        # 流动性指标
        instant_liquidity = pl.lit(0)
        deep_liquidity = pl.lit(0)
        
        if 'b1_v' in df.columns and 'a1_v' in df.columns:
            instant_liquidity = pl.col('b1_v') + pl.col('a1_v')
        
        # 深度流动性（前5档）
        for i in range(1, 6):
            if f'b{i}_v' in df.columns:
                deep_liquidity = deep_liquidity + pl.col(f'b{i}_v')
            if f'a{i}_v' in df.columns:
                deep_liquidity = deep_liquidity + pl.col(f'a{i}_v')
        
        df = df.with_columns([
            (bid_pressure / (ask_pressure + 1e-8)).alias('pressure_ratio'),
            instant_liquidity.alias('instant_liquidity'),
            deep_liquidity.alias('deep_liquidity'),
            (instant_liquidity / (deep_liquidity + 1e-8)).alias('liquidity_ratio'),
            bid_pressure.alias('bid_pressure'),
            ask_pressure.alias('ask_pressure')
        ])
        
        return df
    
    def _add_temporal_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """添加时序特征（完整版本）"""
        # 按股票代码排序
        df = df.sort(['code', 'timestamp'])
        
        # 添加基本的时间标记
        df = df.with_columns([
            pl.col('timestamp').dt.date().alias('date'),
            pl.col('timestamp').dt.hour().alias('hour'),
            pl.col('timestamp').dt.minute().alias('minute')
        ])
        df = self._add_trading_session_markers(df)
        # 1. 多时间尺度聚合
        
        df = self._add_multiscale_aggregations(df)

        # 2. 交易时段特征
        df = self._add_session_features(df)
        

        # 3. 事件驱动特征
        df = self._add_event_features(df)
        # 4. 订单流特征

        df = self._add_order_flow_features(df)
        
        # 5. 时间加权特征
        # df = self._add_time_weighted_features(df)
        
        return df
    

    def _add_multiscale_aggregations(self, df: pl.DataFrame) -> pl.DataFrame:
        """多时间尺度聚合 - 简化但高效的版本"""
        temporal_cols = ['mid_price', 'spread', 'obi_1', 'microprice', 'pressure_ratio', 
                        'instant_liquidity', 'weighted_obi', 'b_vol_mean', 'a_vol_mean']
        
        temporal_cols = [col for col in temporal_cols if col in df.columns]
        
        if not temporal_cols:
            return df
        
        windows = [6, 12, 24, 49]
        lags = [1, 6, 12, 24, 49]
        
        # 所有非日内特征的表达式
        all_expressions = []
        
        for col in temporal_cols:
            col_expr = pl.col(col)
            
            # 滚动特征（优化：减少重复计算）
            rolling_stats = {}
            for window in windows:
                rolling_stats[f'ma_{window}'] = col_expr.rolling_mean(window_size=window, min_periods=6).over('code')
                rolling_stats[f'std_{window}'] = col_expr.rolling_std(window_size=window, min_periods=6).over('code')
                rolling_stats[f'max_{window}'] = col_expr.rolling_max(window_size=window, min_periods=6).over('code')
                rolling_stats[f'min_{window}'] = col_expr.rolling_min(window_size=window, min_periods=6).over('code')
            
            # 添加基础统计
            for window in windows:
                all_expressions.extend([
                    rolling_stats[f'ma_{window}'].alias(f'{col}_ma{window}'),
                    rolling_stats[f'std_{window}'].alias(f'{col}_std{window}'),
                    rolling_stats[f'max_{window}'].alias(f'{col}_max{window}'),
                    rolling_stats[f'min_{window}'].alias(f'{col}_min{window}')
                ])
            
            # 添加衍生特征（使用已计算的统计量）
            for window in windows:
                ma = rolling_stats[f'ma_{window}']
                std = rolling_stats[f'std_{window}']
                max_val = rolling_stats[f'max_{window}']
                min_val = rolling_stats[f'min_{window}']
                
                all_expressions.extend([
                    (std / (ma + 1e-8)).alias(f'{col}_cv{window}'),
                    ((col_expr - min_val) / (max_val - min_val + 1e-8)).alias(f'{col}_position{window}')
                ])
            
            # 动量特征
            for lag in lags:
                shifted = col_expr.shift(lag).over('code')
                all_expressions.extend([
                    (col_expr - shifted).alias(f'{col}_momentum{lag}'),
                    ((col_expr - shifted) / (shifted + 1e-8)).alias(f'{col}_return{lag}')
                ])
            
            # 简化的日内特征
            daily_first = col_expr.first().over(['code', 'date'])
            all_expressions.append(
                ((col_expr / daily_first) - 1).alias(f'{col}_intraday_return')
            )
        
        # 一次性应用所有表达式
        df = df.with_columns(all_expressions)
        
        # 日内最高/最低使用原始方法（虽然慢但正确）
        for col in temporal_cols:
            df = df.with_columns([
                pl.col(col).rolling_max(window_size=49, min_periods=1)
                    .over(['code', 'date']).alias(f'{col}_intraday_high'),
                pl.col(col).rolling_min(window_size=49, min_periods=1)
                    .over(['code', 'date']).alias(f'{col}_intraday_low')
            ])
            
            df = df.with_columns(
                ((pl.col(col) - pl.col(f'{col}_intraday_low')) / 
                (pl.col(f'{col}_intraday_high') - pl.col(f'{col}_intraday_low') + 1e-8))
                .alias(f'{col}_intraday_position')
            )
        
        return df
    

    

    def _add_event_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """添加事件驱动特征 - 修正版本"""
        # 预先准备需要的列
        has_hour_minute = 'hour' in df.columns and 'minute' in df.columns
        
        # 1. 大单事件 - 分阶段计算
        for side in ['b', 'a']:
            vol_col = f'{side}1_v'
            if vol_col not in df.columns:
                continue
            
            # 第一步：计算分位数阈值
            quantiles = [0.9, 0.95, 0.99]
            quantile_exprs = []
            
            for q in quantiles:
                q_name = f'{side}_vol_q{int(q*100)}'
                quantile_exprs.append(
                    pl.col(vol_col).rolling_quantile(
                        quantile=q,
                        window_size=49*2,
                        min_periods=49
                    ).over('code').alias(q_name)
                )
            
            df = df.with_columns(quantile_exprs)
            
            # 第二步：计算大单标记
            large_order_exprs = []
            for q in quantiles:
                q_int = int(q*100)
                q_col = f'{side}_vol_q{q_int}'
                order_col = f'{side}_large_order_q{q_int}'
                
                large_order_exprs.append(
                    (pl.col(vol_col) > pl.col(q_col)).cast(pl.Int8).alias(order_col)
                )
            
            df = df.with_columns(large_order_exprs)
            
            # 第三步：计算频率
            freq_exprs = []
            for q in quantiles:
                q_int = int(q*100)
                order_col = f'{side}_large_order_q{q_int}'
                
                for window in [6, 12, 24, 49]:
                    freq_exprs.append(
                        pl.col(order_col).rolling_sum(
                            window_size=window,
                            min_periods=1
                        ).over('code').alias(f'{side}_large_freq_q{q_int}_w{window}')
                    )
            
            df = df.with_columns(freq_exprs)
        
        # 2. 价格突破事件
        if 'mid_price' in df.columns:
            windows = [6, 12, 24, 49]
            
            # 计算高低点
            high_low_exprs = []
            for window in windows:
                high_low_exprs.extend([
                    pl.col('mid_price').rolling_max(window_size=window, min_periods=1)
                        .over('code').alias(f'high_{window}'),
                    pl.col('mid_price').rolling_min(window_size=window, min_periods=1)
                        .over('code').alias(f'low_{window}')
                ])
            
            df = df.with_columns(high_low_exprs)
            
            # 计算突破
            break_exprs = []
            for window in windows:
                # 需要先shift再计算
                df = df.with_columns([
                    pl.col(f'high_{window}').shift(1).over('code').alias(f'high_{window}_prev'),
                    pl.col(f'low_{window}').shift(1).over('code').alias(f'low_{window}_prev')
                ])
                
                # 突破强度
                break_up = pl.when(pl.col('mid_price') > pl.col(f'high_{window}_prev')).then((pl.col('mid_price') - pl.col(f'high_{window}_prev')) / pl.col(f'high_{window}_prev')).otherwise(0)
                
                break_down = pl.when(pl.col('mid_price') < pl.col(f'low_{window}_prev')).then((pl.col(f'low_{window}_prev') - pl.col('mid_price')) / pl.col(f'low_{window}_prev')).otherwise(0)
                
                break_exprs.extend([
                    break_up.alias(f'break_up_{window}'),
                    break_down.alias(f'break_down_{window}')
                ])
            
            df = df.with_columns(break_exprs)
            
            # 计算突破次数
            count_exprs = []
            for window in windows:
                count_exprs.extend([
                    (pl.col(f'break_up_{window}') > 0).cast(pl.Int8)
                        .rolling_sum(window_size=window, min_periods=window)
                        .over('code').alias(f'break_up_count_{window}'),
                    (pl.col(f'break_down_{window}') > 0).cast(pl.Int8)
                        .rolling_sum(window_size=window, min_periods=window)
                        .over('code').alias(f'break_down_count_{window}')
                ])
            
            df = df.with_columns(count_exprs)
            
            # 清理临时列
            temp_cols = [f'high_{w}_prev' for w in windows] + [f'low_{w}_prev' for w in windows]
            df = df.drop(temp_cols)
        
        # 3. 流动性突变事件
        if 'spread' in df.columns:
            # 计算统计量
            df = df.with_columns([
                pl.col('spread').rolling_mean(window_size=49, min_periods=1)
                    .over('code').alias('spread_ma49'),
                pl.col('spread').rolling_std(window_size=49, min_periods=1)
                    .over('code').alias('spread_std49')
            ])
            
            # 计算z-score和突变
            df = df.with_columns([
                ((pl.col('spread') - pl.col('spread_ma49')) / (pl.col('spread_std49') + 1e-8))
                    .alias('spread_zscore')
            ])
            
            df = df.with_columns([
                (pl.col('spread_zscore').abs() > 2).cast(pl.Int8).alias('spread_shock'),
                (pl.col('spread_zscore') > 2).cast(pl.Int8).alias('spread_widen_shock'),
                (pl.col('spread_zscore') < -2).cast(pl.Int8).alias('spread_narrow_shock')
            ])
            
            df = df.with_columns([
                pl.col('spread_shock').rolling_sum(window_size=49, min_periods=1)
                    .over('code').alias('spread_shock_freq')
            ])
        
        # 4. OBI突变事件
        if 'obi_1' in df.columns:
            # 计算变化
            df = df.with_columns([
                pl.col('obi_1').diff().over('code').alias('obi_change')
            ])
            
            # 计算变化的标准差
            df = df.with_columns([
                pl.col('obi_change').rolling_std(window_size=49, min_periods=1)
                    .over('code').alias('obi_change_std')
            ])
            
            # 判断突变
            df = df.with_columns([
                (pl.col('obi_change').abs() > 2 * pl.col('obi_change_std')).cast(pl.Int8)
                    .alias('obi_shock'),
                (pl.col('obi_change') > 2 * pl.col('obi_change_std')).cast(pl.Int8)
                    .alias('obi_buy_shock'),
                (pl.col('obi_change') < -2 * pl.col('obi_change_std')).cast(pl.Int8)
                    .alias('obi_sell_shock')
            ])
            
            # 计算频率
            df = df.with_columns([
                pl.col('obi_shock').rolling_sum(window_size=49, min_periods=1)
                    .over('code').alias('obi_shock_freq')
            ])
        
        # 5. 开盘跳空特征
        if has_hour_minute and 'is_new_day' in df.columns and 'date' in df.columns:
            # 标记开盘
            df = df.with_columns([
                ((pl.col('hour') == 9) & (pl.col('minute') == 30)).alias('is_market_open')
            ])
            
            # 前一交易日收盘价
            df = df.with_columns([
                pl.when(pl.col('is_new_day'))
                .then(pl.col('mid_price').shift(1).over('code'))
                .otherwise(None)
                .forward_fill()
                .alias('prev_close')
            ])
            
            # 跳空计算
            df = df.with_columns([
                pl.when(pl.col('is_market_open'))
                .then((pl.col('mid_price') - pl.col('prev_close')) / pl.col('prev_close'))
                .otherwise(None)
                .forward_fill()
                .over(['code', 'date'])
                .alias('open_gap')
            ])
            
            df = df.with_columns([
                pl.when(pl.col('is_market_open'))
                .then(
                    pl.when(pl.col('mid_price') > pl.col('prev_close') * 1.001).then(1)
                    .when(pl.col('mid_price') < pl.col('prev_close') * 0.999).then(-1)
                    .otherwise(0)
                )
                .otherwise(None)
                .forward_fill()
                .over(['code', 'date'])
                .alias('gap_direction')
            ])
            
            # 清理临时列
            df = df.drop('is_market_open')
        
        return df
    

    def _add_order_flow_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """添加订单流特征 - 优化版本"""
        # 批量构建所有表达式
        all_expressions = []
        
        # 确定要处理的档位
        levels = [l for l in [1, 3, 5] if l <= self.n_levels]
        
        # 1. 批量计算所有volume变化
        for side in ['b', 'a']:
            for level in levels:
                vol_col = f'{side}{level}_v'
                if vol_col not in df.columns:
                    continue
                
                vol = pl.col(vol_col)
                vol_prev = vol.shift(1).over('code')
                vol_change = vol.diff().over('code')
                
                # 一次性计算所有相关特征
                all_expressions.extend([
                    # 基础变化
                    vol_change.alias(f'{vol_col}_change'),
                    (vol_change / (vol_prev + 1e-8)).alias(f'{vol_col}_pct_change'),
                    # 流入流出
                    vol_change.clip(lower_bound=0).alias(f'{side}_inflow_l{level}'),
                    (-vol_change).clip(lower_bound=0).alias(f'{side}_outflow_l{level}')
                ])
        
        # 应用第一批表达式
        df = df.with_columns(all_expressions)
        all_expressions = []
        
        # 2. 计算净流和比率
        for side in ['b', 'a']:
            for level in levels:
                inflow = pl.col(f'{side}_inflow_l{level}')
                outflow = pl.col(f'{side}_outflow_l{level}')
                
                all_expressions.extend([
                    (inflow - outflow).alias(f'{side}_netflow_l{level}'),
                    (inflow / (outflow + 1e-8)).alias(f'{side}_flow_ratio_l{level}')
                ])
        
        # 3. 计算买卖不平衡
        for level in levels:
            if f'b_inflow_l{level}' in df.columns and f'a_inflow_l{level}' in df.columns:
                b_net = pl.col(f'b_inflow_l{level}') - pl.col(f'b_outflow_l{level}')
                a_net = pl.col(f'a_inflow_l{level}') - pl.col(f'a_outflow_l{level}')
                
                imbalance = (b_net - a_net) / (b_net.abs() + a_net.abs() + 1e-8)
                all_expressions.append(imbalance.alias(f'flow_imbalance_l{level}'))
        
        # 应用第二批表达式
        df = df.with_columns(all_expressions)
        all_expressions = []
        
        # 4. 批量计算滚动特征
        windows = [6, 12, 24, 49]
        for level in levels:
            # 检查必要的列是否存在
            b_netflow_col = f'b_netflow_l{level}'
            a_netflow_col = f'a_netflow_l{level}'
            imbalance_col = f'flow_imbalance_l{level}'
            
            if b_netflow_col in df.columns and a_netflow_col in df.columns:
                for window in windows:
                    all_expressions.extend([
                        pl.col(b_netflow_col).rolling_sum(
                            window_size=window, min_periods=1
                        ).over('code').alias(f'b_flow_momentum_l{level}_w{window}'),
                        
                        pl.col(a_netflow_col).rolling_sum(
                            window_size=window, min_periods=1
                        ).over('code').alias(f'a_flow_momentum_l{level}_w{window}')
                    ])
                    
                    if imbalance_col in df.columns:
                        all_expressions.append(
                            pl.col(imbalance_col).rolling_mean(
                                window_size=window, min_periods=1
                            ).over('code').alias(f'flow_imbalance_l{level}_ma{window}')
                        )
        
        # 应用最后一批表达式
        return df.with_columns(all_expressions)
    
    def _add_time_weighted_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """添加时间加权特征"""
        # 关键特征的指数加权移动平均
        key_features = ['obi_1', 'weighted_obi', 'microprice', 'pressure_ratio', 'spread']
        key_features = [col for col in key_features if col in df.columns]
        
        # 不同的衰减因子
        alphas = [0.1, 0.3, 0.5, 0.7, 0.9]  # 越大越重视最近的数据
        
        for col in key_features:
            for alpha in alphas:
                # Polars的ewm_mean
                df = df.with_columns(
                    pl.col(col).ewm_mean(
                        alpha=alpha, 
                        adjust=False, 
                        min_periods=1, 
                        ignore_nulls=True
                    ).over('code')
                    .alias(f'{col}_ewm_{int(alpha*10)}')
                )
                
                # EWM与当前值的差异
                df = df.with_columns(
                    (pl.col(col) - pl.col(f'{col}_ewm_{int(alpha*10)}'))
                    .alias(f'{col}_ewm_diff_{int(alpha*10)}')
                )
        
        return df
    
    def _add_trading_session_markers(self, df: pl.DataFrame) -> pl.DataFrame:
        """添加交易时段标记，用于处理跨日问题"""
        df = df.with_columns([
            pl.col('timestamp').dt.date().alias('date'),
            pl.col('timestamp').dt.time().alias('time'),
            pl.col('timestamp').dt.hour().alias('hour'),
            pl.col('timestamp').dt.minute().alias('minute')
        ])
        
        # 标记每个交易日的第一个时间点
        df = df.sort(['code', 'timestamp'])
        df = df.with_columns(
            (pl.col('date') != pl.col('date').shift(1).over('code')).fill_null(True)
            .alias('is_new_day')
        )
        
        # 计算距离开盘的分钟数（用于判断是否在同一交易时段）
        # df = df.with_columns(
        #     pl.when(pl.col('hour') < 12)
        #     .then((pl.col('hour') * 60 + pl.col('minute')) - (9 * 60 + 30))  # 上午：距离9:30
        #     .otherwise((pl.col('hour') * 60 + pl.col('minute')) - (13 * 60))  # 下午：距离13:00
        #     .alias('minutes_in_session')
        # )
        
        # 创建交易时段ID（每个连续交易时段一个ID）
        # 使用更简单的方法
        df = df.with_columns(
            (
                pl.col('is_new_day') |  # 新的一天
                ((pl.col('hour') == 13) & (pl.col('minute') == 0))  # 下午开盘
            ).cast(pl.Int32).alias('session_marker')
        )
        
        # 计算累积和来创建session_id
        df = df.with_columns(
            pl.col('session_marker').cum_sum().over('code').alias('session_id')
        )
        
        # 删除临时列
        df = df.drop(['session_marker'])
        
        return df
    
    

    
    def _add_session_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """添加交易时段特征 - 修正后的极速版本"""
        # 提取时间组件
        df = df.with_columns([
            pl.col('timestamp').dt.hour().alias('hour'),
            pl.col('timestamp').dt.minute().alias('minute')
        ])
        
        hour = pl.col('hour')
        minute = pl.col('minute')
        
        # 时段标记表达式（与原版完全一致）
        session_exprs = [
            # 开盘30分钟: 9:30-10:00（不包括10:00）
            ((hour == 9) & (minute >= 30)).cast(pl.Int8).alias('is_open_30min'),
            # 上午中段: 10:00-11:30（包括10:00，不包括11:30）
            ((hour == 10) | ((hour == 11) & (minute < 30))).cast(pl.Int8).alias('is_morning_mid'),
            # 午盘前30分钟: 11:00-11:30（包括整个11点）
            ((hour == 11) & (minute >= 0)).cast(pl.Int8).alias('is_morning_close'),
            # 下午开盘30分钟: 13:00-13:30（不包括13:30）
            ((hour == 13) & (minute < 30)).cast(pl.Int8).alias('is_afternoon_open'),
            # 尾盘30分钟: 14:30-15:00
            ((hour == 14) & (minute >= 30)).cast(pl.Int8).alias('is_close_30min'),
            # 距离开盘的分钟数
            pl.when(hour < 12)
            .then((hour - 9) * 60 + minute - 30)
            .otherwise((hour - 13) * 60 + minute + 120)
            .alias('minutes_from_open')
        ]
        
        df = df.with_columns(session_exprs)
        
        # 计算时段特征
        session_cols = ['obi_1', 'weighted_obi', 'pressure_ratio', 'spread_pct']
        session_cols = [col for col in session_cols if col in df.columns]
        
        # 分别处理每个特征列
        for col in session_cols:
            # 开盘均值
            df = df.with_columns(
                pl.when(pl.col('is_open_30min') == 1)
                .then(pl.col(col))
                .otherwise(None)
                .rolling_mean(window_size=30, min_periods=1)
                .over('code')
                .forward_fill()
                .alias(f'{col}_open_mean')
            )
            
            # 尾盘均值
            df = df.with_columns(
                pl.when(pl.col('is_close_30min') == 1)
                .then(pl.col(col))
                .otherwise(None)
                .rolling_mean(window_size=30, min_periods=1)
                .over('code')
                .forward_fill()
                .alias(f'{col}_close_mean')
            )
            
            # 开盘vs尾盘对比
            df = df.with_columns(
                (pl.col(f'{col}_open_mean') / (pl.col(f'{col}_close_mean') + 1e-8))
                .alias(f'{col}_open_close_ratio')
            )
        
        return df

        
    
    def get_feature_names(self) -> List[str]:
        """获取所有生成的特征名称"""
        return self.feature_names


def enhance_orderbook_features(df: pl.DataFrame, n_levels: int = 10) -> Tuple[pl.DataFrame, List[str]]:
    """
    便捷函数：为订单簿数据添加特征
    
    Parameters
    ----------
    df : pl.DataFrame
        原始订单簿数据
    n_levels : int
        使用的档位数
        
    Returns
    -------
    enhanced_df : pl.DataFrame
        添加了特征的数据
    feature_names : List[str]
        新增的特征名称列表
    """
    extractor = OrderBookFeatureExtractor(n_levels=n_levels)
    enhanced_df = extractor.extract_features(df)
    # feature_names = extractor.get_feature_names()
    
    return enhanced_df


def normalize_for_transformer(df: pl.DataFrame, feature_types: Dict, features: List[str]) -> pl.DataFrame:
    """
    为Transformer模型准备标准化数据 - 修正版本
    """
    # 预先筛选存在的列
    existing_cols = set(df.columns)
    
    # 1. 价格类特征：使用收益率
    price_cols = [col for col in feature_types.get('price', []) 
                  if col in features and col in existing_cols]
    
    if price_cols:
        price_exprs = []
        for col in price_cols:
            # 计算收益率
            returns = (pl.col(col).diff() / pl.col(col).shift(1)).over('code').clip(-5, 5)
            price_exprs.append(returns.alias(col))
        
        df = df.with_columns(price_exprs)
    
    # 2. Volume类：取对数+横截面标准化
    volume_cols = [col for col in feature_types.get('volume', []) 
                   if col in features and col in existing_cols]
    
    if volume_cols:
        # 先计算log
        log_exprs = []
        for col in volume_cols:
            log_exprs.append(
                pl.when(pl.col(col) > 0)
                .then(pl.col(col).log())
                .otherwise(0)
                .alias(f'{col}_log')
            )
        
        df = df.with_columns(log_exprs)
        
        # 再计算标准化
        norm_exprs = []
        for col in volume_cols:
            norm_exprs.append(
                ((pl.col(f'{col}_log') - pl.col(f'{col}_log').mean().over('timestamp')) /
                 (pl.col(f'{col}_log').std().over('timestamp') + 1e-8)).clip(-5, 5)
                .alias(col)
            )
        
        df = df.with_columns(norm_exprs)
        
        # 删除临时列
        df = df.drop([f'{col}_log' for col in volume_cols])
    
    # 3. 比率类：Winsorize + 标准化
    ratio_cols = [col for col in feature_types.get('ratio', []) 
                  if col in features and col in existing_cols]
    
    if ratio_cols:
        # 第一步：计算分位数
        quantile_exprs = []
        for col in ratio_cols:
            quantile_exprs.extend([
                pl.col(col).quantile(0.01).over('timestamp').alias(f'{col}_q01'),
                pl.col(col).quantile(0.99).over('timestamp').alias(f'{col}_q99')
            ])
        
        df = df.with_columns(quantile_exprs)
        
        # 第二步：Winsorize
        winsorize_exprs = []
        for col in ratio_cols:
            winsorize_exprs.append(
                pl.col(col).clip(
                    pl.col(f'{col}_q01'), 
                    pl.col(f'{col}_q99')
                ).alias(f'{col}_winsorized')
            )
        
        df = df.with_columns(winsorize_exprs)
        
        # 第三步：标准化
        norm_exprs = []
        for col in ratio_cols:
            norm_exprs.append(
                ((pl.col(f'{col}_winsorized') - pl.col(f'{col}_winsorized').mean().over('timestamp')) /
                 (pl.col(f'{col}_winsorized').std().over('timestamp') + 1e-8)).clip(-5, 5)
                .alias(col)
            )
        
        df = df.with_columns(norm_exprs)
        
        # 清理临时列
        temp_cols = []
        for col in ratio_cols:
            temp_cols.extend([f'{col}_q01', f'{col}_q99', f'{col}_winsorized'])
        df = df.drop(temp_cols)
    
    return df


