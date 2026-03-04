from pathlib import Path
import numpy as np
import polars as pl
from typing import List, Dict, Tuple, Optional,Union
import datetime as dt
import re
import logging

def read_snapshot_data(
    path: str,
    start: Union[str, dt.datetime],
    end: Union[str, dt.datetime],
    warm_up: bool = True,
    columns: Optional[List[str]] = None,
    lazy: bool = False,
    tolerance_minutes: int = 0  # 新增参数：容忍度（分钟）
) -> Union[pl.DataFrame, pl.LazyFrame]:
    """
    读取指定时间范围内的 snapshot parquet 文件
    
    Parameters:
    -----------
    path : str
        包含 snapshot 文件的目录路径
    start : str or datetime
        开始时间，格式如 "2025-06-27 14:40:00" 或 datetime 对象
    end : str or datetime
        结束时间，格式如 "2025-07-07 11:31:00" 或 datetime 对象
    warm_up : bool
        如果为 True，读取 start 到 end 之间的所有文件
        如果为 False，只读取最接近 end 时间点的文件（必须在合理范围内）
    columns : List[str], optional
        要读取的列名列表，None 表示读取所有列
    lazy : bool
        如果为 True，返回 LazyFrame；如果为 False，返回 DataFrame
    tolerance_minutes : int
        当 warm_up=False 时，允许的时间偏差（分钟）。默认10分钟
        
    Returns:
    --------
    pl.DataFrame or pl.LazyFrame
        合并后的数据，包含 'snapshot_time' 和 'source_file' 列
        
    Raises:
    -------
    ValueError
        当 warm_up=False 且找不到合理时间范围内的文件时
    """
    
    # 转换时间参数为 datetime 对象
    if isinstance(start, str):
        start = dt.datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
    if isinstance(end, str):
        end = dt.datetime.strptime(end, "%Y-%m-%d %H:%M:%S")
    
    # 获取所有 snapshot 文件
    path_obj = Path(path)
    pattern = re.compile(r'(\d{4}-\d{2}-\d{2})_(\d{2}):(\d{2}):(\d{2})_snapshot\.parquet')
    
    # 收集符合条件的文件
    files_to_read = []
    file_times = []
    
    # 使用 glob 查找所有匹配的文件
    for file_path in sorted(path_obj.glob("*_snapshot.parquet")):
        match = pattern.match(file_path.name)
        if match:
            # 提取时间
            date_str = match.group(1)
            hour, minute, second = match.group(2), match.group(3), match.group(4)
            time_str = f"{hour}:{minute}:{second}"
            file_datetime = dt.datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M:%S")
            
            # 根据 warm_up 参数决定是否包含该文件
            if warm_up:
                # 读取时间范围内的所有文件
                if start <= file_datetime <= end:
                    files_to_read.append(str(file_path))
                    file_times.append(file_datetime)
            else:
                # 对于 warm_up=False，收集所有文件，稍后筛选
                files_to_read.append(str(file_path))
                file_times.append(file_datetime)
    
    # 如果 warm_up=False，需要特殊处理
    if not warm_up:
        if not file_times:
            raise ValueError(f"在路径 {path} 中没有找到任何 snapshot 文件")
        
        # 找到最接近 end 时间的文件
        time_diffs = [(end - ft).total_seconds() for ft in file_times]
        
        # 找到最小的非负时间差（文件时间 <= end）
        valid_diffs = [(diff, idx) for idx, diff in enumerate(time_diffs) if diff >= 0]
        
        if not valid_diffs:
            # 所有文件都在 end 时间之后
            latest_file_time = max(file_times)
            raise ValueError(
                f"没有找到 {end} 或之前的文件。"
                f"最新的文件时间是 {latest_file_time}。"
                f"请求的时间可能是未来时间。"
            )
        
        # 找到最接近的文件
        min_diff, closest_idx = min(valid_diffs, key=lambda x: x[0])
        
        # 检查时间差是否在容忍范围内
        if min_diff > tolerance_minutes * 60:  # 转换为秒
            closest_time = file_times[closest_idx]
            raise ValueError(
                f"最接近的文件时间 {closest_time} 与请求时间 {end} "
                f"相差 {min_diff/60:.1f} 分钟，超过了容忍度 {tolerance_minutes} 分钟。"
            )
        
        files_to_read = [files_to_read[closest_idx]]
        file_times = [file_times[closest_idx]]
    
    # warm_up=True 的情况
    if warm_up and not files_to_read:
        raise ValueError(
            f"在时间范围 {start} 到 {end} 内没有找到任何文件。"
            f"请检查时间范围是否正确。"
        )
    
    logging.info(f"找到 {len(files_to_read)} 个文件待读取")
    
    # 读取文件的逻辑保持不变...
    if lazy:
        # 使用 lazy 模式读取
        lazy_frames = []
        for file_path, file_time in zip(files_to_read, file_times):
            # 处理特殊时间映射
            if file_time.time() == dt.time(9,26,0):
                snapshot_time = dt.datetime.combine(file_time.date(), dt.time(9,30,0))
            elif file_time.time() == dt.time(11,31,0):
                snapshot_time = dt.datetime.combine(file_time.date(), dt.time(11,30,0))
            elif file_time.time() == dt.time(15,1,0):
                snapshot_time = dt.datetime.combine(file_time.date(), dt.time(15,0,0))
            else:
                snapshot_time = file_time
                
            lf = pl.scan_parquet(file_path, columns=columns)
            # 添加元数据列
            lf = lf.with_columns([
                pl.lit(snapshot_time).alias("snapshot_time"),
                pl.lit(Path(file_path).name).alias("source_file")
            ])
            lazy_frames.append(lf)
        
        # 合并所有 LazyFrame
        if len(lazy_frames) == 1:
            return lazy_frames[0]
        else:
            return pl.concat(lazy_frames)
    else:
        # 直接读取为 DataFrame
        dfs = []
        for file_path, file_time in zip(files_to_read, file_times):
            # 处理特殊时间映射
            if file_time.time() == dt.time(9,26,0):
                snapshot_time = dt.datetime.combine(file_time.date(), dt.time(9,30,0))
            elif file_time.time() == dt.time(11,31,0):
                snapshot_time = dt.datetime.combine(file_time.date(), dt.time(11,30,0))
            elif file_time.time() == dt.time(15,1,0):
                snapshot_time = dt.datetime.combine(file_time.date(), dt.time(15,0,0))
            else:
                snapshot_time = file_time
                
            df = pl.read_parquet(file_path, columns=columns)
            # 添加元数据列
            df = df.with_columns([
                pl.lit(snapshot_time).alias("snapshot_time"),
                pl.lit(Path(file_path).name).alias("source_file")
            ])
            dfs.append(df)
        
        # 合并所有 DataFrame
        if len(dfs) == 1:
            return dfs[0]
        else:
            return pl.concat(dfs)




def get_itvls():
    #### get itvls
    itvls = []
    current_hour, current_min = 9, 30
    while (current_hour < 14) or (current_hour == 14 and current_min <= 55):
        itvls.append(dt.time(current_hour, current_min))
        current_min += 5
        if current_min >= 60:
            current_hour += 1
            current_min -= 60

    # 过滤掉11:30到13:00之间的时间点
    itvls = [
        t for t in itvls
        if not (11, 30) < (t.hour, t.minute) <= (13, 0)
    ]
    itvls.append(dt.time(15,0,0))
    return itvls

import datetime as dt
from typing import List

def get_current_itvl(current_time: dt.time, itvls: List[dt.time] = None) -> dt.time:
    """
    根据当前时刻判断应该使用哪个interval
    
    判断逻辑：
    - 早于 9:30 -> 返回 9:30
    - 11:30 到 13:00 之间 -> 返回 11:30
    - 晚于 15:00 -> 返回 15:00
    - 日内时刻：如果在某个itvl的前1分钟到后4分钟范围内，返回该itvl
    
    Parameters:
    -----------
    current_time : dt.time
        当前时刻
    itvls : List[dt.time], optional
        时间间隔列表，如果不提供则使用get_itvls()生成
        
    Returns:
    --------
    dt.time
        应该使用的interval时间点
    """
    # 如果没有提供itvls，使用默认的
    if itvls is None:
        itvls = get_itvls()
    
    # 转换为分钟数便于比较
    def time_to_minutes(t: dt.time) -> int:
        return t.hour * 60 + t.minute
    
    current_minutes = time_to_minutes(current_time)
    
    # 特殊情况处理
    # 1. 早于 9:30
    if current_minutes < time_to_minutes(dt.time(9, 30)):
        return dt.time(9, 30)
    
    # 2. 11:30 到 13:00 之间（午休时间）
    if time_to_minutes(dt.time(11, 30)) < current_minutes <= time_to_minutes(dt.time(13, 0)):
        return dt.time(11, 30)
    
    # 3. 晚于 15:00
    if current_minutes > time_to_minutes(dt.time(15, 0)):
        return dt.time(15, 0)
    
    # 4. 日内时刻：从后往前查找，找到第一个满足条件的interval
    # 对于每个interval，检查当前时间是否在 [itvl-1, itvl+4] 范围内
    for i in range(len(itvls) - 1, -1, -1):  # 从后往前遍历
        itvl = itvls[i]
        itvl_minutes = time_to_minutes(itvl)
        
        # 检查是否在该interval的前1分钟到后4分钟范围内
        if itvl_minutes - 1 <= current_minutes <= itvl_minutes + 4:
            return itvl
        
        # 如果当前时间小于 itvl-1，说明应该看前一个interval
        if current_minutes < itvl_minutes - 1:
            continue
        
        # 如果当前时间大于 itvl+4，说明这个interval是最合适的
        if current_minutes > itvl_minutes + 4:
            # 但要确保不会返回比当前时间晚的interval
            if i + 1 < len(itvls) and time_to_minutes(itvls[i + 1]) - 1 <= current_minutes:
                return itvls[i + 1]
            else:
                return itvl
    
    # 理论上不应该到这里
    return itvls[0]
