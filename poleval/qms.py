import pandas as pd
import numpy as np

class QMS:
    df: pd.DataFrame
    tz: str
    start: pd.Timestamp
    end: pd.Timestamp

    def __init__(self, filename, tz) -> None:
        self.tz = tz
        header_offset = 5
        df = pd.read_csv(filename, sep="\t", header=header_offset)
        df.Timestamp = pd.to_datetime(df.Timestamp, format="%Y-%m-%d %H:%M:%S").astype('datetime64[s]')
        if "time_ms  " in df.columns:
            df.rename(columns={"time_ms  ": "time_ms"}) ## somebody had fun setting time_ms with two extra spaces... lets get rid of that
        df = df.set_index(pd.to_datetime(df.Timestamp))
        df = df.tz_localize(tz)
        self.df = df
        self.start = self.df.index[0]
        self.end = self.df.index[-1]

    def avg_time(self, col, SEQ_start, SEQ_end) -> np.ndarray:
        assert col in self.df.columns, "You're requesting a column that does not exist"
        assert SEQ_start > self.start and SEQ_end < self.end, "Assert time window not in qms file." 
        idx = self.df.index.get_indexer([SEQ_start, SEQ_end], method='nearest')
        return self.df[col].iloc[idx[0]:idx[1]].mean()
    
class MetaParameters:
     meta: str
     unit: str
     precision: int
     
     def __init__(self, meta, unit, precision) -> None:
         self.meta=meta
         self.unit = unit
         self.precision = precision