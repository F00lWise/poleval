import pandas as pd
import numpy as np
import warnings
from numba import njit

class QMS:
    df: pd.DataFrame
    tz: str
    qms_start: pd.Timestamp
    qms_end: pd.Timestamp
    duplicates_strategy = "interpolate"
    duplicates_strategies = ["interpolate", "reduce"]

    def __init__(self, filename, tz, duplicates_strategy=None) -> None:
        self.tz = tz
        header_offset = 5
        if duplicates_strategy:
            assert duplicates_strategy in self.duplicates_strategies, f"duplicates_strategy needs to be in the list of allowed strategies: {self.duplicates_strategies}"
            self.duplicates_strategy = duplicates_strategy
        # some files have massN\t\t structure, read them with the slow python routine, all others only have single tab delimiters and can be read easily
        with open(filename) as f:
            [f.readline() for i in range(5)] # read 5 lines
            DOUBLE_TAB = False
            if "\t\t" in f.readline(): DOUBLE_TAB = True # double tabs would be only in line 6
        if DOUBLE_TAB:
            df = pd.read_csv(filename, sep="\t\t|\t", header=header_offset, engine='python')
        else:
            df = pd.read_csv(filename, sep="\t", header=header_offset)
        df.Timestamp = pd.to_datetime(df.Timestamp, format="%Y-%m-%d %H:%M:%S").astype('datetime64[ms]')
        if "time_ms  " in df.columns:
            df = df.rename(columns={"time_ms  ": "time_ms"}) ## somebody had fun setting time_ms with two extra spaces... lets get rid of that
        if len(df) > len(set(df.Timestamp)):
            warnings.warn(f"QMS Time stamps not unique, using strategy: {self.duplicates_strategy}")
            match self.duplicates_strategy:
                case "interpolate":
                    df.Timestamp = pd.date_range(df.Timestamp.iloc[0], df.Timestamp.iloc[-1], periods=len(df), unit="ms")
                case "reduce":
                    df = self.reduce(df)
        df = df.set_index(pd.to_datetime(df.Timestamp))
        df = df.tz_localize(tz)
        self.df = df
        self.qms_start = self.df.index[0]
        self.qms_end = self.df.index[-1]

    # @profile
    def get_time_index(self, seq_start, seq_end) -> np.ndarray:
        assert seq_start >= self.qms_start and seq_end <= self.qms_end, "Assert time window not in qms file." 
        return self.df.index.get_indexer([seq_start, seq_end], method='nearest')
    
    def avg_time(self, col, idx) -> np.ndarray:
        assert col in self.df.columns, "You're requesting a column that does not exist"
        return self.df[col].iloc[idx[0]:idx[1]].mean()

    @staticmethod   
    @njit
    def find_uniques(t):
        n = len(t)
        uniques = [0]
        i = 0
        while i < n:
            ts = t[i]
            while i < n-1 and ts == t[i]:
                i += 1
            uniques.append(i)
            i += 1
        return np.array(uniques)

    @staticmethod
    @njit
    def mean_of_lines(data, uniques):
        starts = uniques[:-1]
        ends = uniques[1:]
        n = len(starts) # + 1 
        mean_data = np.zeros((n, data.shape[1]))
        for i, (start, end) in enumerate(zip(starts, ends)):
            mean_data[i] = np.sum(data[start:end], axis=0) / (end - start)
        # mean_data[-1] = np.sum(data[end:], axis=0) / (end - start)
        return mean_data

    @staticmethod
    def reduce(df: pd.DataFrame):
        uniques = QMS.find_uniques(df.Timestamp.to_numpy())
        mean_data = QMS.mean_of_lines(df.to_numpy()[:, 1:].astype(float), uniques)
        index_data = df.Timestamp.iloc[uniques[:-1]]
        new_df = pd.DataFrame(mean_data, columns=df.columns[1:])
        new_df['Timestamp'] = index_data.to_numpy()
        return new_df
    
class MetaParameters:
    meta: str
    unit: str
    precision: int
    
    def __init__(self, meta, unit, precision) -> None:
        # e.g. meta='T_sample', unit=C, precision='0'
        self.meta=meta
        self.unit = unit
        self.precision = precision
        
    def __eq__(self, other: object) -> bool:
        equal_things = ['meta', 'unit','precision']
        return np.all([self.__getattribute__(thing)==other.__getattribute__(thing) for thing in equal_things])
