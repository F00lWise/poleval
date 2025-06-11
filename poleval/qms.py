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
        """Class to handle the meta data files we generate during beamtimes. It contains data from the experiment including QMS readings, hence its name.
        Critical: mtimes of the files need to be original - be sure to watch out that time stamps are not modified from your raw data. 
        The file location is set in ExperimentConfig to enable an easy retrieval.
        Args:
            filename (str): name of the QMS File including path.
            tz (str): a valid time zone string as given in ExperimentConfig
            duplicates_strategy (str): a valid strategy to enable handling of duplicated time stamps in the QMS file. Check self.duplicates_strategies for more info.
        """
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
            df.rename(columns={"time_ms  ": "time_ms"}, inplace=True) ## somebody had fun setting time_ms with two extra spaces... lets get rid of that
        if len(df) > len(set(df.Timestamp)):
            warnings.warn(f"QMS Time stamps not unique, using strategy: {self.duplicates_strategy}")
            match self.duplicates_strategy:
                case "interpolate":
                    df.Timestamp = pd.date_range(df.Timestamp.iloc[0], df.Timestamp.iloc[-1], periods=len(df), unit="ms")
                case "reduce":
                    df = self.reduce(df)
        df.set_index(pd.to_datetime(df.Timestamp), inplace=True)
        self.df = df.tz_localize(tz)
        self.qms_start = self.df.index[0]
        self.qms_end = self.df.index[-1]

    def get_time_index(self, seq_start: pd.Timestamp, seq_end: pd.Timestamp) -> np.ndarray:
        """Returns a slice of times betwween seq_start and seq_end in self.df.
        Args:
            seq_start (pd.Timestamp): Start time.
            seq_end (pd.Timestamp): End time.
        """
        assert seq_start >= self.qms_start and seq_end <= self.qms_end, "Assert time window in qms file." 
        return self.df.index.get_indexer([seq_start, seq_end], method='nearest')
    
    def avg_time(self, col: str, idx: list[int]) -> np.ndarray:
        """Returns the mean of col in the iloc range from idx[0] to idx[1], closely related to self.get_time_index
        Args:
            col (str): Name of a column to operate on in self.df
            idx (list[int]): List with two entries, 0: from, 1: to
        """
        assert col in self.df.columns, "You're requesting a column that does not exist"
        return self.df[col].iloc[idx[0]:idx[1]].mean()

    @staticmethod   
    @njit
    def find_uniques(t):
        """Returns the unique entries in the ndarray of times.
        Args:
            t (np.ndarray): Times in the Timestamp column.
        """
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
    def mean_of_lines(data: pd.DataFrame, uniques: np.ndarray) -> np.ndarray:
        """Returns an average of all duplicate times in data
        Args:
            data (pd.DataFrame): Times in the Timestamp column.
            uniques (np.ndarray): Location of first line where one unique time stamp is found.
        """
        starts = uniques[:-1]
        ends = uniques[1:]
        n = len(starts) # + 1 
        mean_data = np.zeros((n, data.shape[1]))
        for i, (start, end) in enumerate(zip(starts, ends)):
            mean_data[i] = np.sum(data[start:end], axis=0) / (end - start)
        return mean_data

    @staticmethod
    def reduce(df: pd.DataFrame) -> pd.DataFrame:
        """Works on the current data frame and removes all duplicates in the Timestamp column by taking a mean of all duplicated time stamps and therefore returns a df that only has unique time stamps
        We call njitted functions because some datafiles can be Gigabytes large and well.... its faster :)
        Args:
            df (pd.DataFrame): DataFrame with potentially duplicated Timestamps
        """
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
        """A simple class to define a column ("meta") that should be evaluated, what unit should be printed to it and what precision after the comma should be displayed."""
        # e.g. meta='T_sample', unit=C, precision='0'
        self.meta=meta
        self.unit = unit
        self.precision = precision
        
    def __eq__(self, other: object) -> bool:
        equal_things = ['meta', 'unit','precision']
        return np.all([self.__getattribute__(thing)==other.__getattribute__(thing) for thing in equal_things])
