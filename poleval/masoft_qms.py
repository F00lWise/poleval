from scipy.signal import savgol_filter
import pandas as pd
from matplotlib import pyplot as plt 

class MasoftQMS():
    df: pd.DataFrame
    window_length:int = 51
    polyorder:int = 1
    
    def __init__(self, filename):
        header = self.get_header_offset(filename)
        self.df = pd.read_csv(filename, header=header, sep=";")
        datetime= self.get_datetime(filename)
        self.df.Time = datetime + pd.to_timedelta(self.df.ms, unit="ms")
    
    @staticmethod
    def get_header_offset(filename):
        with open(filename) as f:
            f.readline()
            header = int(f.readline().split(";")[1]) + 1
        return header
    
    @staticmethod
    def get_datetime(filename):
         with open(filename) as f:
            f.readline()
            f.readline()
            s = f.readline().split(";")
            date = s[1]
            time = s[3]
            return pd.Timestamp(f"{date}T{time}")
         
    def set_interpolation(self, win:int, poly:int):
        """ Set the interpolation settings"""
        self.window_length = win
        self.polyorder = poly
    
    def interpolate(self, x):
        return savgol_filter(x, self.window_length, self.polyorder)
    
    def interpolate_df(self):
        """Interpolates from columns 2..end-2 because Masoft always starts with Time and ms and has an extra separator at the end plus we add timestamp"""
        cols = self.df.columns
        for col in cols[2:-2]: 
            self.df[col] = self.interpolate(self.df[col])

    def plot(self, axes=None):
        if axes is None:
            _, axs = plt.subplots(2, 4, figsize=(16,12)) # very hard coded here..
            axs = axs.flatten()
        gases = list(self.df.keys())[2:-1]

        for ax, gas in zip(axs, gases):
            ax.plot(self.df.Time, self.df[gas])
            ax.set_title(gas)
        plt.tight_layout()
        return axs