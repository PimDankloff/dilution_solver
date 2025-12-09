import pandas as pd
import numpy as np
from dilution_solver.doe import random_design

stock_info = pd.read_csv("data/stocks_info.csv")

high = stock_info["concentration"].to_list()
low = np.zeros(shape=len(high))

x =random_design(low=low, high=high, n_samples=5)
print(x)
print(2)