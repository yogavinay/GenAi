import numpy as np
from scipy.stats import zscore

data = np.array([ 5,2,1,10, 12, 13, 15, 16, 18, 100])

z = zscore(data)
clean_data = data[abs(z) < 3]
clean_data
print(clean_data)
