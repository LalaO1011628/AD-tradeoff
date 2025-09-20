import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
import multiprocessing
import time
from scipy.optimize import minimize

def objective(weight, cov_matrix):
    
    MSEcomb = np.dot(np.dot(weight.T,cov_matrix),weight)
    
    return MSEcomb

def accuracy_vector(data):
    
    mse_vec = np.mean(data**2, axis = 0)
    
    return mse_vec
    
def diversity_matrix(data):
    n = data.shape[1]
    diversity_matrix = np.zeros([n,n])
    for i in range(n):
        for j in range(n):
            diversity_matrix[i,j] = np.mean((data[:, i] - data[:, j]) ** 2)
    
    return diversity_matrix

plt.rcParams['font.family'] = 'Times New Roman'

k = 5; n = 10
iteration = 1000
nclist = 100
clist = np.linspace(0, 1, nclist)
np.random.seed(42)

corr_diag = 1 ; corr_coef = 0.0
matrix_corr = corr_coef * np.ones((k, 1)) @ np.ones((1, k))
np.fill_diagonal(matrix_corr, 1)

cov_orininal = np.zeros((k, k))
for i in range(k):
    cov_orininal[i,i] = 1 + 0.01 *i

for l in range(k):
    for j in range(k):
        if l != j:
            cov_orininal[l,j] = corr_coef * np.sqrt(cov_orininal[l,l] * cov_orininal[j,j])


def single_simulation(n, k, cov_orininal):
    
    ow_array = []; ew_array = []; sw_array = []

    sample = np.random.multivariate_normal(np.zeros(k), cov_orininal, (n, ))

    l = np.ones(k); ew = 1/k * l
    bounds = [(0,1)] * k
    cov_mat = 1/n * np.dot(sample.T, sample)

    solution = minimize(objective, ew, args = (cov_mat),
                        bounds = bounds, constraints = [{'type':'eq','fun': lambda w: np.sum(w)-1}], method = 'SLSQP')
    ow = solution.x
    
    for lambd in clist: # changing \lambda
        sw = lambd * ew + (1-lambd) * ow
        
        ow_array.append(ow)
        ew_array.append(ew)
        sw_array.append(sw)
        
    ow_array = (np.array(ow_array).reshape(nclist, k))
    ew_array = (np.array(ew_array).reshape(nclist, k))
    sw_array = (np.array(sw_array).reshape(nclist, k))
    
    ow_mse = (ow_array.reshape(nclist, 1, k) @ cov_orininal.reshape(1, k, k)
           @ ow_array.reshape(nclist, k, 1)).reshape(nclist)
    ew_mse = (ew_array.reshape(nclist, 1, k) @ cov_orininal.reshape(1, k, k)
           @ ew_array.reshape(nclist, k, 1)).reshape(nclist)
    sw_mse = (sw_array.reshape(nclist, 1, k) @ cov_orininal.reshape(1, k, k)
           @ sw_array.reshape(nclist, k, 1)).reshape(nclist)
        
    return [ow_array, ew_array, sw_array,
            ow_mse, ew_mse, sw_mse]

num_cores = 10
print('num_cores',num_cores)
print('n, corr_coef', n, corr_coef)
print('cov_orininal')
print(cov_orininal)
time_start = time.time()
# 使用最大核心数，多核cpu计算
finalresult = Parallel(n_jobs=num_cores)(delayed(single_simulation)(n, k, cov_orininal) for i in range(iteration))

time_end = time.time()    #结束计时
time_c= time_end - time_start   #运行所花时间
print('time cost', time_c, 's')
print('')

finaowmse = []
finaewmse = []
finaswmse = []

finaow = []
finaew = []
finasw = []

for item in finalresult:
    finaow.append(np.array(item[0], dtype=np.float64))
    finaew.append(np.array(item[1], dtype=np.float64))
    finasw.append(np.array(item[2], dtype=np.float64))
    
    finaowmse.append(np.array(item[3], dtype=np.float64))
    finaewmse.append(np.array(item[4], dtype=np.float64))
    finaswmse.append(np.array(item[5], dtype=np.float64))
    

finaowmse = np.array(finaowmse, dtype=np.float64)
finaewmse = np.array(finaewmse, dtype=np.float64)
finaswmse = np.array(finaswmse, dtype=np.float64)
finaowmse = finaowmse.mean(axis=0)
finaewmse = finaewmse.mean(axis=0)
finaswmse = finaswmse.mean(axis=0)

linewidth = 1.5
plt.figure(dpi=300,figsize=(10,6))
plt.plot(clist,  finaowmse,c = 'blue', alpha=0.8, linewidth = linewidth, label='OWs')
plt.plot(clist,  finaewmse,c = 'green', alpha=0.8, linewidth = linewidth, label='EWs')
plt.plot(clist,  finaswmse,c = 'red', alpha=0.8, linewidth = linewidth, label='SWs')

#plt.title(r"$\mathit{MSEens}$")
plt.xlabel(r"$\lambda$", fontsize = 20)
plt.ylabel('E(SE)', fontsize = 25)
plt.tick_params(axis='both', labelsize=20) 
plt.legend(loc='best', borderaxespad=0, fontsize=20)

plt.show()
