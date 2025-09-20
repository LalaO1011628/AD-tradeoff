import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
import multiprocessing
import time
from scipy.optimize import minimize

# define MSE_ens
def objective(weight, cov_matrix):
    
    MSEcomb = np.dot(np.dot(weight.T,cov_matrix),weight)
    
    return MSEcomb

# define error vector S
def accuracy_vector(data):
    
    mse_vec = np.mean(data**2, axis = 0)
    
    return mse_vec
    
# define diversity matrix D
def diversity_matrix(data):
    n = data.shape[1]
    diversity_matrix = np.zeros([n,n])
    for i in range(n):
        for j in range(n):
            diversity_matrix[i,j] = np.mean((data[:, i] - data[:, j]) ** 2)
    
    return diversity_matrix


k = 5; n = 10 # k: the number of submodels; n: sample size
iteration = 1000
np.random.seed(42)

mseExp = []; accExp = []; divExp = []

# generate correlation matrix
corr_diag = 1 ; corr_coef = 0.0 ; noise = 0.05
sigma_array = np.sqrt(np.array(corr_diag)).reshape(-1,1)
matrix_corr = corr_coef * np.ones((k, 1)) @ np.ones((1, k))
np.fill_diagonal(matrix_corr, 1)

cov_orininal = np.zeros((k, k))
for i in range(k):
    cov_orininal[i,i] = 1 + 0.05*i

for l in range(k):
    for j in range(k):
        if l != j:
            cov_orininal[l,j] = corr_coef * np.sqrt(cov_orininal[l,l] * cov_orininal[j,j])
            
# define funtion for a single simulation
def single_simulation(n, k, cov_orininal):

# sampling
    sample_train = np.random.multivariate_normal(np.zeros(k), cov_orininal, (n, ))
    sample_valid = np.random.multivariate_normal(np.zeros(k), cov_orininal, (n, )) + noise * np.random.normal(1, 1, (n, k))
    sample_test = np.random.multivariate_normal(np.zeros(k), cov_orininal, (n, ))
    
    l = np.ones(k); ew = 1/k * l
    bounds = [(0,1)] * k
    
    # estimate covariance matrix
    train_cov = 1/n * np.dot(sample_train.T, sample_train)
    valid_cov = 1/n * np.dot(sample_valid.T, sample_valid) 
    test_cov = 1/n * np.dot(sample_test.T, sample_test)

    # OW
    solution = minimize(objective, ew, args = (train_cov),
                        bounds = bounds, constraints = [{'type':'eq','fun': lambda w: np.sum(w)-1}], method = 'SLSQP')
    ow = solution.x
    
    S_valid = accuracy_vector(sample_valid)
    D_valid = diversity_matrix(sample_valid)
    
    S_test = accuracy_vector(sample_test)
    D_test = diversity_matrix(sample_test)
    
    o_e = ew - ow
    
    # compute shrinkage factor \lambda
    lambd = np.dot(o_e.T, (S_valid - np.dot(D_valid, ow))) / np.dot(np.dot(o_e.T, D_valid), o_e)
    if lambd > 1:
        lambd = 1
    elif lambd < 0:
        lambd = 0
    
    sw = lambd * ew + (1 - lambd) * ow
    
    ow_mse = np.dot(np.dot(ow.T,test_cov), ow)
    ew_mse = np.dot(np.dot(ew.T,test_cov), ew)
    sw_mse = np.dot(np.dot(sw.T,test_cov), sw)
    
    ow_acc = np.dot(ow.T,S_test); ow_div = np.dot(np.dot(ow.T,D_test),ow) 
    ew_acc = np.dot(ew.T,S_test); ew_div = np.dot(np.dot(ew.T,D_test),ew)
    sw_acc = np.dot(sw.T,S_test); sw_div = np.dot(np.dot(sw.T,D_test),sw)
    
    return [ow, ow_mse, ow_acc, ow_div,
            ew, ew_mse, ew_acc, ew_div,
            sw, sw_mse, sw_acc, sw_div,
            lambd]

num_cores = multiprocessing.cpu_count()
print('num_cores',num_cores)
print('n, corr_coef', n, corr_coef)
print('cov_orininal')
print(cov_orininal)
time_start = time.time()

finalresult = Parallel(n_jobs=num_cores)(delayed(single_simulation)(n, k, cov_orininal) for i in range(iteration))

time_end = time.time()    
time_c= time_end - time_start   
print('time cost', time_c, 's')
print('')

owList = []
owmseList = []
owaccList = []
owdivList = []

ewList = []
ewmseList = []
ewaccList = []
ewdivList = []

swList = []
swmseList = []
swaccList = []
swdivList = []

lambdList = []

for item in finalresult:
    owList.append(np.array(item[0], dtype = np.float64))
    owmseList.append(np.array(item[1], dtype=np.float64))
    owaccList.append(np.array(item[2], dtype=np.float64))
    owdivList.append(np.array(item[3], dtype=np.float64))
    
    ewList.append(np.array(item[4], dtype=np.float64))
    ewmseList.append(np.array(item[5], dtype=np.float64))
    ewaccList.append(np.array(item[6], dtype=np.float64))
    ewdivList.append(np.array(item[7], dtype=np.float64))
    
    swList.append(np.array(item[8], dtype=np.float64))
    swmseList.append(np.array(item[9], dtype=np.float64))
    swaccList.append(np.array(item[10], dtype=np.float64))
    swdivList.append(np.array(item[11], dtype=np.float64))
    
    lambdList.append(np.array(item[12], dtype=np.float64))


owList = np.array(owList, dtype = np.float64)  
owmseList = np.array(owmseList, dtype = np.float64)  
owaccList = np.array(owaccList, dtype = np.float64)
owdivList = np.array(owdivList, dtype = np.float64)

ewList = np.array(ewList, dtype = np.float64)  
ewmseList = np.array(ewmseList, dtype = np.float64)  
ewaccList = np.array(ewaccList, dtype = np.float64)
ewdivList = np.array(ewdivList, dtype = np.float64)

swList = np.array(swList, dtype = np.float64)  
swmseList = np.array(swmseList, dtype = np.float64)  
swaccList = np.array(swaccList, dtype = np.float64)
swdivList = np.array(swdivList, dtype = np.float64)

lambdList = np.array(lambdList, dtype = np.float64)

# 求期望
owmseExp = np.mean(owmseList)
owaccExp = np.mean(owaccList)
owdivExp = np.mean(owdivList)
mseExp.append(owmseExp)
accExp.append(owaccExp)
divExp.append(owdivExp)

ewmseExp = np.mean(ewmseList)
ewaccExp = np.mean(ewaccList)
ewdivExp = np.mean(ewdivList)
mseExp.append(ewmseExp)
accExp.append(ewaccExp)
divExp.append(ewdivExp)

swmseExp = np.mean(swmseList)
swaccExp = np.mean(swaccList)
swdivExp = np.mean(swdivList)
mseExp.append(swmseExp)
accExp.append(swaccExp)
divExp.append(swdivExp)

mseExp = np.array(mseExp)
accExp = np.array(accExp)
divExp = np.array(divExp)