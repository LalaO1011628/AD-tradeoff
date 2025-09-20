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


k = 100; n = 1000
iteration = 1000
nclist = 100
clist = np.linspace(0.01, 0.5, nclist)
corr_coef = 0.9
np.random.seed(42)

def single_simulation(n, k):

    ow_array = []; ew_array = []; sw_array = []  

    matrix_corr = corr_coef * np.ones((k, 1)) @ np.ones((1, k))
    np.fill_diagonal(matrix_corr, 1)

    for var in clist: # changing var
        cov_orininal = np.zeros((k, k))
        for i in range(k):
            cov_orininal[i,i] = 1 + var*i
            
        for l in range(k):
            for j in range(k):
                if l != j:
                    cov_orininal[l,j] = corr_coef * np.sqrt(cov_orininal[l,l] * cov_orininal[j,j])
                    
        sample_train = np.random.multivariate_normal(np.zeros(k), cov_orininal, (n, ))
        sample_valid = np.random.multivariate_normal(np.zeros(k), cov_orininal, (n, ))
        sample_test = np.random.multivariate_normal(np.zeros(k), cov_orininal, (n, ))
    
        l = np.ones(k); ew = 1/k * l
        bounds = [(0,1)] * k
        
        cov_train = 1/n * np.dot(sample_train.T, sample_train)
        cov_test = 1/n * np.dot(sample_test.T, sample_test)
    
        solution = minimize(objective, ew, args = (cov_train),
                            bounds = bounds, constraints = [{'type':'eq','fun': lambda w: np.sum(w)-1}], method = 'SLSQP')
        ow = solution.x
    
        S_valid = accuracy_vector(sample_valid)
        D_valid = diversity_matrix(sample_valid)
        
        o_e = ew - ow
        
        lambd = np.dot(o_e.T, (S_valid - np.dot(D_valid, ow))) / np.dot(np.dot(o_e.T, D_valid), o_e)
        if lambd > 1:
            lambd = 1
        elif lambd < 0:
            lambd = 0
        
        sw = lambd * ew + (1 - lambd) * ow
        
        ow_array.append(ow)
        ew_array.append(ew)
        sw_array.append(sw)
     
    S_test = accuracy_vector(sample_test)
    D_test = diversity_matrix(sample_test)    
    
    ow_array = (np.array(ow_array).reshape(nclist, k))
    ew_array = (np.array(ew_array).reshape(nclist, k))
    sw_array = (np.array(sw_array).reshape(nclist, k))
    
    ow_mse = (ow_array.reshape(nclist, 1, k) @ cov_test.reshape(1, k, k)
           @ ow_array.reshape(nclist, k, 1)).reshape(nclist)
    ew_mse = (ew_array.reshape(nclist, 1, k) @ cov_test.reshape(1, k, k)
           @ ew_array.reshape(nclist, k, 1)).reshape(nclist)
    sw_mse = (sw_array.reshape(nclist, 1, k) @ cov_test.reshape(1, k, k)
           @ sw_array.reshape(nclist, k, 1)).reshape(nclist)
    
    ow_acc = (ow_array.reshape(nclist, 1, k) @ S_test.reshape(k, 1)).reshape(nclist)
    ew_acc = (ew_array.reshape(nclist, 1, k) @ S_test.reshape(k, 1)).reshape(nclist)
    sw_acc = (sw_array.reshape(nclist, 1, k) @ S_test.reshape(k, 1)).reshape(nclist)

    ow_div = (ow_array.reshape(nclist, 1, k) @ D_test.reshape(1, k, k)
           @ ow_array.reshape(nclist, k, 1)).reshape(nclist)
    ew_div = (ew_array.reshape(nclist, 1, k) @ D_test.reshape(1, k, k)
           @ ew_array.reshape(nclist, k, 1)).reshape(nclist)
    sw_div = (sw_array.reshape(nclist, 1, k) @ D_test.reshape(1, k, k)
           @ sw_array.reshape(nclist, k, 1)).reshape(nclist)        
                     
    return [ow, ow_mse, ow_acc, ow_div,
            ew, ew_mse, ew_acc, ew_div,
            sw, sw_mse, sw_acc, sw_div,
            lambd]

num_cores = 10
print('num_cores',num_cores)

time_start = time.time()

finalresult = Parallel(n_jobs=num_cores)(delayed(single_simulation)(n,k) for i in range(iteration))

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

owmseExp = owmseList.mean(axis = 0) 
owaccExp = owaccList.mean(axis = 0) 
owdivExp = owdivList.mean(axis = 0) 

ewList = np.array(ewList, dtype = np.float64)  
ewmseList = np.array(ewmseList, dtype = np.float64)  
ewaccList = np.array(ewaccList, dtype = np.float64)
ewdivList = np.array(ewdivList, dtype = np.float64)

ewmseExp = ewmseList.mean(axis = 0) 
ewaccExp = ewaccList.mean(axis = 0) 
ewdivExp = ewdivList.mean(axis = 0) 

swList = np.array(swList, dtype = np.float64)  
swmseList = np.array(swmseList, dtype = np.float64)  
swaccList = np.array(swaccList, dtype = np.float64)
swdivList = np.array(swdivList, dtype = np.float64)

swmseExp = swmseList.mean(axis = 0) 
swaccExp = swaccList.mean(axis = 0) 
swdivExp = swdivList.mean(axis = 0) 

lambdList = np.array(lambdList, dtype = np.float64)

linewidth = 1.5
plt.figure(dpi=300,figsize=(10,6))
plt.plot(clist,  owmseExp,c = 'blue', alpha=0.8, linewidth = linewidth, label='OWs')
plt.plot(clist,  ewmseExp,c = 'green', alpha=0.8, linewidth = linewidth, label='EWs')
plt.plot(clist,  swmseExp,c = 'red', alpha=0.8, linewidth = linewidth, label='SWs')

#plt.title(r"$\mathit{MSEens}$")
plt.xlabel(r"$var$", fontsize = 20)
plt.ylabel("$\mathit{MSEens}$", fontsize = 25)
plt.tick_params(axis='both', labelsize=20) 
plt.legend(loc='best', borderaxespad=0, fontsize=20)
plt.show()

plt.figure(dpi=300,figsize=(10,6))
plt.plot(clist,  owaccExp,c = 'blue', alpha=0.8, linewidth = linewidth, label='OWs')
plt.plot(clist,  ewaccExp,c = 'green', alpha=0.8, linewidth = linewidth, label='EWs')
plt.plot(clist,  swaccExp,c = 'red', alpha=0.8, linewidth = linewidth, label='SWs')

#plt.title(r"$\mathit{Global\ \quad Accuracy}$")
plt.xlabel(r"$var$", fontsize = 20)
plt.ylabel("$\mathit{Global\ \quad Error}$", fontsize = 25)
plt.tick_params(axis='both', labelsize=20) 
plt.legend(loc='best', borderaxespad=0, fontsize=20)
plt.show()

plt.figure(dpi=300,figsize=(10,6))
plt.plot(clist,  owdivExp,c = 'blue', alpha=0.8, linewidth = linewidth, label='OWs')
plt.plot(clist,  ewdivExp,c = 'green', alpha=0.8, linewidth = linewidth, label='EWs')
plt.plot(clist,  swdivExp,c = 'red', alpha=0.8, linewidth = linewidth, label='SWs')

#plt.title(r"$\mathit{Global\ \quad Diversity}$")
plt.xlabel(r"$var$", fontsize = 20)
plt.ylabel("$\mathit{Global\ \quad Diversity}$", fontsize = 25)
plt.tick_params(axis='both', labelsize=20)
plt.legend(loc='best', borderaxespad=0, fontsize=20)
