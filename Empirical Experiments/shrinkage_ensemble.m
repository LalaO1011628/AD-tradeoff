tic
lambda_list = []; sec_diff_list =[];
owmse_list = []; ewmse_list =[]; shrmse_list = []; 
owacc_list = []; ewacc_list = []; shracc_list = []; owdiv_list = []; ewdiv_list = []; shrdiv_list = []; 
train_owacc_list = []; train_ewacc_list = []; train_shracc_list = []; train_owdiv_list = []; train_ewdiv_list = []; train_shrdiv_list = [];


% 读入uci
file_path = 'C:\Users\001\Desktop\论文\Accuracy-Diversity trade-off\error_Valuation6_var.xlsx';
sheet_name1 = '训练集';
sheet_name2 = '验证集1';
sheet_name3 = '测试集1';

train = readtable(file_path,'Sheet',sheet_name1,'ReadVariableNames',true);
train = table2array(train);
valid = readtable(file_path,'Sheet',sheet_name2,'ReadVariableNames',true);
valid = table2array(valid);
test = readtable(file_path,'Sheet',sheet_name3,'ReadVariableNames',true);
test = table2array(test);

num = size(train,2);

for i = 1:num
    % calcualte error matrix
    error_train = train(:,1:i);
    error_valid = valid(:,1:i);
    error_test = test(:,1:i);
    sample_train = size(error_train,1); sample_valid = size(error_valid,1); sample_test = size(error_test,1); 
    
    c_train = 1/sample_train * (error_train' * error_train);
    c_valid = 1/sample_valid * (error_valid' * error_valid);
    c_test = 1/sample_test * (error_test' * error_test);

    % calcualte correlation matrix and covariance matrix
    correlation_train = corrcoef(train);
    covariance_train = var(train);
    correlation_valid = corrcoef(valid);
    covariance_valid = var(valid);
    correlation_test = corrcoef(test);
    covariance_test = var(test);
    
    l = ones(i,1);
    ew = 1/i * l;
    ow = quadprog(c_train,[],[],[],ones(1,i),1,zeros(i,1),ones(i,1));
  
    % Accuracy-Diversity trade-off
    % calcualte error vector and diversity matrix
    average_train = aveerror(error_train);
    diversity_train = diversity(error_train);
    average_valid= aveerror(error_valid);
    diversity_valid = diversity(error_valid);
    average_test= aveerror(error_test);
    diversity_test = diversity(error_test);
   
    % calulate shrinkage foctor lambda and shrinakge weights
    lambda = ((ew' - ow') * (average_valid - diversity_valid *  ow)) / ((ew' - ow') * diversity_valid * (ew - ow));
   
    if lambda < 0
        lambda = max(0,lambda);
    else
        lambda = min(lambda,1);
    end
    
    lambda_list = [lambda_list,lambda];
    shrweight = lambda * ew + (1 - lambda) * ow;
   
    % calculate MSE_ens, global error and global diversity
    owacc = ow' * average_test;
    ewacc = ew' * average_test;
    shracc = shrweight' * average_test;
    owacc_list = [owacc_list,owacc];
    ewacc_list = [ewacc_list,ewacc];
    shracc_list = [shracc_list,shracc];

    owdiv = 1/2 * ow' * diversity_test * ow;
    ewdiv = 1/2 * ew' * diversity_test * ew;
    shrdiv = 1/2 * shrweight' * diversity_test * shrweight;
    owdiv_list = [owdiv_list,owdiv];
    ewdiv_list = [ewdiv_list,ewdiv];
    shrdiv_list = [shrdiv_list,shrdiv];

    owmse = owacc - owdiv;
    ewmse = ewacc - ewdiv;
    shrmse = shracc - shrdiv;
    owmse_list = [owmse_list,owmse];
    ewmse_list = [ewmse_list,ewmse];
    shrmse_list = [shrmse_list,shrmse];
end

elapsed_time = toc; 
fprintf('time cost: %.4f s\n', elapsed_time);