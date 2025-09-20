function output = diversity(error_matrix)
    sample = size(error_matrix,1); num = size(error_matrix,2);
    
    error_square_matrix = zeros(num,num);
    for i = 1:num
        for j = 1:num
            error_square_matrix(i,j) = sum((error_matrix(:,i) - error_matrix(:,j)).^2) / sample;
        end
    end

    output = error_square_matrix;
end

