clear;
close all;
clc;





% load images
load cifar-10-matlab\data_batch_1.mat
tr_1 = data;
label_tr_1 = labels;

load cifar-10-matlab\data_batch_2.mat
tr_2 = data;
label_tr_2 = labels;

load cifar-10-matlab\data_batch_3.mat
tr_3 = data;
label_tr_3 = labels;

load cifar-10-matlab\data_batch_4.mat
tr_4 = data;
label_tr_4 = labels;

load cifar-10-matlab\data_batch_5.mat
tr_5 = data;
label_tr_5 = labels;

load cifar-10-matlab\test_batch.mat
data_te = data;
labels_te = labels;

% combine data into one
data_tr = [tr_1; tr_2; tr_3; tr_4; tr_5];
labels_tr = [label_tr_1; label_tr_2; label_tr_3; label_tr_4; label_tr_5];

% convert unit8 format to double format
data_tr = double(data_tr);
data_te = double(data_te);

% clear useless data
clear data;
clear labels;
clear batch_label;
clear tr_1;
clear tr_2;
clear tr_3;
clear tr_4;
clear tr_5;
clear label_tr_1;
clear label_tr_2;
clear label_tr_3;
clear label_tr_4;
clear label_tr_5;





% j: number of samples in each class
j = ones(10, 1);


% divide data according to label 0~9
for i = 1:10000
    if labels_tr(i) <= 4
        if labels_tr(i) <= 2
            if labels_tr(i) == 0
                data_tr_0(j(1), :) = data_tr(i, :);
                j(1) = j(1) + 1;

            elseif labels_tr(i) == 1
                data_tr_1(j(2), :) = data_tr(i, :);
                j(2) = j(2) + 1;

            else
                data_tr_2(j(3), :) = data_tr(i, :);
                j(3) = j(3) + 1;

            end

        elseif labels_tr(i) == 3
            data_tr_3(j(4), :) = data_tr(i, :);
            j(4) = j(4) + 1;

        else
            data_tr_4(j(5), :) = data_tr(i, :);
            j(5) = j(5) + 1;

        end

    else
        if labels_tr(i) <= 7
            if labels_tr(i) == 5
                data_tr_5(j(6), :) = data_tr(i, :);
                j(6) = j(6) + 1;

            elseif labels_tr(i) == 6
                data_tr_6(j(7), :) = data_tr(i, :);
                j(7) = j(7) + 1;

            else
                data_tr_7(j(8), :) = data_tr(i, :);
                j(8) = j(8) + 1;

            end
        elseif labels_tr(i) == 8
            data_tr_8(j(9), :) = data_tr(i, :);
            j(9) = j(9) + 1;

        else
            data_tr_9(j(10), :) = data_tr(i, :);
            j(10) = j(10) + 1;
        end
    end
end

% create a new data_tr of which the labels are sequential
clear data_tr;
data_tr = [data_tr_0; data_tr_1; data_tr_2; data_tr_3; data_tr_4; data_tr_5;...
    data_tr_6; data_tr_7; data_tr_8; data_tr_9];

% use accumulator to indicate start and end of each class in data_tr
acml = zeros(10, 1);
sum = 0;
for i = 1:10
    if i == 1
        acml(i) = j(i);
    else
        acml(i) = acml(i - 1) + j(i);
    end
end





% compute mean and centralize data
mu_tr = mean(data_tr);
data_ctrl_tr = data_tr - mu_tr;

% apply PCA to reduce data dimensionality
[coeff, score, latent] = pca(data_ctrl_tr);

% transfer train set and test set
d = 50; % number of principal component can be selected
data_tr_pca = score(:, 1:d);

data_tr_0_pca = data_tr_pca(1 : acml(1));
data_tr_1_pca = data_tr_pca(acml(1) + 1 : acml(2));
data_tr_2_pca = data_tr_pca(acml(2) + 1 : acml(3));
data_tr_3_pca = data_tr_pca(acml(3) + 1 : acml(4));
data_tr_4_pca = data_tr_pca(acml(4) + 1 : acml(5));
data_tr_5_pca = data_tr_pca(acml(5) + 1 : acml(6));
data_tr_6_pca = data_tr_pca(acml(6) + 1 : acml(7));
data_tr_7_pca = data_tr_pca(acml(7) + 1 : acml(8));
data_tr_8_pca = data_tr_pca(acml(8) + 1 : acml(9));
data_tr_9_pca = data_tr_pca(acml(9) + 1 : acml(10));

data_te_pca = (data_te - mu_tr) * coeff (:, 1:d);

% compute mean and covariance of each class after PCA
mu_0_tr_pca = mean(data_tr_0_pca);
mu_1_tr_pca = mean(data_tr_1_pca);
mu_2_tr_pca = mean(data_tr_2_pca);
mu_3_tr_pca = mean(data_tr_3_pca);
mu_4_tr_pca = mean(data_tr_4_pca);
mu_5_tr_pca = mean(data_tr_5_pca);
mu_6_tr_pca = mean(data_tr_6_pca);
mu_7_tr_pca = mean(data_tr_7_pca);
mu_8_tr_pca = mean(data_tr_8_pca);
mu_9_tr_pca = mean(data_tr_9_pca);

cov_0_tr_pca = cov(data_tr_0_pca);
cov_1_tr_pca = cov(data_tr_1_pca);
cov_2_tr_pca = cov(data_tr_2_pca);
cov_3_tr_pca = cov(data_tr_3_pca);
cov_4_tr_pca = cov(data_tr_4_pca);
cov_5_tr_pca = cov(data_tr_5_pca);
cov_6_tr_pca = cov(data_tr_6_pca);
cov_7_tr_pca = cov(data_tr_7_pca);
cov_8_tr_pca = cov(data_tr_8_pca);
cov_9_tr_pca = cov(data_tr_9_pca);





% labels for prediction
labels_pred = zeros(size(labels_te));

% compute Mahalanobis distance, compare, and classify for test set
for i = size(data_te_pca)
    x = data_te_pca(i, :);
    d0 = (x - mu_0_tr_pca) / cov_0_tr_pca * (x - mu_0_tr_pca)';
    d1 = (x - mu_1_tr_pca) / cov_1_tr_pca * (x - mu_1_tr_pca)';
    d2 = (x - mu_2_tr_pca) / cov_2_tr_pca * (x - mu_2_tr_pca)';
    d3 = (x - mu_3_tr_pca) / cov_3_tr_pca * (x - mu_3_tr_pca)';
    d4 = (x - mu_4_tr_pca) / cov_4_tr_pca * (x - mu_4_tr_pca)';
    d5 = (x - mu_5_tr_pca) / cov_5_tr_pca * (x - mu_5_tr_pca)';
    d6 = (x - mu_6_tr_pca) / cov_6_tr_pca * (x - mu_6_tr_pca)';
    d7 = (x - mu_7_tr_pca) / cov_7_tr_pca * (x - mu_7_tr_pca)';
    d8 = (x - mu_8_tr_pca) / cov_8_tr_pca * (x - mu_8_tr_pca)';
    d9 = (x - mu_9_tr_pca) / cov_9_tr_pca * (x - mu_9_tr_pca)';

    D = [d0; d1; d2; d3; d4; d5; d6; d7; d8; d9];
    dm = max(D);

    for j = 0:9
        if dm == D(j+1)
            labels_pred(i) = j;
        end
    end

end

ac_te = mean(labels_pred == labels_te) * 100;
fprintf('Classification Accuracy on Validation Set = %.2f%%\n', ac_te);





