clear;
close all;
clc;





%train set path
path_c_tr = 'D:\Johnson\NTU\Msc\Sem1\EE6483 AI and Data Mining\Homework 6483\Mini Project\Option 2\datasets\train\cat';
path_d_tr = 'D:\Johnson\NTU\Msc\Sem1\EE6483 AI and Data Mining\Homework 6483\Mini Project\Option 2\datasets\train\dog';

%validation set path
path_c_val = 'D:\Johnson\NTU\Msc\Sem1\EE6483 AI and Data Mining\Homework 6483\Mini Project\Option 2\datasets\val\cat';
path_d_val = 'D:\Johnson\NTU\Msc\Sem1\EE6483 AI and Data Mining\Homework 6483\Mini Project\Option 2\datasets\val\dog';

%test set path
path_te = 'D:\Johnson\NTU\Msc\Sem1\EE6483 AI and Data Mining\Homework 6483\Mini Project\Option 2\datasets\test';

file_c_tr = dir(fullfile(path_c_tr, '*.jpg'));
file_d_tr = dir(fullfile(path_d_tr, '*.jpg'));

file_c_val = dir(fullfile(path_c_val, '*.jpg'));
file_d_val = dir(fullfile(path_d_val, '*.jpg'));

file_te = dir(fullfile(path_te, '*.jpg'));

%train set max: 10000
num_c_tr = 4900;
num_d_tr = 4900;
%validation set max: 2500
num_c_val = 2100;
num_d_val = 2100;

%test set max: 500
num_te = 50;





%target image size
target_size = [100, 100];

%load cat train set and resize
for i = 1:num_c_tr
    img_path = fullfile(path_c_tr, file_c_tr(i).name);
    img = imread(img_path);

    img_resized = imresize(img, target_size);
    
    img_db = [img_resized(:, :, 1), img_resized(:, :, 2), img_resized(:, :, 3)];
    data_c_tr(i, :) = img_db(:);
end

%load dog train set and resize
for i = 1:num_d_tr
    img_path = fullfile(path_d_tr, file_d_tr(i).name);
    img = imread(img_path);

    img_resized = imresize(img, target_size);
    
    img_db = [img_resized(:, :, 1), img_resized(:, :, 2), img_resized(:, :, 3)];
    data_d_tr(i, :) = img_db(:);
end

%load cat validation set and resize
for i = 1:num_c_val
    img_path = fullfile(path_c_val, file_c_val(i).name);
    img = imread(img_path);

    img_resized = imresize(img, target_size);
    
    img_db = [img_resized(:, :, 1), img_resized(:, :, 2), img_resized(:, :, 3)];
    data_c_val(i, :) = img_db(:);
end

%load dog validation set and resize
for i = 1:num_d_val
    img_path = fullfile(path_d_val, file_d_val(i).name);
    img = imread(img_path);

    img_resized = imresize(img, target_size);
    
    img_db = [img_resized(:, :, 1), img_resized(:, :, 2), img_resized(:, :, 3)];
    data_d_val(i, :) = img_db(:);
end

%load test set and resize
for i = 1:num_te
    img_path = fullfile(path_te, file_te(i).name);
    img = imread(img_path);

    img_resized = imresize(img, target_size);
    
    img_db = [img_resized(:, :, 1), img_resized(:, :, 2), img_resized(:, :, 3)];
    data_te(i, :) = img_db(:);
end

%convert data format
data_c_tr = double(data_c_tr);
data_d_tr = double(data_d_tr);
data_c_val = double(data_c_val);
data_d_val = double(data_d_val);
data_te = double(data_te);

%train data and validation data
data_tr = [data_c_tr; data_d_tr];
data_val = [data_c_val; data_d_val];

%label, 1 = cat, 2 = dog
labels_tr = [ones(size(data_c_tr, 1), 1); 2 * ones(size(data_d_tr, 1), 1)];
labels_val = [ones(size(data_c_val, 1), 1); 2 * ones(size(data_d_val, 1), 1)];





%centralize data
mu_tr = mean(data_tr);
data_ctrl_tr = data_tr - mu_tr;

%apply PCA to reduce data dimensionality
[coeff, score, latent] = pca(data_ctrl_tr);

%transfer train set and validation set
d = 100; %number of principal component can be selected
%obtian data after PCA
data_tr_pca = score(:, 1:d);
data_val_pca = (data_val - mu_tr) * coeff (:, 1:d);
data_te_pca = (data_te - mu_tr) * coeff(:, 1:d);

data_c_tr_pca = data_tr_pca(1:num_c_tr, :);
data_d_tr_pca = data_tr_pca(num_c_tr + 1 : num_c_tr + num_d_tr, :);
data_c_val_pca = data_val_pca(1:num_c_val, :);
data_d_val_pca = data_val_pca(num_c_val + 1 : num_c_val + num_d_val, :);

%compute mean and covariance of each class after PCA
mu_c_tr_pca = mean(data_c_tr_pca);
mu_d_tr_pca = mean(data_d_tr_pca);

cov_c_tr_pca = cov(data_c_tr_pca);
cov_d_tr_pca = cov(data_d_tr_pca);





%labels for prediction on validationset
labels_pred = zeros(size(labels_val));

%compute Mahalanobis distance,compare, and classify for validation set
for i = 1:size(data_val_pca)
    x = data_val_pca(i, :);
    d1 = (x - mu_c_tr_pca) / cov_c_tr_pca * (x - mu_c_tr_pca)';
    d2 = (x - mu_d_tr_pca) / cov_d_tr_pca * (x - mu_c_tr_pca)';
    
    if d1 < d2
        labels_pred(i) = 1;
    else
        labels_pred(i) = 2;
    end
end

%compute Mahalanobis distance,compare, and classify for test set
labels_te = zeros(num_te, 1);
for i = 1:num_te
    x = data_te_pca(i, :);
    d1 = (x - mu_c_tr_pca) / cov_c_tr_pca * (x - mu_c_tr_pca)';
    d2 = (x - mu_d_tr_pca) / cov_d_tr_pca * (x - mu_c_tr_pca)';

    if d1 < d2
        labels_te(i) = 1;
    else
        labels_te(i) = 2;
    end
end

%compute reconstructio error
data_tr_recon = score(:, 1:d) * coeff(:, 1:d)' + mu_tr;
e_recon = mean(mean(data_tr_recon - data_tr).^2);

%compute classificatio accuracy
ac_val = mean(labels_pred == labels_val) * 100;
fprintf('Classification Accuracy on Validation Set = %.2f%%\n', ac_val);

























