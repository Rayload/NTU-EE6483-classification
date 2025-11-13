clear;
close all;
clc;

%test set path
path_te = 'D:\Johnson\NTU\Msc\Sem1\EE6483 AI and Data Mining\Homework 6483\Mini Project\Option 2\datasets\test';
file_te = dir(fullfile(path_te, '*.jpg'));

num_te = 500;

%target image size
target_size = [100, 100];

%load test set and resize
for i = 1:num_te
    img_path = fullfile(path_te, file_te(i).name);
    img = imread(img_path);

    img_resized = imresize(img, target_size);
    
    img_db = [img_resized(:, :, 1), img_resized(:, :, 2), img_resized(:, :, 3)];
    data_te(i, :) = img_db(:);
end

data_te = reshape(data_te', [100, 100, 3, 500]);
data_te = double(data_te); 

load cdnet.mat;

labels_pred_te = zeros(500, 1);
labels_pred_te = classify(net, data_te, 'ExecutionEnvironment','gpu');
