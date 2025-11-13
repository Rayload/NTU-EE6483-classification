clear;
close all;
clc;


%train set path
path_c_tr = 'D:\Johnson\NTU\Msc\Sem1\EE6483 AI and Data Mining\Homework 6483\Mini Project\Option 2\datasets\train\cat';
path_d_tr = 'D:\Johnson\NTU\Msc\Sem1\EE6483 AI and Data Mining\Homework 6483\Mini Project\Option 2\datasets\train\dog';

%validation set path
path_c_val = 'D:\Johnson\NTU\Msc\Sem1\EE6483 AI and Data Mining\Homework 6483\Mini Project\Option 2\datasets\val\cat';
path_d_val = 'D:\Johnson\NTU\Msc\Sem1\EE6483 AI and Data Mining\Homework 6483\Mini Project\Option 2\datasets\val\dog';

file_c_tr = dir(fullfile(path_c_tr, '*.jpg'));
file_d_tr = dir(fullfile(path_d_tr, '*.jpg'));

file_c_val = dir(fullfile(path_c_val, '*.jpg'));
file_d_val = dir(fullfile(path_d_val, '*.jpg'));

%train set max: 10000
num_c_tr = 5000;
num_d_tr = 5000;
%validation set max: 2500
num_c_val = 1000;
num_d_val = 1000;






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





%combine trainset and validationset
data_tr = [data_c_tr; data_d_tr];
data_val = [data_c_val; data_d_val];

data = [data_tr; data_val];
data = double(data);

%label, 1 = cat, 2 = dog
labels_tr = [ones(size(data_c_tr, 1), 1); 2 * ones(size(data_d_tr, 1), 1)];
labels_val = [ones(size(data_c_val, 1), 1); 2 * ones(size(data_d_val, 1), 1)];
labels = [labels_tr; labels_val];

data = reshape(data', [100, 100, 3, 12000]);
labels = categorical(labels);

% divide data
num_tr = 10000;
data_tr = data(:, :, :, 1:num_tr);
labels_tr = labels(1:num_tr);

num_val = 2000;
data_val = data(:, :, :, num_tr + 1:end);
labels_val = labels(num_tr + 1:end);


%randomnize train data and validation data
idx_tr = randperm(num_tr);
data_tr_rd = data_tr(:, :, :, idx_tr);
labels_tr_rd = labels_tr(idx_tr);

idx_val = randperm(num_val);
data_val_rd = data_val(:, :, :, idx_val);
labels_val_rd = labels_val(idx_val);





%create a convolutional neural network
layers = [
    imageInputLayer([100 100 3], 'normalization', 'none', 'Name', 'input')

    % first conv layer
    convolution2dLayer(3, 100, 'Padding', 'same', 'Name', 'conv_1')
    batchNormalizationLayer('Name', 'bn_1')
    reluLayer('Name', 'reu_1')

    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool_1')

    convolution2dLayer(3, 200, 'Padding', 'same', 'Name', 'conv_2')
    batchNormalizationLayer('Name','bn_2')
    reluLayer('Name', 'reu_2')

    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool_2')

    convolution2dLayer(3, 400, 'Padding', 'same', 'Name', 'conv_3')
    batchNormalizationLayer('Name','bn_3')
    reluLayer('Name', 'reu_3')

    fullyConnectedLayer(800, 'Name', 'fc_1')
    reluLayer("Name", 'relu_fc_1')
    dropoutLayer(0.5, 'Name', 'dropout')

    fullyConnectedLayer(2, 'Name', 'fc_out')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'output')
    ];

gpuDevice(1);
options = trainingOptions('adam', ...
    'InitialLearnRate',1e-3, ...
    'MaxEpochs',50, ...
    'MiniBatchSize',400, ...
    'Shuffle','every-epoch', ...
    'ValidationData',{data_val_rd, labels_val_rd}, ...
    'ValidationFrequency',50, ...
    'ExecutionEnvironment','gpu', ...
    'Plots','training-progress', ...
    'Verbose',false);



net = trainNetwork(data_tr_rd, labels_tr_rd, layers, options);

labels_pred = classify(net, data_val_rd, 'ExecutionEnvironment','gpu');
accuracy = mean(labels_pred == labels_val_rd);
fprintf('Classification Accuracy：%.2f%%\n', accuracy*100);
































