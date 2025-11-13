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

data = [data_tr; data_te];
labels = [labels_tr; labels_te];





% reshape to 32x32x3x10000 matrix
data = reshape(data', [32, 32, 3, 60000]);

% change label format to categorical
labels = categorical(labels);

% divide 
num_tr = 50000;
data_tr = data(:, :, :, 1:num_tr);
labels_tr = labels(1:num_tr);

num_te = 10000;
data_te = data(:, :, :, num_tr + 1:end);
labels_te = labels(num_tr + 1:end);

%randomnize data
idx_tr = randperm(num_tr);
data_tr = data_tr(:, :, :, idx_tr);
labels_tr = labels_tr(idx_tr);

idx_te = randperm(num_te);
data_te = data_te(:, :, :, idx_te);
labels_te = labels_te(idx_te);






%create a convolutional neural network
layers = [
    imageInputLayer([32 32 3], 'normalization', 'none', 'Name', 'input')

    % first conv layer
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv_1')
    batchNormalizationLayer('Name', 'bn_1')
    reluLayer('Name', 'reu_1')

    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool_1')

    convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv_2')
    batchNormalizationLayer('Name','bn_2')
    reluLayer('Name', 'reu_2')

    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool_2')

    convolution2dLayer(3, 128, 'Padding', 'same', 'Name', 'conv_3')
    batchNormalizationLayer('Name','bn_3')
    reluLayer('Name', 'reu_3')

    fullyConnectedLayer(256, 'Name', 'fc_1')
    reluLayer("Name", 'relu_fc_1')
    dropoutLayer(0.5, 'Name', 'dropout')

    fullyConnectedLayer(10, 'Name', 'fc_out')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'output')
    ];

gpuDevice(1);
options = trainingOptions('adam', ...
    'InitialLearnRate',1e-3, ...
    'MaxEpochs',30, ...
    'MiniBatchSize',128, ...
    'Shuffle','every-epoch', ...
    'ValidationData',{data_te, labels_te}, ...
    'ValidationFrequency',50, ...
    'ExecutionEnvironment','gpu', ...
    'Plots','training-progress', ...
    'Verbose',false);

net = trainNetwork(data_tr, labels_tr, layers, options);

labels_pred = classify(net, data_te, 'ExecutionEnvironment','gpu');
accuracy = mean(labels_pred == labels_te);
fprintf('Classification Accuracy：%.2f%%\n', accuracy*100);



























