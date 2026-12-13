clc;
clear;
close all;

%% STEP 1: LOAD DATASET

data = readtable('wdbc.data', ...
    'FileType','text', ...
    'Delimiter',',', ...
    'ReadVariableNames',false);

disp('Dataset Loaded Successfully');

%% STEP 2: ASSIGN COLUMN NAMES

data.Properties.VariableNames = { ...
    'ID','Diagnosis', ...
    'RadiusMean','TextureMean', ...
    'PerimeterMean','AreaMean', ...
    'SmoothnessMean','CompactnessMean', ...
    'ConcavityMean','ConcavePointsMean', ...
    'SymmetryMean','FractalDimensionMean', ...
    'RadiusSE','TextureSE', ...
    'PerimeterSE','AreaSE', ...
    'SmoothnessSE','CompactnessSE', ...
    'ConcavitySE','ConcavePointsSE', ...
    'SymmetrySE','FractalDimensionSE', ...
    'RadiusWorst','TextureWorst', ...
    'PerimeterWorst','AreaWorst', ...
    'SmoothnessWorst','CompactnessWorst', ...
    'ConcavityWorst','ConcavePointsWorst', ...
    'SymmetryWorst','FractalDimensionWorst'};

%% STEP 3: SEPARATE INPUT AND OUTPUT

X = data{:,3:32};

% M = Malignant
% B = Benign

Y = categorical(data.Diagnosis);

disp('Input and Output Separated');

%% STEP 4: DIVIDE DATASET

rng(42);

cv = cvpartition(Y,'HoldOut',0.20);

XTrain = X(training(cv),:);
YTrain = Y(training(cv));

XTest = X(test(cv),:);
YTest = Y(test(cv));

disp('Training and Testing Completed');

%% STEP 5: NORMALIZATION

mu = mean(XTrain,1);
sigma = std(XTrain,0,1);

sigma(sigma == 0) = 1;

XTrain = (XTrain-mu)./sigma;
XTest = (XTest-mu)./sigma;

disp('Normalization Completed');

%% STEP 6: TRAIN SVM MODEL

model = fitcsvm(XTrain,YTrain, ...
    'KernelFunction','rbf', ...
    'KernelScale','auto', ...
    'Standardize',false);

disp('SVM Model Trained Successfully');

%% STEP 7: TEST DATA PREDICTION

YPredicted = predict(model,XTest);

disp('Prediction Completed');

%% STEP 8: ACCURACY

accuracy = mean(YPredicted == YTest)*100;

fprintf('Model Accuracy = %.2f%%\n',accuracy);

%% STEP 9: CONFUSION MATRIX

figure;

confusionchart(YTest,YPredicted);

title('Breast Cancer Prediction - SVM');

%% STEP 10: FIND BENIGN AND MALIGNANT SAMPLES

benignIndex = find(Y == 'B',1);
malignantIndex = find(Y == 'M',1);

%% STEP 11: BENIGN SAMPLE PREDICTION

benignPatient = X(benignIndex,:);

benignPatient = (benignPatient-mu)./sigma;

benignResult = predict(model,benignPatient);

disp('--------------------------------');
disp('BENIGN SAMPLE PREDICTION');

if string(benignResult) == "B"
    disp('PREDICTION: BENIGN');
else
    disp('PREDICTION: MALIGNANT');
end

%% STEP 12: MALIGNANT SAMPLE PREDICTION

malignantPatient = X(malignantIndex,:);

malignantPatient = (malignantPatient-mu)./sigma;

malignantResult = predict(model,malignantPatient);

disp('--------------------------------');
disp('MALIGNANT SAMPLE PREDICTION');

if string(malignantResult) == "M"
    disp('PREDICTION: MALIGNANT');
else
    disp('PREDICTION: BENIGN');
end

%% STEP 13: DISPLAY ACTUAL AND PREDICTED RESULTS

fprintf('\nActual Benign Sample: %s\n', ...
    string(Y(benignIndex)));

fprintf('Predicted Benign Sample: %s\n', ...
    string(benignResult));

fprintf('\nActual Malignant Sample: %s\n', ...
    string(Y(malignantIndex)));

fprintf('Predicted Malignant Sample: %s\n', ...
    string(malignantResult));

%% STEP 14: SAVE MODEL

save('Breast_Cancer_Model.mat', ...
    'model','mu','sigma');

disp('Model Saved Successfully');

%% STEP 15: DISPLAY DATASET INFORMATION

disp('First Five Dataset Records:');

disp(head(data));

disp('Dataset Size:');

disp(size(data));

disp('PROJECT COMPLETED');