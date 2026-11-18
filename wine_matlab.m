% Порівняння простих методів класифікації (MATLAB, Statistics and
% Machine Learning Toolbox). Дані: winequality-red.csv, -white.csv
rng(42);
R = readtable('winequality-red.csv',   'Delimiter', ';');
W = readtable('winequality-white.csv', 'Delimiter', ';');
T = unique([R; W], 'rows', 'stable');       % видалення дублікатів
X = T{:, 1:11};
q = T.quality;
y = ones(height(T), 1);                      % 1 - середня (6)
y(q <= 5) = 0;                               % 0 - низька (3-5)
y(q >= 7) = 2;                               % 2 - висока (7-9)

cvp = cvpartition(y, 'HoldOut', 0.2);        % стратифіковане 80/20
Xtr = X(training(cvp), :);  ytr = y(training(cvp));
Xte = X(test(cvp), :);      yte = y(test(cvp));

mu = mean(Xtr);  sg = std(Xtr);              % стандартизація за train
Ztr = (Xtr - mu) ./ sg;  Zte = (Xte - mu) ./ sg;

lrT = templateLinear('Learner', 'logistic', 'Lambda', 1/(10*numel(ytr)));
M{1} = fitcecoc(Ztr, ytr, 'Learners', lrT, 'Coding', 'onevsall');
M{2} = fitcnb(Ztr, ytr);                     % гауссів наївний Баєс
M{3} = fitcknn(Ztr, ytr, 'NumNeighbors', 27);
M{4} = fitctree(Ztr, ytr, 'MaxNumSplits', 31);  % ~ глибина 5
names = {'LogReg', 'NaiveBayes', 'kNN', 'Tree'};

for i = 1:4
    p  = predict(M{i}, Zte);
    cm = confusionmat(yte, p);
    P  = diag(cm)' ./ sum(cm, 1);            % precision по класах
    Rc = diag(cm)' ./ sum(cm, 2)';           % recall по класах
    F  = 2 * P .* Rc ./ (P + Rc);
    fprintf('%-10s acc=%.4f P=%.4f R=%.4f macroF1=%.4f\n', names{i}, ...
        sum(diag(cm))/sum(cm(:)), mean(P), mean(Rc), mean(F));
end
