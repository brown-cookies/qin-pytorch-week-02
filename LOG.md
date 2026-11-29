## 1st Run Scores

```
accuracy:  0.8913158591474716
precision:  0.0
recall:  0.0
f1:  0.0
confusion:  [
    [13466     0]
    [ 1642     0]
]
```

## 2nd Run Scores

What changed: Added pos_weight for BCEWithLogitsLoss
Why changed: The dataset is heavily imbalanced, with around ~11% of readmittion rate. See `First Run`
What happened: The model is not predicting everything as negative.

```
accuracy:  0.6254964257347101
precision:  0.16342608112638285
recall:  0.5937880633373934
f1:  0.25630914826498424
confusion:  [
    [8475, 4991], 
    [ 667,  975]
]
```

## 3rd Run Scores at threshold 0.5 on validation

What changed: Added Trivial and HistGradientBoosted Baseline
Why changed: To establish metrics to beat for my network
What happened: Have a baseline score to beat, Trivial, and Gradient Boosted

```
Trivial Baseline Score
"accuracy": 0.8888816091200944,
"precision": 0.0,
"recall": 0.0,
"f1": 0.0,
"pr_auc": 0.11111839087990566,
"confusion": [
    [13567, 0],
    [1696, 0]
]

HGB Baseline Score

"accuracy": 0.8888816091200944,
"precision": 0.0,
"recall": 0.0,
"f1": 0.0,
"pr_auc": 0.22797038159861208,
"confusion": [
    [13567, 0],
    [1696, 0]
]

My own model scores

"accuracy": 0.6194719255716439,
"precision": 0.16634209672184355,
"recall": 0.6043632075471698,
"f1": 0.2608806312038687,
"pr_auc": 0.20738929722792973,
"confusion": [
    [8430, 5137],
    [671, 1025]
]
```

## 4th Run Scores at threshold 0.9 on validation

What changed: The threshold comparison
Why changed: To experiment the results at different threshold
What happened: My model only identified 10 out of 1686, which is worse compare to the previous run

```
Trivial Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.11111839087990566
Confusion Matrix:  [
    [13567, 0], 
    [1696,  0]
]
HGB Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.22797038159861208
Confusion Matrix:  [
    [13567, 0], 
    [1696, 0]
]
My own model Baseline Scores
Accuracy:  0.8886850553626416
Precision:  0.43478260869565216
Recall:  0.00589622641509434
F1:  0.011634671320535195
PR-AUC:  0.20738929722792973
Confusion Matrix:  [
    [13554, 13], 
    [1686, 10]
]
```

## 5th Run Scores at threshold 0.1 on validation

What changed: The threshold comparison
Why changed: To experiment the results at different threshold
What happened: The model behaves almost identical to the trivial baseline

```
Trivial Baseline Scores
Accuracy:  0.11111839087990566
Precision:  0.11111839087990566
Recall:  1.0
F1:  0.2000117931481809
PR-AUC:  0.11111839087990566
Confusion Matrix:  [[0, 13567], [0, 1696]]
HGB Baseline Scores
Accuracy:  0.511957020245037
Precision:  0.15137559083747423
Recall:  0.7364386792452831
F1:  0.25113099426962904
PR-AUC:  0.22797038159861208
Confusion Matrix:  [[6565, 7002], [447, 1249]]
My own model Baseline Scores
Accuracy:  0.11111839087990566
Precision:  0.11111839087990566
Recall:  1.0
F1:  0.2000117931481809
PR-AUC:  0.20738929722792973
Confusion Matrix:  [[0, 13567], [0, 1696]]
```

## 6th Run Scores at threshold 0.25 on validation

What changed: The threshold comparison
Why changed: To experiment the results at different threshold
What happened: My model almost flagged everyone

```
Trivial Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.11111839087990566
Confusion Matrix:  [[13567, 0], [1696, 0]]
HGB Baseline Scores
Accuracy:  0.8871781432221713
Precision:  0.44921875
Recall:  0.06780660377358491
F1:  0.11782786885245902
PR-AUC:  0.22797038159861208
Confusion Matrix:  [[13426, 141], [1581, 115]]
My own model Baseline Scores
Accuracy:  0.12337024176112167
Precision:  0.11234240212342401
Recall:  0.9982311320754716
F1:  0.2019563402123345
PR-AUC:  0.20738929722792973
Confusion Matrix:  [[190, 13377], [3, 1693]]
```

## 7th Run Scores at threshold 0.75 on validation

What changed: The threshold comparison
Why changed: To experiment the results at different threshold
What happened: 

```
Trivial Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.11111839087990566
Confusion Matrix:  [[13567, 0], [1696, 0]]
HGB Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.22797038159861208
Confusion Matrix:  [[13567, 0], [1696, 0]]
My own model Baseline Scores
Accuracy:  0.8835746576688724
Precision:  0.38526912181303113
Recall:  0.08018867924528301
F1:  0.13274768179599805
PR-AUC:  0.20738929722792973
Confusion Matrix:  [[13350, 217], [1560, 136]]
```

# 8th run Scores at threshold 0.5 on validation

What changed: Remove the weighted loss
Why changed: To log the results without the weighted loss
What happened: without the weightes loss, my model predicts everything as negative

```
My own model Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.1989840003072726
Confusion Matrix:  [[13567, 0], [1696, 0]]
```

# 9th run Scores at threshold 0.5 on validation

What changed: Add the weighted loss
Why changed: To log the results with the weighted loss
What happened: My model behaves the same way with Run 2

```
My own model Baseline Scores
Accuracy:  0.6194719255716439
Precision:  0.16634209672184355
Recall:  0.6043632075471698
F1:  0.2608806312038687
PR-AUC:  0.20738929722792973
Confusion Matrix:  [[8430, 5137], [671, 1025]]
```

# 10th run Scores at threshold 0.5 on validation

What changed: Remove the weighted loss
Why changed: To log the results for comparison with using the WeightedRandomSampler
What happened: The same thing with Run 8

```
My own model Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.1989840003072726
Confusion Matrix:  [[13567, 0], [1696, 0]]
```

# 11th run Scores at threshold 0.5 on validation

What changed: Add the WeightedRandomSampler
Why changed: To log the results for comparison with using the WeightedRandomSampler
What happened: The model stops predicting everything as negative.

```
My own model Baseline Scores
Accuracy:  0.6422721614361527
Precision:  0.16678470254957506
Recall:  0.5554245283018868
F1:  0.2565359477124183
PR-AUC:  0.20123723907013816
Confusion Matrix:  [[8861, 4706], [754, 942]]
```

# 12th run Scores at threshold 0.5 on validation

What changed: Change optimizer from SGD to Adam
Why changed: To check whether changing optimizer improves PR-AUC
What happened: PR-AUC dropped for about 0.02

```
Trivial Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.11111839087990566
Confusion Matrix:  [[13567, 0], [1696, 0]]
HGB Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.22797038159861208
Confusion Matrix:  [[13567, 0], [1696, 0]]
My own model Baseline Scores
Accuracy:  0.5361331324117146
Precision:  0.14792048129741042
Recall:  0.6668632075471698
F1:  0.24213230571612074
PR-AUC:  0.18846554068787913
Confusion Matrix:  [[7052, 6515], [565, 1131]]
```

# 13th run Scores at threshold 0.5 on validation

What changed: Increase the batch size to 1024
Why changed: Experimentation on hyperparameters to check whether batch size have impact on PC-AUC
What happened: PR-AUC decreases for about 0.006.

```
Trivial Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.11111839087990566
Confusion Matrix:  [[13567, 0], [1696, 0]]
HGB Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.22797038159861208
Confusion Matrix:  [[13567, 0], [1696, 0]]
My own model Baseline Scores
Accuracy:  0.6441721810915285
Precision:  0.16514254975793438
Recall:  0.5430424528301887
F1:  0.2532655025436546
PR-AUC:  0.200104714437276
Confusion Matrix:  [[8911, 4656], [775, 921]]
```

# 14th run Scores at threshold 0.5 on validation

What changed: Decrease the batch size to 256
Why changed: Experimentation on hyperparameters to check whether batch size have impact on PC-AUC
What happened: PR-AUC increases for about 0.01

```
Trivial Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.11111839087990566
Confusion Matrix:  [[13567, 0], [1696, 0]]
HGB Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.22797038159861208
Confusion Matrix:  [[13567, 0], [1696, 0]]
My own model Baseline Scores
Accuracy:  0.6244512874271113
Precision:  0.17122841316389703
Recall:  0.6196933962264151
F1:  0.26831758999234107
PR-AUC:  0.21910716656522888
Confusion Matrix:  [[8480, 5087], [645, 1051]]
```

# 15th run Scores at threshold 0.5 on validation

What changed: Decrease the batch size to 128
Why changed: Experimentation on hyperparameters to check whether batch size have impact on PC-AUC
What happened: PR-AUC increases for about 0.02

```
Trivial Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.11111839087990566
Confusion Matrix:  [[13567, 0], [1696, 0]]
HGB Baseline Scores
Accuracy:  0.8888816091200944
Precision:  0.0
Recall:  0.0
F1:  0.0
PR-AUC:  0.22797038159861208
Confusion Matrix:  [[13567, 0], [1696, 0]]
My own model Baseline Scores
Accuracy:  0.5897267902771408
Precision:  0.16544548651817115
Recall:  0.6656839622641509
F1:  0.2650234741784038
PR-AUC:  0.22815517456710088
Confusion Matrix:  [[7872, 5695], [567, 1129]]
```

# 16th run Scores at threshold 0.5 on validation

What changed: Added review capacity precision@k recall@k
Why changed: To add review capacity
What happened: Shows the results of review capacity

```
Training at seed: 42
--------------------------------------------------------------------------
Metric                   Trivial                  HGB             My model
--------------------------------------------------------------------------
Accuracy      0.8888816091200944   0.8888816091200944   0.6213719452270196
Precision                    0.0                  0.0   0.1674539827333442
Recall                       0.0                  0.0   0.6061320754716981
F1                           0.0                  0.0   0.2624122527121889
PR-AUC       0.11111839087990566  0.22797038159861208  0.21683630745238044
Prec@k       0.11467054969057153   0.1772843101565344   0.1718238077903167
Recall@k      0.3714622641509434   0.5742924528301887   0.5566037735849056
--------------------------------------------------------------------------

k = 5494 flagged (review capacity applied to this set)

Confusion matrices (rows = actual, columns = predicted)

Trivial
              pred 0    pred 1
  actual 0     13567         0
  actual 1      1696         0

HGB
              pred 0    pred 1
  actual 0     13567         0
  actual 1      1696         0

My model
              pred 0    pred 1
  actual 0      8456      5111
  actual 1       668      1028
Training at seed: 76
--------------------------------------------------------------------------
Metric                   Trivial                  HGB             My model
--------------------------------------------------------------------------
Accuracy      0.8869616441942663   0.8869616441942663   0.6665139416153947
Precision                    0.0                  0.0  0.17862595419847327
Recall                       0.0                  0.0   0.5419803126809496
F1                           0.0                  0.0   0.2686952777379073
PR-AUC       0.11303835580573374  0.23127247748798815  0.19960835104966174
Prec@k       0.11454545454545455  0.18272727272727274   0.1769090909090909
Recall@k     0.36479444122756227   0.5819339895773017   0.5634047481181239
--------------------------------------------------------------------------

k = 5500 flagged (review capacity applied to this set)

Confusion matrices (rows = actual, columns = predicted)

Trivial
              pred 0    pred 1
  actual 0     13551         0
  actual 1      1727         0

HGB
              pred 0    pred 1
  actual 0     13551         0
  actual 1      1727         0

My model
              pred 0    pred 1
  actual 0      9247      4304
  actual 1       791       936
Training at seed: 127
--------------------------------------------------------------------------
Metric                   Trivial                  HGB             My model
--------------------------------------------------------------------------
Accuracy      0.8931994223447551   0.8931994223447551   0.7065117500328213
Precision                    0.0                  0.0   0.1772582841579664
Recall                       0.0                  0.0  0.48002458512599877
F1                           0.0                  0.0   0.2589093320072932
PR-AUC       0.10680057765524485  0.20964018406480855  0.19593288221352637
Prec@k       0.11141502552881109  0.16466083150984684   0.1637490882567469
Recall@k     0.37553779963122313   0.5550092194222496   0.5519360786724032
--------------------------------------------------------------------------

k = 5484 flagged (review capacity applied to this set)

Confusion matrices (rows = actual, columns = predicted)

Trivial
              pred 0    pred 1
  actual 0     13607         0
  actual 1      1627         0

HGB
              pred 0    pred 1
  actual 0     13607         0
  actual 1      1627         0

My model
              pred 0    pred 1
  actual 0      9982      3625
  actual 1       846       781
```