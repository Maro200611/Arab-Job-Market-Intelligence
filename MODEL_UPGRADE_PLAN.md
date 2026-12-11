# JobPulse model upgrade — evaluation-first plan

## Current verified baseline
The project discussion records Logistic Regression at 71.8% accuracy / 0.580 macro-F1 and Random Forest at 73.9% / 0.568 macro-F1. These figures must be revalidated from the source notebook before being treated as the definitive baseline.

## Why a 90% target is not a promise
A target above 90% cannot be guaranteed without inspecting the exact training data, labels, split strategy, and class distribution. Do not tune against the test set or report training accuracy as generalization performance.

## Required workflow
1. Reproduce the current notebook pipeline and save the exact train/validation/test indices.
2. Audit duplicate ads and near-duplicates before splitting; group by employer or duplicate cluster where possible.
3. Inspect class counts, label quality, confusion matrix, per-class precision/recall/F1, macro-F1, weighted-F1, and balanced accuracy.
4. Establish stratified cross-validation on training data only. If the deployment use case is temporal, keep a later-period holdout untouched.
5. Compare TF-IDF word (1,2)-grams and character (3,5)-grams with Logistic Regression and Linear SVM; fit vectorizers inside each CV fold using a Pipeline.
6. Tune class weights and regularization using training folds only. Evaluate tree/boosting models only after checking whether sparse text features are suitable.
7. Select by macro-F1 and per-class performance, using accuracy as one metric, not the sole objective.
8. Report the untouched holdout exactly once. Document any change in label definitions or class aggregation.

## Not done yet
This branch does not claim a new model score or replace the original model notebook. The original modeling notebook and training dataset must be available on this branch before a valid retraining experiment can be implemented and reported.
