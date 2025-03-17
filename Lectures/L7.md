# Lesson 7: Ensemble methods

- Alpaydin, Ch 17
- Raschka, Ch 7

## Conclusion

- Learning algorithms can be categorized as being either weak of strong. A weak learner is a classifier whose results are only slightly correlated with the true classification, while strong learning is one whose results are arbitrarily well correlated with the true classification.

- Ensemble methods are meta-algorithms that combine several machine learning techniques in order to obtain a model that is “better” than its individual component models. Ensemble methods can decrease variance or bias or improve predictions.

- In this Module we examined four ensemble methods: Gradient Boosting, AdaBoost, Tree Bagging, and Random Forest.

- In Gradient Boosting we build a learner that is a linear combination of weak learners and seek to find the specific linear combination that minimizes the expected value of a specified loss function. We build the learner through making successive approximations to the learner that minimizes the loss function by applying gradient descent where the derivatives are taken with respect to the coefficients of the linear combination of weak learners.

- The AdaBoost algorithm is similar to Gradient Boosting in that the outputs of weak learners are combined into a weighted sum that represents the final output of the boosted classifier. AdaBoost is adaptive in that as the successive approximations are made to the learner that minimizes the specified loss function, the approximations are weighted in favor of those samples in the training data that are misclassified by previous approximation.

- Tree Bagging is one of a number of ensemble methods in which decision trees are the component weak learners. In Tree Bagging we randomly choose samples from the training data with replacement to create bootstrap samples. For each bootstrap sample we grow a decision tree using all of the available feature and the aggregate the predictions of each tree to assign a classification by majority vote.

- The Random Forest algorithm is another ensemble method that uses decision trees as the component weak learners. As with Tree Bagging bootstrap samples are generated, but unlike in Tree Bagging, in the Random Forest algorithm the decision trees are grown using only a randomly selected subset of the available features. As in the Tree Bagging algorithm, in the Random Forest algorithm, the aggregate predictions of each tree are assigned a classification by majority vote.

## Question

- What does boosting do?

  - Decrease bias and variance in supervised learning
  - Iteratively converts weak learners to strong learners

- Which of these are true regarding the Adaboost boosting method?

  - It iteratively corrects the mistakes of the weak classifier
  - It improves accuracy by combining weak learners
  - It is highly affected by outliers because it tries to fit each point perfectly

- Which of the following is true?
- Random Forest reduces overfitting
- Bias and variance are lowered in Random Forest
- Trees are unpruned in Random Forest
- A single decision tree needs pruning to avoid overfitting

## Programming Assignment

pply the Scikit Learn AdaBoost Classifier code to the Iris dataset using all three categories and all four feature at once and upload your .ipynb file. Use a Decision Tree Classifier at your base classifier. Try using decision trees of varying depths for the base classifier.

Compare your results with those you obtained last week when you used the Scikit Decision Tree Classifier code to the Iris dataset using all three categories and all four features at once.

1. Download the housing dataset referenced in the textbook on page 279,

https://archive.ics.uci.edu/ml/datasets/Housing

It’s also on Blackboard under Housing Dataset.

2. Pick a number of features that you think may be correlated and plot pairs of them to confirm that they are correlated.

3. Pick one feature that you think can be predicted by the other features in the dataset. The feature to be predicted needs to have numerical values.
