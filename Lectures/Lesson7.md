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
