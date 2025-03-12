# Lesson 8: Regression

- Alpaydin Ch.7, Ch.8
- Raschka, Ch.10, Ch 11

## Classification vs. Regression

- Classification: categoricals and undered data
  - evaluation based on the equiality or inequality of the label and the predicted value
- Regression: continuous values
  - real numbers
  - evaluation based on the difference between the real-valued and predicted value
  - Loss function: used to measure the magnitude of the error

## Linear ML regression method

- is the simplest regression algorithm
- find the model with the smallest empirical mean square error
- poor performance

## Lasso ML regression method

- LASSO: Least Absolute Shrinkage and Selection Operator
- is linear regression with L1 regularization
- the use of L1 leads to sparse solution

## Ridge ML regression method

- Linear Regression with L2 regression
- Especially good with multicolinearity in the training data
- Significantly improves the stability of the model

## Elastic net ML regression method

- Uses combination of L1 and L2 regularization term
- sparse and stable on multicolinearity in the training data.
- When alfa = 0; corresponds to Ridge Regression
- When alpha = 1; corresponds to Lasso Regression

| Alpha2\Alpha1 | 0      | 0           |
| ------------- | ------ | ----------- |
| 0             | Linear | Lasso       |
| 0             | Ridge  | Elastic Net |

## Group norm ML regression method

- a variant of all above (linear,lasso,ridge,elastic net)
- use when space be naturally partitioned into subsets
- desirable to find sparse solution

## Decision Tree ML regression method

- similar to Decision Tree on classification problem
- information gain: a particular split in the tree is the difference between the impurity of the parent node and weighted sum of the impurities of the child nodes.
- hhandles both discrete and contninuous features

## Random forest ML regression method

- building random forests that minimize the mean squared training error of the training data.
- bootstrapping techniques
- out-of-bag samples

## Support vector ML regression method

- Is to fit a tube in the feature space of width > 0 to the training data.
- The tube divides points into two sets.
- those outside of the tube are penalized based on their distance from the prediction function.

## Kernel ridge ML regression method

- using a non linear function
- ridge regression extends with kernels (for non linear fit )
- use L2 regularization terms
- Superior to linear regression when there is multicollinearity
- Returns are not sparse
- computationally intensive

## Questions

- The main purposes of linear regression are:

  - Predicting one variable on the basis of another
  - Explaining one variable in terms of another

- Which method do we use to find the best fit line for data in linear regression?

  - Least square error

- The major conceptual limitation of all regression techniques is that one can only show relationships, but never be sure about underlying causal mechanism.

  - True

- What will happen when you apply very large penalty to ridge/lasso regression?
  - In lasso, some of the coefficient value become zero.
  - In Ridge, the coefficients become close to zero but not zero.

## Programming Assignment

1. Download the housing dataset referenced in the
   textbook on page 279. https://archive.ics.uci.edu/ml/datasets/Housing

2. Pick a number of features that you think may be correlated and plot pairs of them to confirm that they are correlated.

3. Pick one feature that you think can be predicted by the other features in the dataset. The feature to be predicted needs to have numerical values.

4. Separate the data into training, validation, and test sets.

5. Apply various Scikit Learn regression methods to the data.

6. Quantify how good a job each method did in predicting the value of the dependent variable (using your test data set). Discuss why you believe each method performed as it did.

7. Repeat steps 3. to 6. for a second feature.

8. Upload your .ipynb file to NYUClasses. Include your discussions (Step 6.) in either a Word or pdf file or (preferably) in a cell (or cells) in your notebook with your code.
