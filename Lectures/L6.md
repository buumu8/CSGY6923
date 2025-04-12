# Bayesian

- Alpaydin, Ch. 3

- Bayes Theorem links the conditional probabilities of two related events.
- Using Bayes Theorem we can update the probablilites of an outcome from what we know at one point (the prior probability) to what we know after new observations have been made (the posteriori probability). Examples of new observations include the results of a medical test and training data.
- A number of different machine learning algorithms are based on the application of Bayes Theorm. Among these algorithms are:
  - Maximum a posterior hypothesis learing in which the most proble hypothesis is used.
  - Maximum likelihood learning in which the hypotheses that maximizes the likelihood of the data given a hypothesis is used.
  - Bayes optimal learning in which the most probable outcome is used.
  - Bayes optimal learning using the Gibbs algorithm in which a hypothesis is chosen at random accorging to the probabilites of the hypotheses.
  - Naive Bayes learning in which it is assumed that attribute values are conditionally independent of the target value.

## Questions

- You have three bags, labeled A, B, and C. Bag A contains two red marbles and three blue marbles. Bag B contains ve red marbles and one blue marble. Bag C contains three red marbles only.

Suppose a bag is randomly selected with equal probability, but you do not know which it is. You randomly draw a marble and observe that it is blue. What is the probability that the bag you selected this marble from is A? That is, find P(A|Blue). Round your answer to two decimal places.

|       | Red marbles | Blue marbles |
| ----- | ----------- | ------------ |
| Bag A | 2           | 3            |
| Bag B | ve          | 1            |
| Bag C | 3           | 0            |

P (A|Blue) = P(Blue|A) \* P (A) / P(Blue) = 0.78

P (A|Blue) is the probability that we selected Bag A given that we drew a blue marble.
P (Blue|A) is the probability of drawing a blue marble from bag A. = 3/5
P (A) is the prior probability of selecting Bag A. = 1/3
P (Blue) is the total probability of drawing a blue marble from any bag. = P(Blue|A) * P(A) + P(Blue|B)*P(B) + P(Blue|C) \* P(C) = 23/90

- Previous probabilities in Bayes Theorem that are changed with help of new available information are classified as

  - Posterior probabilities

- If we train a Naive Bayes classifier using infinite training data that satisfies all of its modeling assumptions (e.g., conditional independence), then in general, what can we say about the training error (error in training data) and test error (error in held-out test data)?

  - It may not achieve either zero training error or zero test error

- Why is Naive Bayes naive?
  - The algorithm assumes that all features of a class are independent

## Discussion on using Bayes Rule for Classification

For this week's post, I would like to create a post that outlines how you would use Bayes Rule for the following scenario:

You are given training data for two classes (c1, c2). The training data is such that you have say 5 numerical attributes (x1,x2..x5) that describe each training example. Let us assume we are going to use Gaussian distribution (multidimensional) to represent the class likelihoods. Specifically, we are going to assume p(x1,x2..x5/C1) is a gaussian with certain mean and certain covariance.

Now, the question is what would you do while training this model? how would you classify a new test instance with this model? Think about the bayesian formulation and outline the steps you would take for answering these questions.

Summary in Simple Terms:
Training:

Separate the data into classes.
For each class, calculate the mean and covariance (how features vary).
Estimate the prior probability (how common each class is).
Classifying a New Test Instance:

For the new test data, calculate how likely it is for each class (using Gaussian distributions).
Combine this with the prior knowledge about how common each class is.
Use Bayes' Rule to calculate the final probability for each class.
Choose the class with the higher probability as the prediction.
