# IITM Course: Combined Revision Notes

> Converted from the downloaded course assessment JSON files.

## Contents

1. [Week 1 Practice Assignment 1](#week-1-practice-assignment-1) (10 questions)
2. [Week 1 Graded Assignment 1](#week-1-graded-assignment-1) (10 questions)
3. [Week 2 Practice Assignment 2](#week-2-practice-assignment-2) (11 questions)
4. [Week 2 - Graded Assignment 2](#week-2---graded-assignment-2) (8 questions)
5. [Week 3 Practice Assignment 3](#week-3-practice-assignment-3) (8 questions)
6. [Week 3 - Graded Assignment 3](#week-3---graded-assignment-3) (7 questions)
7. [Week 4 Practice Assignment 4](#week-4-practice-assignment-4) (7 questions)
8. [Week 4 - Graded Assignment 4](#week-4---graded-assignment-4) (7 questions)
9. [Week 5 - Graded Assignment 5](#week-5---graded-assignment-5) (7 questions)
10. [Week 5 - Practice Assignment](#week-5---practice-assignment) (8 questions)
11. [Week 6 Practice Assignment 6](#week-6-practice-assignment-6) (6 questions)
12. [Week 6 - Graded Assignment 6](#week-6---graded-assignment-6) (8 questions)
13. [Week 7 Practice Assignment 7](#week-7-practice-assignment-7) (6 questions)
14. [Week 7 - Graded Assignment 7](#week-7---graded-assignment-7) (7 questions)
15. [Week 8 Practice Assignment 8](#week-8-practice-assignment-8) (7 questions)
16. [Week 8 - Graded Assignment 8](#week-8---graded-assignment-8) (7 questions)
17. [Week 9 Practice Assignment 9](#week-9-practice-assignment-9) (7 questions)
18. [Week 9 - Graded Assignment 9](#week-9---graded-assignment-9) (8 questions)
19. [Week 10 Practice Assignment 10](#week-10-practice-assignment-10) (6 questions)
20. [Week 11 Practice Assignment 11](#week-11-practice-assignment-11) (11 questions)
21. [Week 11 - Graded Assignment 11](#week-11---graded-assignment-11) (6 questions)
22. [Week 12 Practice Assignment 12](#week-12-practice-assignment-12) (6 questions)
23. [Week 12 - Graded Assignment 12](#week-12---graded-assignment-12) (4 questions)

---

# Week 1 Practice Assignment 1

Recorded score: **90** | Submitted: **Yes**

## Question 1 (mcq)

Which of the following components of a biological neuron is

primarily responsible for processing information received from other

neurons in the brain?

- **0.** Dendrites
- **1.** Soma  (**CORRECT**; **YOUR SELECTION**)
- **2.** Axon
- **3.** Synapses

## Question 2 (mcq)

Suppose that the MP neuron model is used to predict whether a particular user will buy a smartphone $`(y=1)`$ or not $`(y=0)`$. Suppose further that the user looks for a set of specifications listed below

```math
\begin{array}{ |c|c| }
\hline
Specification & Yes(1), No(0)\\
\hline
  Front \ Camera & 1 \\
 Screen > \ 6 \ inch & 1\\
 Price < 40K & 0 \\
 5G \ Support & 0 \\
 Branded & 1 \\
 Weight < 170 g & 0\\
 not \ made \ in \ India & 0 \\
\hline
\end{array}
```

The user buys the phone at least if any two of his/her specifications are present, and rejects the phone (despite the other specifications) if it is not made in India.

What is the suitable threshold (θ) value so that the user buys

the phone?

- **0.** 1
- **1.** 0
- **2.** 2  (**CORRECT**; **YOUR SELECTION**)
- **3.** 3
- **4.** 4

## Question 3 (mcq)

In question 2, Which of the specifications listed in the table is an inhibitory input to the MP neuron?

- **0.** Price
- **1.** 5G support
- **2.** not made in India  (**CORRECT**; **YOUR SELECTION**)
- **3.** None of those

## Question 4 (mcq)

Consider the statement: “All Boolean functions cannot be implemented using only excitatory inputs (i.e., without inhibitory inputs).”

Which of the following is correct?

- **0.** True — it holds for some Boolean functions regardless of linear separability.  (**YOUR SELECTION**)
- **1.** True — it holds for non-linearly separable Boolean functions.  (**CORRECT**)
- **2.** False — every Boolean function can be implemented without inhibitory inputs.

## Question 5 (mcq)

Suppose that we represent inputs $`x ∈ \{0, 1\}^ 6`$ of a Boolean

function as vertices of a hypercube in 6 dimensional space. Then the

hyperplane defined by $`x_1 + x_2 + x_3 + x_4 + x_5 + x_6 = 0`$ only touches which

of the following input?

- **0.** (0,0,0,0,1,0)
- **1.** (0,0,0,0,0,1)
- **2.** (0,1,1,0,0,1)
- **3.** (0,0,0,0,0,0)  (**CORRECT**; **YOUR SELECTION**)

## Question 6 (mcq)

We know that a Boolean function maps $`\{0, 1\}^ n → \{0, 1\}`$. How

many linearly separable functions are there when $`n = 1`$?

- **0.** 0
- **1.** 1
- **2.** 2
- **3.** 4  (**CORRECT**; **YOUR SELECTION**)

## Question 7 (mcq)

We know from the lecture that the decision boundary learned by the perceptron is a line in $`\mathbb{R}^2`$. We also observed that it divides the entire space of $`\mathbb{R}^2`$ into two regions, suppose that the input vector $`\mathbf{x} \in \mathbb{R}^5`$, then the perceptron decision boundary will divide the whole $`\mathbb{R}^5`$ space into how many regions?

- **0.** 2  (**CORRECT**; **YOUR SELECTION**)
- **1.** 3
- **2.** 5
- **3.** 4
- **4.** It depends on whether the data points are linearly separable or
  
  not

## Question 8 (mcq)

Consider the following table, where $`x_1`$ and $`x_2`$ are features (packed into a single vector 
```math
\mathbf{x}=\begin{bmatrix}x_1 \\ x_2 \end{bmatrix}
```
) and $`y`$ is a label,

```math
\begin{array}{ |c|c|c| }
\hline
x_1 & x_2 & y\\
\hline
 0 & 0 & 0\\
 0 & 1 & 1 \\
 1 & 0 & 1 \\
 1 & 1& 1\\
\hline
\end{array}
```

Suppose that the perceptron model is used to classify the data points. Suppose further that the weights $`\mathbf{w}`$ are initialized to 
```math
\mathbf{w}=\begin{bmatrix}1 \\ 1 \end{bmatrix}
```
.The following rule is used for classification,

$`y=`$

```math
\begin{cases}
      1, & \text{if}\ \mathbf{w^Tx}>0 \\
      0, & \mathbf{w^Tx} \leq 0
    \end{cases}
```

The perceptron learning algorithm is used to update the weight vector $`w`$. Then, how many times the weight vector $`\mathbf{w}`$ will get updated during the entire training process?

- **0.** 0  (**CORRECT**; **YOUR SELECTION**)
- **1.** 1
- **2.** 2
- **3.** 3
- **4.** Not possible to decide

## Question 9 (mcq)

Consider the following table, where $`x_1`$ and $`x_2`$ are features and $`y`$ is a label

```math
\begin{array}{ |c|c|c| }
\hline
x_1 & x_2 & y\\
\hline
 0 & 0 & 1\\
 0 & 1 & 1 \\
 1 & 0 & 1 \\
 1 & 1&  0 \\
\hline
\end{array}
```

Assume that the elements in $`\mathbf{w}`$ are initialized to zero and perceptron learning algorithm is used to update the weights $`\mathbf{w}`$. If the learning algorithm runs for long enough iterations, then

- **0.** The algorithm converges (i.e., no further weight updates) after
  
  some iterations  (**CORRECT**; **YOUR SELECTION**)
- **1.** The algorithm never converge
- **2.** The classification error becomes zero eventually  (**CORRECT**; **YOUR SELECTION**)
- **3.** The classification error remains greater than zero

## Question 10 (mcq)

The statement that “In perceptron model, the weight vector **w**

is always orthogonal to the linear decision boundary” is

- **0.** True  (**CORRECT**; **YOUR SELECTION**)
- **1.** False

---

# Week 1 Graded Assignment 1

Recorded score: **50** | Submitted: **Yes**

## Question 1 (mcq)

Which of the following threshold values of MP neuron implements AND Boolean function? Assume that the number of inputs to the neuron is 10 and the neuron does not have any inhibitory inputs.

- **0.** 1
- **1.** 10  (**CORRECT**; **YOUR SELECTION**)
- **2.** 11
- **3.** 12

## Question 2 (mcq)

The diagram below shows an MP neuron.

![image](images/c2276d21959b7c57.png)

Suppose that we define the function $`g`$ as follows,

$`g(x_1,x_2,\cdots,x_m)=\big(\sum \limits_{i=1}^n x_i \big) \cdot \prod \limits_{j=n+1}^m (1-x_j)`$.

The output from the neuron is given by,

```math
f(g(\mathbf{x}))
    \begin{cases}
      1, & \text{if}\ g(\mathbf{x})\geq \theta \\
      0, & g(\mathbf{x}) < \theta 
    \end{cases}
```

How many inputs are inhibitory in the neuron? Assume $`\theta`$ is positive valued.

- **0.** 0
- **1.** m
- **2.** n
- **3.** m-n  (**CORRECT**; **YOUR SELECTION**)
- **4.** m-n+1

## Question 3 (mcq)

The diagram below shows an implementation of a Boolean function using three logical AND gates. What is the minimum number of MP neurons required to implement the same Boolean function? Assume that all inputs are excitatory.

![image](images/485b83bef8b6d766.png)

- **0.** 3
- **1.** 2
- **2.** 1  (**CORRECT**; **YOUR SELECTION**)
- **3.** 4

## Question 4 (mcq)

We know that a Boolean function maps $`\{0,1\}^n \rightarrow \{0,1\}`$. How many Boolean functions are there when $`n=0`$? Assume that the function allows an empty element as an input.

- **0.** 0
- **1.** 1
- **2.** 2  (**CORRECT**; **YOUR SELECTION**)
- **3.** 4

## Question 5 (mcq)

An input to the  perceptron model is, $`\mathbf{x}=[x_0,x_1,\cdots,x_n]^T \in \mathbb{R}^{n+1}`$ and the weight vector is $`\mathbf{w}=[w_0,w_1,\cdots,w_n]^T`$. The output from the perceptron is given by

$`f(g(\mathbf{x}))`$ =
```math
\begin{cases}
      1, & \text{if}\ g(\mathbf{x})\geq 0\\
      0, & g(\mathbf{x}) < 0
    \end{cases}
```

where $`g(\mathbf{x})= \mathbf{w^Tx}`$, then the decision boundary (i.e, the hyper-plane that separates the data points) passes through the origin in?

- **0.** $`n^{th}`$dimension  (**YOUR SELECTION**)
- **1.** $`n+1^{th}`$dimension  (**CORRECT**)
- **2.** $`n-1^{th}`$dimension
- **3.** It is not possible to decide whether it passes through the origin
  
  in any of the dimension

## Question 6 (mcq)

In the diagram shown below, the blue data points belong to positive class $`(\mathbf{w^Tx} \geq 0)`$ and red data points belong to negative class $`(\mathbf{w^Tx} < 0)`$. The number of misclassified data points according to the decision line as shown in the figure is?

![image](images/699a24dc7b400896.png)

- **0.** 0
- **1.** 1
- **2.** 2  (**YOUR SELECTION**)
- **3.** Insufficient information  (**CORRECT**)

## Question 7 (mcq)

The table below shows the truth table for NAND gate (a Boolean

function). Suppose that the perceptron model is to be used for learning

the decision line such that it separates all the data points with zero classification error

```math
\begin{array}{|c|c|c|}
\hline
x_1 & x_2 & y \\
\hline
0 & 0 & 1 \\
1 & 0 & 1 \\
0 & 1 & 1 \\
1 & 1 & 0 \\
\hline
\end{array}
```

The value of the bias term ($`w_0`$) should strictly be

- **0.** Positive  (**CORRECT**; **YOUR SELECTION**)
- **1.** Non-negative
- **2.** negative
- **3.** Depends on the other weight($`w_1,w_2`$) values

## Question 8 (mcq)

**Shared question context**

**Common data for question 8,9 and 10

**

In the figure shown below, the blue points belong to class 1 (positive class) and the red points belong to class 0 (negative class). Suppose that we use a perceptron model, with the weight vector $`\mathbf{w}`$ as shown in the figure, to separate these data points. We define the point belongs to class 1 if $`\mathbf{w}^T\mathbf{x} \ge 0`$ else it belongs to class 0.

![image](images/f4ff2ccf19cf62b0.png)

The point $`G`$ and $`C`$ will be classified as?

Note: the notation $`(G,0)`$ denotes the point $`G`$ will be classified as class-0 and $`(C,1)`$ denotes the point $`C`$ will be classified as class-1

- **0.** (G, 0), (C, 0)
- **1.** (G, 1), (C, 0)
- **2.** (G, 0), (C, 1)  (**CORRECT**)
- **3.** (G, 1), (C, 1)

**Your submitted answer:** [not present in saved_answers]

## Question 9 (mcq)

The statement that “there exists more than one decision lines

that could separate these data points with zero error ” is,

- **0.** True  (**CORRECT**)
- **1.** False

**Your submitted answer:** [not present in saved_answers]

## Question 10 (mcq)

Suppose that we multiply the weight vector w by -1. Then the

same points G and C will be classified as?

- **0.** (G, 0), (C, 0)
- **1.** (G, 1), (C, 0)  (**CORRECT**)
- **2.** (G, 0), (C, 1)
- **3.** (G, 1), (C, 1)

**Your submitted answer:** [not present in saved_answers]

---

# Week 2 Practice Assignment 2

Recorded score: **64** | Submitted: **Yes**

## Question 1 (mcq)

It has been shown in the lecture that using a network of perceptrons can solve XOR problem. Recall that for the Boolean functions OR and AND, a single perceptron divided the input space into two regions (that is, one half belongs to the positive class and the other half belongs to the negative class).In a similar line, the network of perceptrons used in the lecture to implement the XOR Boolean function divides the input space into how many  regions?

- **0.** 2  (**CORRECT**)
- **1.** 4  (**YOUR SELECTION**)
- **2.** 6
- **3.** 8

## Question 2 (mcq)

How many hidden layers are there in the network shown below? Here,  $`x_1`$ and $`x_2`$ denote the inputs and  $`y`$ is the output from the neuron.

![image](images/4cb8f68d3e745c22.png)

- **0.** 1  (**YOUR SELECTION**)
- **1.** 2  (**CORRECT**)
- **2.** 3
- **3.** 4

## Question 3 (mcq)

The figure below shows the decision boundaries learned by a network of perceptrons. In the diagram, A and D belong to the positive class (1), C and B belong to the negative class (0). The points that are in green region will be classified as positive. The points in the white region will be classified as negative. What is the minimum number of neurons required for a network to come up with this kind of decision boundary?

![image](images/102b8b807c033a14.png)

- **0.** 1
- **1.** 2
- **2.** 3  (**CORRECT**; **YOUR SELECTION**)
- **3.** 4
- **4.** 5

## Question 4 (mcq)

Suppose that we have a Multi layer Perceptron with an input layer, one hidden layer and output layer. The hidden layer contains 1024 perceptrons. The output layer contains one perceptron.  Choose the statement(s) that are true about the network?

- **0.** The network is capable of implementing $`2^{1024}`$ Boolean functions  (**CORRECT**)
- **1.** The network is capable of implementing $`2^{10}`$ Boolean functions  (**YOUR SELECTION**)
- **2.** Each perceptron in the hidden layer can take in only 10 Boolean inputs  (**YOUR SELECTION**)

## Question 5 (mcq)

Select the figure that corresponds to the sigmoid function given below,

$`\sigma(x)=\frac{1}{1+\exp(-x+2)}`$

Note: you can use any plotting libraries to plot the function.However, ensure that you are also able to identify the right figure without relying on the plotting libraries

- **0.** ![image](images/4eb6446d7ca9fe07.png)  (**CORRECT**)
- **1.** ![image](images/d3524598c448547e.png)
- **2.** ![image](images/267b6967574fdbe2.png)  (**YOUR SELECTION**)
- **3.** ![image](images/262405523319c500.png)

## Question 6 (short_answer)

Common dataset for Question 6 & 7

There are two data points $`x_1`$ and $`x_2`$, sampled from a sigmoid function of the form

$`\sigma(x)=\frac{1}{1+\exp(-(wx+b))}`$.

![image](images/615366b0f0e1e7eb.png)

.

Adjust the sliders $`w`$ and $`b`$ such that the function goes through the points $`x_1`$ and $`x_2`$.

Enter the values of $`w`$ and $`b`$ here, (The answer will be accepted if it is within the

range of $`w^* \pm 1`$ and $`b^* \pm 0.5`$).

$`w`$ = ____?

**Expected answer / accepted response:**

- 9,11

**Your submitted answer:** 10

## Question 7 (short_answer)

There are two data points $`x_1`$ and $`x_2`$, sampled from a sigmoid function of the form

$`\sigma(x)=\frac{1}{1+\exp(-(wx+b))}`$.

![image](images/615366b0f0e1e7eb.png)

.

Adjust the sliders $`w`$ and $`b`$ such that the function goes through the points $`x_1`$ and $`x_2`$.

Enter the values of $`w`$ and $`b`$ here, (The answer will be accepted if it is within the

range of $`w^* \pm 1`$ and $`b^* \pm 0.5`$).

$`b`$ = ____?

**Expected answer / accepted response:**

- 1.5,2.5

**Your submitted answer:** 2

## Question 8 (mcq)

Which of the following statements about the sigmoid function

$`\sigma(z)=\frac{1}{1+exp(-z)}`$

is (are) true?

- **0.** The function is continuosly differentiable  (**CORRECT**; **YOUR SELECTION**)
- **1.** The function is monotonic  (**CORRECT**; **YOUR SELECTION**)
- **2.** The function attains its maximum when z $`\rightarrow`$ -$`\infty`$
- **3.** The function is bounded between 0 and 1  (**CORRECT**; **YOUR SELECTION**)

## Question 9 (mcq)

Consider the Taylor series expansion of the loss function

$`\mathcal{L}(\theta+ \eta u) = \mathcal{L}(\theta)+\eta*u^T \nabla_{\theta}\mathcal{L}(\theta)+\frac{\eta^2}{2!}*u^T\nabla_{\theta}^2\mathcal{L}(\theta)u+ \frac{\eta^3}{3!} \cdots +\frac{\eta^4}{4!} \cdots </center>`$,

the terms

$`\mathcal{L}(\theta)`$,$`\nabla_{\theta}\mathcal{L}(\theta)`$ and $`\nabla_{\theta}^2\mathcal{L}(\theta)`$are, respectively,

- **0.** vector,vector,vector
- **1.** vector,scalar,matrix
- **2.** scalar,scalar,scalar
- **3.** scalar,vector,matrix  (**CORRECT**; **YOUR SELECTION**)

## Question 10 (short_answer)

Consider a function $`f(w)=0.1w^2+w-1`$.  Suppose that we use the gradient descent algorithm to find the minima of the function iteratively. With the initial guess for the $`w`$ to be  $`w_0=10`$ and taking the step size $`\eta=0.5`$, find the value of $`w`$ after three updates.

**Expected answer / accepted response:**

- 5.8,6

**Your submitted answer:** 5.935

## Question 11 (mcq)

The diagram below shows three functions $`f`$, $`g`$ and $`h`$. The function $`h`$ is obtained by combining the functions $`f`$ and $`g`$. Choose the right combination that generated $`h`$.

![image](images/7f7ff6220a43d17b.png)

- **0.** h=f-g
- **1.** h=0.5*(f+g)
- **2.** h=0.5*(g-f)  (**CORRECT**; **YOUR SELECTION**)
- **3.** h=0.5*(f-g)

---

# Week 2 - Graded Assignment 2

Recorded score: **90** | Submitted: **Yes**

## Question 1 (mcq)

Assume that we have an absolutely linearly separable data points $`\mathbf{x_i} \in \mathbb{R}^d, i=1,2,\cdots N`$. Each data point belongs to either class +1 or class -1 (i.e., $`y \in \{+1,-1\}`$).The perceptron outputs 1 if $`(\mathbf{w^Tx}) \geq 0`$ else it outputs -1. Suppose we use the perceptron learning algorithm to separate the data points. Suppose further that the perceptron found $`\mathbf{w}^*`$

that separates the data points. Choose which of the following equations is (are) true.

- **0.** $`y \cdot (\mathbf{w^{*T}x}) \geq 0`$  for all $`\mathbf{x}`$  (**CORRECT**; **YOUR SELECTION**)
- **1.** $`y \cdot (\mathbf{w^{*T}x}) \leq 0`$ for all $`\mathbf{x}`$
- **2.** $`\mathbf{w^{*T}x} \geq 0<gcb-math> for all`$$`\mathbf{x}`$
- **3.** $`\mathbf{w^{*T}x} \leq 0`$ for all $`\mathbf{x}`$

## Question 2 (mcq)

Suppose that we implement the XOR Boolean function using the network shown below. Consider the statement that "A hidden layer with two neurons is suffice to implement XOR''. The statement is

![image](images/0fcbf1282be81e66.png)

- **0.** True  (**CORRECT**; **YOUR SELECTION**)
- **1.** False

## Question 3 (mcq)

Consider a Multilayer Perceptron network shown below.

![image](images/d23b10fe9009ec45.png)

Suppose we wish the network to implement a Boolean function which has the following truth table

```math
\begin{array}{ |c|c|c| }
\hline
x_1 & x_2 & y\\
\hline
 -1 & -1 & 1 \\
 -1 & 1 & -1 \\
 1 & -1 & -1\\
 1 & 1 & -1\\
  \hline
\end{array}
```

Which of the following $`w_0`$ (bias of the perceptron in the output layer) is (are) valid?

Note: $`h_i \in \{0,1\}`$ and $`y \in \{-1,1\}`$. Assume a suitable threshold function.

- **0.** 0  (**CORRECT**)
- **1.** 1  (**CORRECT**)
- **2.** -1  (**CORRECT**)
- **3.** -2  (**CORRECT**)

## Question 4 (mcq)

Consider a sigmoid function $`\dfrac{1}{1+e^{-(wx+b)}}`$. Assume that $`w`$

is a positive quantity. Select all the correct statements about the function

- **0.** Increasing the value of $`b`$ shifts the sigmoid function to the left (i.e., towards negative infinity)  (**CORRECT**; **YOUR SELECTION**)
- **1.** Increasing the value of $`b`$ shifts the sigmoid function to the right (i.e., towards positive infinity)
- **2.** Increasing the value of $`w`$ increases the slope of the sigmoid function  (**CORRECT**; **YOUR SELECTION**)
- **3.** Increasing the value of $`w`$ decreases the slope of the sigmoid function

## Question 5 (mcq)

Consider the data points as shown in the figure below,

![image](images/f19801a5d45dd8ee.png)

Suppose that the sigmoid function given below is used to fit these data points.

```math
\dfrac{1}{1+e^{-{(20x+1)}}}
```

Compute the Mean Square Error (MSE) loss $`\mathcal{L}(w,b)`$

- **0.** 0.126  (**CORRECT**; **YOUR SELECTION**)
- **1.** 0
- **2.** 0.216
- **3.** 1

## Question 6 (mcq)

Consider the dataset shown below. The points $`x`$ are sampled from a sigmoid function of the form $`\sigma(x) = \dfrac{1}{1+e^{-(wx+b)}}`$

```math
\begin{array}{ |c|c| } \hline x & y\\ \hline -1 & 0.5 \\ 0.2 & 0.97 \\ \hline \end{array}
```

Suppose that we run the gradient descent algorithm with the parameters $`w`$ and $`b`$ initialized to $`w_0=2`$ and $`b_0=2`$. Select the right sequence that represents the sequence of updates correspond to $`w`$ and $`b`$

Note: You are welcome to write a small piece of code to find the answer.

- **0.** $`w_t = [2.008,\ 2.19,\ 2.39], \qquad b_t = [2.04,\ 2.20,\ 2.31]`$
- **1.** $`w_t`$=[2.008,2.19,2.39], $`b_t`$ =[2.04,2.20,2.31]  (**CORRECT**; **YOUR SELECTION**)
- **2.** $`w_t`$=[2.008,2.19,2.39], $`b_t`$ =[1.9,1.19,0.39]
- **3.** $`w_t`$=[-2.008,-2.19,-2.39], $`b_t`$ =[1.9,1.19,0.39]

## Question 7 (mcq)

Suppose that the input to the logistic function is a $`n-`$dimensional vector 
```math
\mathbf{x} = \begin{bmatrix}\\x_1\\x_2\\\vdots \\x_n\end{bmatrix}
```
, then the gradient $`\nabla \mathbf{w}`$ is given as $`\nabla \mathbf{w} = (f(\mathbf{x})-y)*f(\mathbf{x})(1-f(\mathbf{x})*\mathbf{x}`$. The claim is

- **0.** True if $`y`$ is a scalar  (**CORRECT**; **YOUR SELECTION**)
- **1.** True if $`y`$ is a vector
- **2.** False

## Question 8 (mcq)

The function $`f(x)`$ show below is approximated using 150 tower functions. What is the minimum number of neurons required to construct the network that approximates the function?

![image](images/bd4132ed3dd7b317.png)

- **0.** 450
- **1.** 151
- **2.** 301  (**CORRECT**; **YOUR SELECTION**)
- **3.** 300
- **4.** 451
- **5.** 150

---

# Week 3 Practice Assignment 3

Recorded score: **75** | Submitted: **Yes**

## Question 1 (mcq)

**Shared question context**

The diagram below shows a neural network. The network contains two hidden layers and one output layer. The input to the network is a column vector $`\mathbf{x} \in \mathbb{R}^6`$. The first hidden layer contains 12 neurons, the second hidden layer contains 10 neurons and the output layer contains 4 neurons. Each neuron in the $`l^{th}`$ layer is connected to all the neurons in the $`(l+1)^{th}`$ layer. Each neuron has a bias connected to it (not explicitly shown in the figure).

![image](images/7a688e21d3a4ac17.png)

In the diagram, $`\mathbf{W_i}`$ is a matrix and $`\mathbf{x,a_l,h_l, \text{and} \ O}`$ are all column vectors. The notation $`\mathbf{W_i[j,:]}`$ denotes the $`j^{th}`$ row of the matrix $`\mathbf{W_i}`$, $`\mathbf{W_i[:,j]}`$ denotes the $`j^{th}`$ column of the matrix $`\mathbf{W_i}`$ and $`\mathbf{W_{k_{ij}}}`$ denotes an element at $`i^{th}`$ row and $`j^{th}`$ column of the matrix $`\mathbf{W_k}`$.

Choose the correct dimensions of $`\mathbf{W_1}`$ and $`\mathbf{a_1}`$

- **0.** $`\mathbf{a_1}`$ $`\in`$ $`\mathbb{R}^{12 \times 1}`$  (**CORRECT**; **YOUR SELECTION**)
- **1.** $`\mathbf{a_1}`$ $`\in`$ $`\mathbb{R}^{1 \times 12}`$
- **2.** $`\mathbf{a_1}`$ $`\in`$ $`\mathbb{R}^{1 \times 1}`$
- **3.** $`\mathbf{W_1}`$ $`\in`$ $`\mathbb{R}^{12 \times 6}`$  (**CORRECT**; **YOUR SELECTION**)
- **4.** $`\mathbf{W_1}`$ $`\in`$ $`\mathbb{R}^{ 6 \times 12}`$
- **5.** $`\mathbf{W_1}`$ $`\in`$ $`\mathbb{R}^{ 1 \times 12}`$

## Question 2 (mcq)

The output from $`\mathbf{a1_{10}}`$ (that is., 10th neuron in the first hidden layer) is given by (Assume that bias is zero),

- **0.** $`\mathbf{W_1[:,10] \cdot x}`$
- **1.** $`\mathbf{W_1 \cdot x}`$
- **2.** $`\mathbf{W_1[10,:] \cdot x}`$  (**CORRECT**)
- **3.** $`\mathbf{W_1[10,:]^T \cdot x}`$  (**YOUR SELECTION**)

## Question 3 (mcq)

The number of paths through which the output from the $`6^{th}`$ neuron of the first hidden layer influences the final loss of the network is,

- **0.** 2
- **1.** 14
- **2.** 4
- **3.** 40  (**CORRECT**; **YOUR SELECTION**)
- **4.** 10
- **5.** Not possible to say without defining the loss function

## Question 4 (mcq)

Which of the following loss functions can be used for the classification problem?

- **0.** Means Squared error
- **1.** Cross entropy
- **2.** Both Mean Squared Error and Cross Entropy loss can be used  (**CORRECT**; **YOUR SELECTION**)

## Question 5 (short_answer)

How many learnable parameters (including bias) are there in the network?

**Expected answer / accepted response:**

- 258

**Your submitted answer:** 258

## Question 6 (mcq)

Consider the statement ``If the softmax function is used  at the output layer, then each element in $`\mathbf{O}`$ is bounded in the interval zero to one''. The statement is

- **0.** True  (**CORRECT**; **YOUR SELECTION**)
- **1.** False

## Question 7 (mcq)

Suppose that all the parameters of the network are randomly initialized. Suppose further that a linear neuron is used at the output layer. Consider the statement that if all the elements of the input $`\mathbf{x}`$  are zero, then the final output will also be zero. The statement is

- **0.** Always True
- **1.** True only if all the parameters are zero  (**CORRECT**)
- **2.** Always False  (**YOUR SELECTION**)

## Question 8 (mcq)

After understanding the backpropagation algorithm, a student argues that while doing forward propagation it is mandatory to store the outputs of $`\mathbf{a_1,h_1,a_2,h_2,a_3, \cdots }`$ for the given input $`\mathbf{x}`$. The student's argument is

- **0.** Right as those outputs are used during backpropagation
- **1.** Wrong. It is helpful but not mandatory  (**CORRECT**; **YOUR SELECTION**)

---

# Week 3 - Graded Assignment 3

Recorded score: **100** | Submitted: **Yes**

## Question 1 (short_answer)

**Shared question context**

The diagram below shows a neural network used for a classification problem. The network contains two hidden layers and one output layer. The input to the network is a column vector $`\mathbf{x} \in \mathbb{R}^3`$. The first hidden layer contains 3 neurons, the second hidden layer contains 3 neurons

and the output layer contains 3 neurons. Each neuron in the $`l^{th}`$ layer is connected to all the neurons in the $`(l+1)^{th}`$ layer. Each neuron has a bias connected to it (not explicitly shown in the figure).

![image](images/270860992eb93aa0.png)

The weights and biases are initialized as given below,

```math
\mathbf{W_1}= \begin{bmatrix}
0.5488135 & 0.71518937& 0.60276338 \\
 0.54488318 & 0.4236548 & 0.64589411 \\
 0.43758721 & 0.891773 &  0.96366276 \end{bmatrix}
```

```math
\mathbf{W_2}= \begin{bmatrix}
0.56804456 & 0.92559664 & 0.07103606 \\0.0871293 &  0.0202184  & 0.83261985 \\
 0.77815675 & 0.87001215 & 0.97861834 \end{bmatrix}
```

```math
\mathbf{W_3}= \begin{bmatrix}
0.11827443 & 0.63992102 & 0.14335329 \\
 0.94466892 & 0.52184832 & 0.41466194\\
 0.26455561 & 0.77423369 & 0.45615033 \end{bmatrix}
```

```math
\mathbf{b_1}= \begin{bmatrix}
0.38344152 \\
 0.79172504 \\
 0.52889492 \\ \end{bmatrix}
```

```math
\mathbf{b_2}= \begin{bmatrix}
0.79915856 \\
0.46147936 \\
0.78052918 \\ \end{bmatrix}
```

```math
\mathbf{b_3}= \begin{bmatrix}
0.56843395\\
 0.0187898 \\
 0.6176355 \\ \end{bmatrix}
```

The weights that connects outputs from neurons in the previous $`(i-1)`$  layer to a neuron in the present $`i^{th}`$ layer correspond to a row in the weight matrix.The input to the network

```math
\mathbf{x} = \begin{bmatrix}1 \\ 0 \\1
\end{bmatrix}
```

and the corresponding label 
```math
y=\begin{bmatrix} 0 \\ 0 \\ 1 \end{bmatrix}
```
.

All the neurons in the hidden layers use Sigmoid activation function and the neurons in the output layer uses Softmax function. Assume that the network uses the cross entropy loss (use natural log).

You are advised to use the ** Numpy ** package to compute matrix vector multiplications. You can download the initial weights HERE.You can load the weights using

* files = np.load('parameters.npz') *

and use, say,   * file.get('W1') * to get $`\mathbf{W_1}`$ weight matrix.

** Important:** Do Not truncate or round off any elements of the parameters. Use them as is

How many (learnable) parameters are there in the network?

**Expected answer / accepted response:**

- 35.9,36.1

**Your submitted answer:** 36

## Question 2 (mcq)

What is the sum of the elments of output $`\mathbf{a_1}`$? (Choose the nearest option to your answer)

- **0.** 3.7
- **1.** 5.44  (**CORRECT**; **YOUR SELECTION**)
- **2.** 4.16
- **3.** 17.59

## Question 3 (mcq)

What is the sum of the elements of output $`\mathbf{h_1}`$? (Choose the  nearest option to your answer)

- **0.** 2.57  (**CORRECT**; **YOUR SELECTION**)
- **1.** 3.46
- **2.** 0.67
- **3.** 0.42

## Question 4 (short_answer)

The sum of the elements of $`\mathbf{[a_2,h_2,a_3]}`$, respectively, are $`[6.4,2.63,4.87]`$. What is the loss value?

**Expected answer / accepted response:**

- 0.83,0.87
- 1.1,1.3

**Your submitted answer:** 0.856

## Question 5 (mcq)

Choose the vector that corresponds to $`\nabla_{a_3}\mathscr{L}(\theta)`$.

- **0.**
  
  ```math
  \begin{bmatrix} 0 \\
  0 \\
  -2.35
  \end{bmatrix}
  ```
- **1.**
  
  ```math
  \begin{bmatrix} 0 \\
  0 \\
  2.35
  \end{bmatrix}
  ```
- **2.**
  
  ```math
  \begin{bmatrix} 0.23 \\
  0.33 \\
  -2.35
  \end{bmatrix}
  ```
- **3.**
  
  ```math
  \begin{bmatrix} 0.23 \\
  0.33 \\
  0.42
  \end{bmatrix}
  ```
- **4.**
  
  ```math
  \begin{bmatrix} 0.23 \\
  0.33 \\
  -0.57
  \end{bmatrix}
  ```
  
  (**CORRECT**; **YOUR SELECTION**)
- **5.**
  
  ```math
  \begin{bmatrix} -0.23 \\
  -0.33 \\
  0.57
  \end{bmatrix}
  ```

## Question 6 (mcq)

We know that after computing gradients, we update the values of $`\mathbf{b_2}`$ by subtracting its gradient, as shown below,

$`\mathbf{b_2}-\eta \nabla_{b_2}\mathscr{L}(\theta)`$.

Which of the following  is the gradient vector of $`\mathbf{b_2}`$?

- **0.**
  
  ```math
  \begin{bmatrix} 0.018 \\
  -0.019 \\
  -0.003
  \end{bmatrix}
  ```
  
  (**CORRECT**; **YOUR SELECTION**)
- **1.**
  
  ```math
  \begin{bmatrix} 0.0 \\
  0.0 \\
  0.0
  \end{bmatrix}
  ```
- **2.**
  
  ```math
  \begin{bmatrix} 0.003 \\
  0.01 \\
  -0.18
  \end{bmatrix}
  ```
- **3.**
  
  ```math
  \begin{bmatrix} 0.23 \\
  0.33 \\
  0.42
  \end{bmatrix}
  ```

## Question 7 (short_answer)

Update all the parameters with the calculated gradients. Forward propagate the input through the network. What is the new loss value ? (Take $`\eta=1`$)

**Expected answer / accepted response:**

- 0.07,0.08
- 0.1,0.2

**Your submitted answer:** 0.0725

---

# Week 4 Practice Assignment 4

Recorded score: **57** | Submitted: **Yes**

## Question 1 (mcq)

Consider four functions $`f_1(x)= \log_2(x)`$, $`f_2(x)=\log_e(x)`$, $`f_3(x)=\log_{10}(x)`$ and $`f_4(x)=0.5 x^2`$ . Which of these functions has a steep slope at the point $`x=1`$?

- **0.** f_1(x)  (**CORRECT**; **YOUR SELECTION**)
- **1.** f_2(x)
- **2.** f_3(x)
- **3.** f_4(x)

## Question 2 (mcq)

The figure below shows contours of a surface.

![image](images/42e699881c835896.png)

Suppose that a man walks, from -1 to +1,  on both the horizontal $`(x)`$ axis and the vertical $`(y)`$ axis. The statement that the man would have seen the slope changes rapidly along the $`x`$-axis than the $`y-`$axis is,

- **0.** True  (**CORRECT**; **YOUR SELECTION**)
- **1.** False
- **2.** not possible to say

## Question 3 (mcq)

Select the behaviour of the Gradient descent algorithm that uses the following update rule,

$`w_{t+1} = w_t - \eta \nabla w_t`$

where $`w`$ is a weight and $`\eta`$ is a learning rate.

- **0.** The weight update is tiny at a gentle loss surface  (**CORRECT**; **YOUR SELECTION**)
- **1.** The weight update is tiny at a steep loss surface
- **2.** The weight update is large at a steep loss surface  (**CORRECT**)
- **3.** The weight update is large at a gentle loss surface  (**YOUR SELECTION**)

## Question 4 (short_answer)

Consider a momentum based gradient descent rule given below

$`u_t = \beta u_{t-1}+\nabla w_t`$

$`w_{t+1}=w_t-\eta u_t`$

Suppose that the algorithms runs for 100 iterations, that is $`t=(0,1,2, \cdots ,99)`$.

What is the contribution of $`\nabla w_0`$ to history $`u_t`$ at 100th iteration $`(t=99)`$. Assume $`u_{-1}=0, \beta=0.9`$

(If your answer is 0.0013, enter it as is upto 6 decimal points. Do not use scientific notation)

**Expected answer / accepted response:**

- 0.000027,0.000031

**Your submitted answer:** 0

## Question 5 (mcq)

The statement that `` Nesterov Accelerated Gradient descent algorithm always does a course correction ahead of momentum based gradient descent'' is,

- **0.** True  (**CORRECT**; **YOUR SELECTION**)
- **1.** False

## Question 6 (mcq)

A team has a data set that contains 10000 samples for training a feed forward neural network. Suppose they decided to used stochastic  gradient descent algorithm to update the weights. How many times do the weights get updated after training the network for 10 epochs?

- **0.** 1000
- **1.** 10000  (**YOUR SELECTION**)
- **2.** 100000  (**CORRECT**)
- **3.** 10

## Question 7 (mcq)

A team has a data set that contains 10000 samples for training a feed forward neural network. Suppose they decided to use the gradient descent algorithm to update the weights. Suppose further that they use line search algorithm for the learning rate as follows, $`\eta = [0.01,0.1,1,2,10]`$. How many times do the weights get updated after training the network for 10 epochs? (Note, for each weight update the absolute difference between the current loss and the loss at the previous epoch should be high)

- **0.** 50
- **1.** 500000
- **2.** 100000
- **3.** 10  (**CORRECT**; **YOUR SELECTION**)

---

# Week 4 - Graded Assignment 4

Recorded score: **77** | Submitted: **Yes**

## Question 1 (mcq)

The figure below shows the contours of a 3D surface. Some points in the figure are marked with the labels $`(a,b,c,d,e)`$ that correspond to either maxima or minima.

![image](images/af6279fc246d23a2.png)

Select all true statements about the map

- **0.** The function has four minima  (**CORRECT**; **YOUR SELECTION**)
- **1.** The function has 4  maxima
- **2.** The function has  only one maximum  (**CORRECT**; **YOUR SELECTION**)
- **3.** The function has only one minimum
- **4.** It is not possible to decide whether the labels correspond to a minima or maxima without color coding the map

## Question 2 (mcq)

Consider a loss function $`L(w)=0.1 w^2`$. The gradient descent rule is used to update the weight value as following: $`w_{t+1} = w_t - \eta \nabla w_t`$ where, $`\nabla w_t`$ is the gradient of the loss function with respect to $`w_t`$. Suppose that you need to choose between two learning rates $`\eta \in \{1, 10\}`$ so that the algorithm converges to zero loss quickly. Select the correct statements

- **0.** $`\eta=1`$ is a good choice if $`w`$ is initialized to 1 (that is, $`w_0=1`$)  (**CORRECT**; **YOUR SELECTION**)
- **1.** $`\eta=10`$ is a good choice if $`w`$ is initialized to 1 (that is, $`w_0=1`$)
- **2.** $`\eta=1`$ is a good choice if $`w`$ is initialized to 10 (that is, w_0=10)  (**CORRECT**; **YOUR SELECTION**)
- **3.** $`\eta=10`$ is a good choice if $`w`$ is initialized to 10 (that is, $`w_0=10)`$

## Question 3 (short_answer)

Consider the same loss function used in the question above, $`L(w)=0.1 w^2`$. Suppose that we prefer to use momentum based gradient descent rule  to update the weight value as given below

$`u_{t}=\beta u_{t-1}+ \nabla w_t`$

$`w_{t+1} = w_t - \eta u_t`$

where, $`\nabla w_t`$ is the gradient of the loss function with respect to $`w_t`$. What is the loss value after 100 iterations? Take,$`w_0=1`$,$`\beta = 0.9`$ and $`\eta=10`$.

(Writing a small piece of code helps :-)).

**Expected answer / accepted response:**

- 0.000004,0.000006

**Your submitted answer:** 5.07e-06

## Question 4 (mcq)

Select the true statements about the factor $`\beta`$ used in the momentum based gradient descent algorithm

- **0.** Setting $`\beta=0.1`$ allows the algorithm to move faster than vanilla (plain) gradient descent algorithm  (**CORRECT**)
- **1.** Setting $`\beta=1`$ makes it equivalent to vanilla gradient descent algorithm
- **2.** Setting $`\beta=0`$ makes it equivalent to vanilla gradient descent algorithm  (**CORRECT**; **YOUR SELECTION**)
- **3.** Oscillation around the minimum will be less if we set $`\beta=0.1`$ than setting $`\beta=0.99`$  (**CORRECT**; **YOUR SELECTION**)

## Question 5 (short_answer)

Consider a  Sigmoid neuron with a single input. The value of input $`x=0.5`$ and the true output value $`y=1`$. The weight and bias of the neuron are initialized to $`w_0=5`$ and $`b_0=-5`$. The model uses Nesterov Accelerated gradient descent algorithm with $`\beta=0.9`$ and $`\eta=0.1`$. Also,it uses Mean Square Error (MSE) loss of the form $`L(w)=\frac{1}{2}(\hat{y}-y)^2`$.

Suppose that the model has been trained for 10 iterations (iteration starts from zero). The state of the parameters at $`10^{th} (t=9)`$ iteration is as follows,

$`u_{8}=0.8, w_{9}=2.5,b_9=0`$

Calculate the gradient of look-ahead value for the next weight update.

**Expected answer / accepted response:**

- -0.059,-0.052

**Your submitted answer:** -0.0202

## Question 6 (mcq)

Suppose that we implement the momentum based gradient descent to a feed forward neural network shown below.

![image](images/2ff8a32c609d1f50.png)

The parameter  update rule for the weight matrix $`\mathbf{W_3}`$ is written as follows,

$`u_3^{t} = \beta u_3^{t-1} +\nabla a_3^{t}(h_2^t)^T`$

$`W_3^{t+1} = W_3^t - \eta u_3^{t}`$

Choose the correct statements about the update rule

- **0.** At any given time step $`u_3^t`$ is a vector
- **1.** At any given time step $`u_3^t`$ is a matrix  (**CORRECT**; **YOUR SELECTION**)
- **2.** The update rule for $`u_3^t`$ is wrong, the second term should have been written as $`\nabla W_3^{t}`$
- **3.** $`\beta`$ is a scalar  (**CORRECT**; **YOUR SELECTION**)

## Question 7 (mcq)

The figure below shows the change in  loss value over iterations

![image](images/17feac4b0172cb9e.png)

The oscillation in the loss value might be due to

- **0.** Stochastic gradient descent algorithm used for parameter updates  (**CORRECT**; **YOUR SELECTION**)
- **1.** Mini-batch gradient descent algorithm used for parameter updates  (**CORRECT**; **YOUR SELECTION**)
- **2.** Batch gradient descent with constant learning rate algorithm used for parameter updates
- **3.** Batch gradient descent with line search algorithm used for parameter updates

---

# Week 5 - Graded Assignment 5

Recorded score: **90** | Submitted: **Yes**

## Question 1 (mcq)

**Shared question context**

Common data for Q1 and Q2

The figures below show contours of a loss surface generated by the following model under two different settings,

$`\hat{y} = w_1x_1+w_2x_2`$

$`\mathscr{L}(w_1,w_2)=\frac{1}{2m} \sum \limits_{i=1}^m (\hat{y}-y)^2`$

where, $`m`$ is a number of training samples, $`x_1`$ and $`x_2`$ are  sparse feature  and $`y`$ is the corresponding ground truth.

Assume that both features $`x_1`$ and $`x_2`$ are normalized to be in the same range.

![image](images/c909f3e6d0555b03.png)

Which of the following statement(s) is (are) true?

- **0.** In figure $`\textbf{a}`$, the feature $`x_1`$ is sparse and the feature $`x_2`$ is dense
- **1.** In figure $`\textbf{a}`$, the feature $`x_1`$ is dense and the feature $`x_2`$ is sparse  (**CORRECT**; **YOUR SELECTION**)
- **2.** In figure $`\textbf{b}`$, the feature $`x_1`$ is dense and the feature $`x_2`$ is sparse
- **3.** In figure $`\textbf{b}`$, the feature $`x_1`$ is sparse and the feature $`x_2`$ is dense  (**CORRECT**; **YOUR SELECTION**)

## Question 2 (mcq)

Suppose that we use the Gradient Descent algorithm with suitable learning rate (so that it won't move past the minimum). If the  weights are initialized to $`w_1=-6,w_2=0`$, then the algorithm follows the trajectory as shown in the figure below.

![image](images/dd122e8eea56e7de.png)

The claim is

- **0.** True
- **1.** False  (**CORRECT**; **YOUR SELECTION**)
- **2.** It is not possible to decide whether the claim is true or false without running the algorithm

## Question 3 (mcq)

The figure below shows a gradient profile. Suppose we use the AdaGrad algorithm to compute $`v_t`$. Then which of the following figures show the effective learning rate of the algorithm

![image](images/9ea9a8ee5a0226ec.png)

- **0.** ![image](images/ed5ba4c0881b26b9.png)
- **1.** ![image](images/dd87fdbca8d24ec1.png)  (**CORRECT**; **YOUR SELECTION**)
- **2.** ![image](images/036622948b4a290a.png)
- **3.** ![image](images/9f73e5236d780765.png)

## Question 4 (short_answer)

**Shared question context**

**Common Data Q4-Q6**

Consider a gradient profile $`\nabla w_t=[1,0.9,0.6,0.01,0.1,0.2,0.5,0.55,0.56]`$.

Assume $`v_{-1}=0`$,$`\epsilon=0`$, $`\beta = 0.9`$ and the initial learning rate, $`\eta_{-1}=0.1`$

Suppose that we use the AdaGrad algorithm. What is the value of $`η_6`$?

(enter the answer to 2 decimal points

**Expected answer / accepted response:**

- 0.05,0.07

**Your submitted answer:** 0.0636

## Question 5 (mcq)

Suppose that we compute $`η_{100}`$.Then the statement that the value of $`η_{100}`$ will

be greater than $`η_6`$ is

- **0.** True
- **1.** False  (**CORRECT**; **YOUR SELECTION**)
- **2.** Not possible to decide

## Question 6 (short_answer)

Suppose that we use RMSProp algorithm. What is the value of $`n_6`$?

**Expected answer / accepted response:**

- 0.23,0.27

**Your submitted answer:** 0.154

## Question 7 (mcq)

The diagram below shows a loss curve $`L(w)`$. Suppose we decided to use Adam and Momentum based Gradient descent (MGD) algorithms to minimize the loss function. Suppose further that weights of both the algorithms are initialized at, $`w_0=-2`$ with the initial learning rate set to 0.1.

![image](images/c134d046bf0a7bc6.png)

Suppose you run the algorithm for 10 iterations with the default values of $`\beta`$, that is, $`\beta_1=0.9, \ \beta_2=0.999, \beta1_{-1}=\beta2_{-1}=0`$.

Which of the following statement(s) is (are) true?

(Of course, write a small piece of code)

- **0.** MGD moves past the minimum because of added momentum  (**CORRECT**; **YOUR SELECTION**)
- **1.** Adam moves past the minimum because of added momentum
- **2.** Adam doesn't move past the minimum because of adaptive learning rate  (**CORRECT**; **YOUR SELECTION**)
- **3.** MGD is closer to the minimum than Adam, after 10 iterations  (**CORRECT**; **YOUR SELECTION**)
- **4.** Adam is closer to the minimum than MGD, after 10 iterations

---

# Week 5 - Practice Assignment

Recorded score: **0** | Submitted: **No**

## Question 1 (short_answer)

**Shared question context**

Consider AdaGrad applied to a single scalar weight $`w`$ with $`v_0=0,\ n=1,\ \epsilon=0`$. The gradients observed at successive iterations are $`\nabla w_1=3,\ \nabla w_2=4,\ \nabla w_3=12`$.

Compute the effective learning rate $`\eta/\sqrt{v_3}`$ at iteration 3. Enter the answer correct to two decimal places.

**Expected answer / accepted response:**

- 0.05 , 0.09

**Your submitted answer:** [not present in saved_answers]

## Question 2 (mcq)

Suppose all gradients from iteration 4 onwards are exactly zero. Which one of the following correctly describes AdaGrad's behaviour from iteration 4 onwards?

- **0.** The accumulated squared gradient $`v_t`$ continues to increase, causing the effective learning rate to decrease toward 0.
- **1.** The accumulated squared gradient remains constant at $`v_3=169`$; thus $`w`$ remains at $`w_3`$.  (**CORRECT**)
- **2.** $`v_t`$ decays over time, allowing the effective learning rate to increase.

**Your submitted answer:** [not present in saved_answers]

## Question 3 (mcq)

RMSProp replaces AdaGrad’s cumulative sum with an exponentially decaying average

![image](images/029b7923f2eb336e.png)

How does this change of $`v_t`$  affect the learning rate compared to AdaGrad?

- **0.** It makes $`v_t`$ grow faster, so the learning rate decays more quickly than AdaGrad.
- **1.** The effective learning rate need not decay to zero and can recover in low-gradient regions — avoiding AdaGrad’s premature stalling.  (**CORRECT**)
- **2.** It freezes $`v_t`$ at its initial value, so the learning rate stays constant
- **3.** It removes the dependence on the gradient entirely.

**Your submitted answer:** [not present in saved_answers]

## Question 4 (mcq)

Consider the RMSprop optimization algorithm with the following update equations:

```math
v_t=\beta v_{t-1}+(1-\beta)(\nabla w_t)^2
```

```math
v_t=\beta v_{t-1}+(1-\beta)(\nabla w_t)^2,
\qquad
w_{t+1}=w_t-\frac{\eta}{\sqrt{v_t   \epsilon } }\nabla w_t.
```

where $`0<\beta<1`$. The value of $`v_{-1}=0`$, $`\eta=1`$, and $`\epsilon`$ is a small positive constant.

Suppose the algorithm run for several iterations using three different values of the decay parameter:

```math
\beta\in\{0.2,0.6,0.95\}
```

Which of the following statements are correct?

- **0.** The effective learning rate decays more slowly for $`\beta=0.95`$ than for $`\beta=0.2`$.  (**CORRECT**)
- **1.** The effective learning rate decays more slowly for $`\beta=0.2`$ than for $`\beta=0.95`$.
- **2.** The effective learning rate decays more slowly for $`\beta=0.95`$ than for $`\beta=0.6`$.  (**CORRECT**)
- **3.** The effective learning rate decays more slowly for $`\beta=0.6`$ than for $`\beta=0.95`$.

**Your submitted answer:** [not present in saved_answers]

## Question 5 (mcq)

Why is bias correction needed in the Adam optimizer?

- **0.** To prevent the learning rate from becoming too large in the early iterations.
- **1.** To correct the underestimated moving averages of the first and second moments at the beginning of training.  (**CORRECT**)
- **2.** To ensure the learning rate remains constant throughout training.
- **3.** To guarantee the effective learning rate is monotonically decreasing.

**Your submitted answer:** [not present in saved_answers]

## Question 6 (mcq)

Which statements about **AdaMax** and **NAdam** are **TRUE**? Select all that apply.

- **0.** AdaMax replaces Adam’s $`L^2`$ second moment with an $`L^\infty`$ (max-norm) quantity $`v_t=\max(\beta_2v_{t-1},|\nabla w_t|)`$.  (**CORRECT**)
- **1.** In AdaMax, bias correction is applied to $`m_t`$ but not to $`v_t`$.  (**CORRECT**)
- **2.** NAdam incorporates a Nesterov-style look-ahead into Adam’s first-moment term.  (**CORRECT**)
- **3.** Under a sequence of zero gradients, AdaMax’s max-norm denominator increases the effective learning rate faster than exponential averaging does.

**Your submitted answer:** [not present in saved_answers]

## Question 7 (short_answer)

A cosine-annealing (warm-restart) schedule $`\eta_t=\eta_{\min}+\frac{\eta_{\max}-\eta_{\min}}{2}\left(1+\cos\left(\frac{\pi\,t\%(T+1)}{T}\right)\right)`$ uses $`\eta_{\min}=0,\ \eta_{\max}=1,\ T=10`$. Compute $`\eta_5`$. Enter the answer correct to one decimal place.

**Expected answer / accepted response:**

- 0.5

**Your submitted answer:** [not present in saved_answers]

## Question 8 (mcq)

Cosine annealing with warm restart uses

```math
\eta_t=\eta_{\min}+\frac{\eta_{\max}-\eta_{\min}}{2}\left(1+\cos\left(\frac{\pi\,(t\bmod(T+1))}{T}\right)\right)
```

A student proposes replacing cosine annealing with an exponential decay $`\eta_t=\eta_0e^{-kt}`$ (with hyperparameters $`\eta_0,k>0`$). What is the *primary advantage* of cosine annealing over such a monotone decay in the presence of saddle points in the loss surface?

- **0.** Cosine annealing is smoother and therefore always yields a lower final training loss.
- **1.** Cosine annealing eventually reaches a smaller $`\eta_{\min}`$ than exponential decay.
- **2.** Cosine annealing periodically  restart the learning rate at $`\eta_{\max}`$, allowing the optimizer to escape saddle points.  (**CORRECT**)
- **3.** Cosine annealing has fewer hyperparameters than exponential decay

**Your submitted answer:** [not present in saved_answers]

---

# Week 6 Practice Assignment 6

Recorded score: **0** | Submitted: **No**

## Question 1 (mcq)

The figure below shows a set of points from a training set.

![image](images/022f7a3dd0c32f28.png)

The statement that using a simple model $`\hat{f}(x)=w_0+w_1x`$ is sufficient to make the testing error zero is.

- **0.** True, if the true function that generated the data points is f(x)=0.5  (**CORRECT**)
- **1.** False, if the true function that generated the data points is $`f(x)= \sin(kx)`$, where $`k`$ is a constant.  (**CORRECT**)

**Your submitted answer:** [not present in saved_answers]

## Question 2 (mcq)

Consider two models $`\hat{f_1}(x) = w_0+w_1x`$ and $`\hat{f_2}(x) = w_0+w_1 x^2 + w_5 x^5`$. Which of these model has higher complexity?

- **0.** $`\hat{f_1}(x)`$
- **1.** $`\hat{f_2}(x)`$  (**CORRECT**)
- **2.** It is not possible to decide without knowing the true distribution of data points in the dataset.

**Your submitted answer:** [not present in saved_answers]

## Question 3 (mcq)

Consider the surface of a function $`\mathscr{L}(w,b) =-e^{-(w^2+b^2)}+1`$ as shown below.

![image](images/98cc58831508aa1a.png)

Suppose that $`w^*`$ and $`b^*`$ are the values for which the function attains its minimum. Then choose the correct statements

- **0.** $`\mathscr{L}(w^*,b^*) \neq 0`$
- **1.** $`\mathscr{L}(w^*,b^*) =0`$  (**CORRECT**)
- **2.** $`\nabla \mathscr{L}(w^*,b^*) =0`$  (**CORRECT**)
- **3.** $`\nabla \mathscr{L}(w^*,b^*) \neq 0`$

**Your submitted answer:** [not present in saved_answers]

## Question 4 (mcq)

The statement that $`L_2`$ regularization penalizes all the parameters in the network equally, is

- **0.** True, if all the eigen values of the Hessian Matrix are equal  (**CORRECT**)
- **1.** False, if all the eigen values of the Hessian Matrix are equal

**Your submitted answer:** [not present in saved_answers]

## Question 5 (mcq)

Consider the problem of recognizing an alphabet (in upper case or lower case) of English language in an image. There are 26 alphabets in the language. Therefore, a team decided to use CNN network to solve this problem. Suppose that  data augmentation technique is being used for regularization. Then which of the following transformation(s) on all the training images is (are) appropriate to the problem

- **0.** Cropping  (**CORRECT**)
- **1.** Rotating the images by $`\pm 10^{\circ}`$  (**CORRECT**)
- **2.** Rotating the images by $`180^{\circ}`$
- **3.** Translating image by 1 pixel in all direction  (**CORRECT**)

**Your submitted answer:** [not present in saved_answers]

## Question 6 (mcq)

Suppose that we apply Dropout regularization to a feed forward neural network. Suppose further that mini-batch gradient descent algorithm is used for updating the parameters of the network. Choose the correct statement(s) from the following statements

- **0.** The dropout probability $`p`$ can be different for each hidden layer  (**CORRECT**)
- **1.** Batch gradient descent cannot be used to update the parameters of the network
- **2.** The weights of the neurons which were dropped during the forward propagation at $`t^{th}`$ iteration will not get updated during $`t+1^{th}`$ iteration
- **3.** Dropout with $`p=0.5`$ acts as a ensemble regularizer  (**CORRECT**)

**Your submitted answer:** [not present in saved_answers]

---

# Week 6 - Graded Assignment 6

Recorded score: **100** | Submitted: **Yes**

## Question 1 (mcq)

Consider two neural networks $`N_1`$ and $`N_2`$. The neural network $`N_1`$ contains $`K_1`$ hidden layers and the neural network $`N_2`$ contains $`K_2`$ hidden layers. Assume that the number of neurons in each hidden layer of both networks is $`n`$ and $`K_1 \gg K_2`$. Which of these models has higher complexity?

- **0.** N_1  (**CORRECT**; **YOUR SELECTION**)
- **1.** N_2
- **2.** Randomly initializing the network parameters may lead to different weight values, leading to different complexity. Therefore, the given information is not sufficient.

## Question 2 (mcq)

Which of the following statements are true according to the following equation used in slide 13 of the lecture,

$`E\big((y-\hat{f}(x))^2 \big)`$

- **0.** The training error can be made zero with sufficiently complex models  (**CORRECT**; **YOUR SELECTION**)
- **1.** The training error cannot be made zero even with sufficiently complex models due to the presence of irreducible error
- **2.** The test error can be made zero with  sufficiently complex models
- **3.** The testing error cannot be made zero even with sufficiently complex models due to the presence of irreducible error  (**CORRECT**; **YOUR SELECTION**)

## Question 3 (mcq)

Suppose that a model produces zero training error. What happens if we use $`L_2`$ regularization, in general?

- **0.** It might increase training error  (**CORRECT**; **YOUR SELECTION**)
- **1.** It might decrease test error  (**CORRECT**; **YOUR SELECTION**)
- **2.** Reduce the complexity of the model by driving less important weights to close to zero  (**CORRECT**; **YOUR SELECTION**)
- **3.** It might decrease training error

## Question 4 (short_answer)

**Shared question context**

**Common Data Q4-Q8**

Consider a function $`\mathscr{L}(w,b) = 0.5w^2+5b^2+1`$ and its contour given below,

![image](images/87e74eb2b0efad41.png)

What is the value of $`\mathscr{L}(w^*,b^*)`$ where $`w^*`$ and $`b^*`$ are the values that minimize the function $`\mathscr{L}(w,b)`$?

**Expected answer / accepted response:**

- 0.9,1.1

**Your submitted answer:** 1

## Question 5 (short_answer)

What is the sum  of the elements of $`\nabla \mathscr{L}(w^*,b^*)`$?

**Expected answer / accepted response:**

- 0

**Your submitted answer:** 0

## Question 6 (short_answer)

What is the determinant of $`H\mathscr{L}(w^*,b^*)`$, where $`H`$ is the Hessian of the function?

**Expected answer / accepted response:**

- 10

**Your submitted answer:** 10

## Question 7 (mcq)

Compute the Eigenvalues and Eigenvectors of the Hessian. According to the eigenvalues of the Hessian, which parameter is the loss more sensitive to?

- **0.** w
- **1.** b  (**CORRECT**; **YOUR SELECTION**)

## Question 8 (mcq)

Factorize the matrix using Eigenvalue decomposition. Then verify whether the following statement: ``applying regularization does not change the minimum of un-regularized function from  $`(w^*,b^*)`$ (that is, $`(\tilde{w},\tilde{b})=(w^*,b^*)`$''

- **0.** True  (**CORRECT**; **YOUR SELECTION**)
- **1.** False

---

# Week 7 Practice Assignment 7

Recorded score: **78** | Submitted: **Yes**

## Question 1 (mcq)

**Shared question context**

Go to this site :Tensorflow Playground

Scroll down to the section “What Do All the Colours Mean “ to understand the colour

scheme used. For all the questions, we use the data points displayed in the figure below

![image](images/c8d76301af8e826e.png)

Keep the default settings. The neural network has 4 neurons in the first hidden layer, 2 neurons in the second hidden layer and one neuron in the output layer. Now, change the activation function to **Sigmoid.** Train the network by clicking the RUN button. Now it should run for some $`K`$ epochs. Stop the training if the training loss is less than $`0.01`$. Choose the correct statement(s) from the following statements

- **0.** The algorithm took more than 500 epochs to drive the loss value to less than 0.01  (**CORRECT**; **YOUR SELECTION**)
- **1.** Given a sufficient number of epochs (say, 4000), the algorithm converges with the loss value less than 0.008  (**CORRECT**; **YOUR SELECTION**)
- **2.** The network is unable to separate the data points with a non-linear boundary as $`\frac{1}{4}`$ of the input samples are in 3rd quadrant

## Question 2 (short_answer)

Change the activation function to **tanh**. Start training the algorithm by clicking the RUN button. Enter the epoch for which the training error is between 0.008 to 0.1.

**Expected answer / accepted response:**

- 50,200

**Your submitted answer:** 120

## Question 3 (mcq)

The statement that using **tanh** activation function in the network makes the network to converge faster than using **sigmoid** activation function is

- **0.** True  (**CORRECT**; **YOUR SELECTION**)
- **1.** False

## Question 4 (mcq)

Which of the following property of **tanh** activation helps the network to converge faster?

- **0.** It is a monotonically increasing function
- **1.** It is saturated when the magnitude of input is large
- **2.** It allows the output of neurons in each layer to be zero centred  (**CORRECT**; **YOUR SELECTION**)

## Question 5 (mcq)

Which of the following activation functions produce zero-centered

or close to zero-centered outputs?

- **0.** Sigmoid
- **1.** Tanh  (**CORRECT**; **YOUR SELECTION**)
- **2.** ReLU
- **3.** SELU  (**CORRECT**; **YOUR SELECTION**)
- **4.** GELU  (**CORRECT**)

## Question 6 (mcq)

The statement that the activation functions need to be strictly monotonic is

- **0.** True  (**YOUR SELECTION**)
- **1.** False  (**CORRECT**)

---

# Week 7 - Graded Assignment 7

Recorded score: **100** | Submitted: **Yes**

## Question 1 (short_answer)

**Shared question context**

Common Data for Q1 to Q4

Consider a neural network shown below.

![image](images/3ab1505219cc747c.png)

The network uses the function

($`\frac{1}{2}\sum \limits_{i=1}^m (\hat{y}-y)^2)`$

to measure the loss. The network parameters are initialized as follows

```math
W_1 = W_2 =  \begin{bmatrix}10 & 0.1 \\ 0.25 & 10
\end{bmatrix}
```

```math
W_3 = \begin{bmatrix} 10 & 0.1
\end{bmatrix}
```

```math
b_1 = b_2= \begin{bmatrix}1 \\ 1
\end{bmatrix}
```

$`b_3=1`$.

Also, the network parameters are updated using SGD algorithm with $`\eta=1`$

Suppose that the input to the network is $`(x_1=0,x_2=0)`$ and the true label is $`y=0`$. Assume that the Logistic activation function is used throughout the network. Do a forward propagation through the network and compute the loss value?

**Expected answer / accepted response:**

- 0.48,0.51

**Your submitted answer:** 0.5

## Question 2 (short_answer)

What is the value of $`\frac{\partial L}{\partial h_3}`$?

**Expected answer / accepted response:**

- 0.9,1

**Your submitted answer:** 1.0

## Question 3 (short_answer)

What is the gradient of loss with respect to $`W_{31}`$, that is, $`\nabla_{w_{31}}`$? Round the answer to 2 decimal places

**Expected answer / accepted response:**

- 0,0.01

**Your submitted answer:** 0.00

## Question 4 (mcq)

Change the activation function of the output neuron to **ReLU**. Does the weight $`W_3`$ get updated by a larger value?

- **0.** Yes  (**CORRECT**; **YOUR SELECTION**)
- **1.** No

## Question 5 (mcq)

The figure below shows the derivate of two activation functions. Which one belongs to the logistic activation?

![image](images/ddfcf44ddd62c3e3.png)

- **0.** f_1
- **1.** f_2  (**CORRECT**; **YOUR SELECTION**)
- **2.** None of these

## Question 6 (mcq)

Consider a data point $`(10,0)`$ where $`x=10`$ and the respective label $`y=0`$. Suppose that we use a logistic neuron with the $`w_0`$ and $`b_0`$ initialized to 10 and 0

respectively.Suppose further that we use MSE(Mean square error) for classification. The statement that `` If we run the algorithm for 1000 iterations, then the algorithm will converge with zero error'' is

- **0.** True
- **1.** False  (**CORRECT**; **YOUR SELECTION**)

## Question 7 (mcq)

Select the activation function that always gives zero mean and unit variance outputs.

- **0.** ReLU
- **1.** ELU
- **2.** GELU
- **3.** SELU  (**CORRECT**; **YOUR SELECTION**)

---

# Week 8 Practice Assignment 8

Recorded score: **79** | Submitted: **Yes**

## Question 1 (mcq)

Take the code given below. Experiment with the kernels of various size and

choose the correct statement(s)

````
import numpy as np
import cv2
from matplotlib import pyplot as plt
from skimage import io

#Read and d i s p l a y t h e image

X = io.imread('https://picsum.photos/id/237/320/240.jpg')

X = cv2.cvtColor(X, cv2.COLOR_RGB2GRAY)
plt.figure(figsize=(6,4))
plt.imshow(X,cmap='gray')
plt.show()

#D e f i n e k e r n e l s ( v a r y t h e s i z e by c h a n g i n m = 3
n=3
K = (1/(m*n))*np.ones((m,n))
O = cv2.filter2D(X,ddepth=-1,kernel=K)
plt.imshow(O,cmap='gray')
plt.show()
````

- **0.** Increasing the kernel size blurs the image more  (**CORRECT**; **YOUR SELECTION**)
- **1.** Increasing the kernel size blurs the image less
- **2.** Increasing the kernel size sharpen the image more
- **3.** Increasing the kernel size sharpen the image less

## Question 2 (short_answer)

Consider an input image of size $`1000 \times 1000 \times 10`$ where 10 refers to number of channels (Such images do exist!). Suppose we want to apply a convolution operation on the entire image by sliding a kernel of size $`1 \times 1 \times d`$. What should be the depth $`d`$ of the kernel?

**Expected answer / accepted response:**

- 10

**Your submitted answer:** 10

## Question 3 (mcq)

For the same input image in Q2, suppose that we apply the following kernels of differing sizes.

$`K_1: 3 \times 3`$

$`K_2: 7 \times 7`$

$`K_3: 41 \times 41`$

$`K_4: 17 \times 17`$

Assume that stride $`s=1`$ and no zero padding. Among all these kernels which one shrinks the output dimensions the most?

- **0.** K_1
- **1.** K_2
- **2.** K_3  (**CORRECT**; **YOUR SELECTION**)
- **3.** K_4

## Question 4 (short_answer)

Consider an input image of size $`100 \times 100 \times 1`$. Suppose that we used kernel of size $`3 \times 3`$, zero padding $`P=1`$ and stride value $`S=3`$. What will be the output dimension?

**Expected answer / accepted response:**

- 33.9,34.1

**Your submitted answer:** 34

## Question 5 (mcq)

Consider an input image of size $`100 \times 100 \times 3`$. Suppose that we use 10 kernels (filters) each  of size $`1 \times 1`$, zero padding $`P=1`$ and stride value $`S=2`$. How many parameters are there ?

- **0.** 10  (**YOUR SELECTION**)
- **1.** 5
- **2.** 30  (**CORRECT**)
- **3.** 15

## Question 6 (mcq)

Which of the following statements about CNN is (are) true?

- **0.** CNN is suitalble only for natural images
- **1.** The shape of the input to the CNN network should be square
- **2.** CNN is a feed forward network  (**CORRECT**)
- **3.** Weight sharing helps CNN layers to reduce number of parameters  (**CORRECT**; **YOUR SELECTION**)

## Question 7 (mcq)

The statement that it is possible to contrive an example to fool the ConvNets trained for some task by carefully studying its parameters (Assuming that we have access to the network parameters) is

- **0.** True  (**CORRECT**; **YOUR SELECTION**)
- **1.** False

---

# Week 8 - Graded Assignment 8

Recorded score: **40** | Submitted: **Yes**

## Question 1 (mcq)

**Shared question context**

**Common data:**

Consider the input matrix $`X`$ of shape $`3 \times 4`$ and the corresponding ground truth $`y=0.1`$.

Suppose we use a kernel of size $`1 \times 2`$ and the kernel slides over the image with the stride $`s=2`$.

Assume no zero padding.

$`X`$ = 
```math
\begin{bmatrix}1 & -1 & 2 & -2 \\0 & 0 & 0 & 0 \\1 & -1 & 2 & -2\end{bmatrix}
```

```math
K = \begin{bmatrix} 0.6 & -0.2\\
\end{bmatrix}
```

Though you can answer many of the questions with a hand held calculator, you are advised to write a small piece of code to answer two questions at the end (Ya, backprop :-)).

Compute the convolution between $`X`$ and $`K`$ and store the output in the Matrix $`a_1`$. Choose the output dimension (that is, the dimension of the resulting feature map)

- **0.** 3 $`\times`$ 3
- **1.** 2$`\times`$ 2  (**CORRECT**)
- **2.** 3$`\times`$ 2  (**YOUR SELECTION**)
- **3.** 2 $`\times`$ 3

## Question 2 (short_answer)

Enter the sum of the elements in a_1.

**Expected answer / accepted response:**

- 4.7,4.9

**Your submitted answer:** 4.8

## Question 3 (short_answer)

Now, pass the matrix $`a_1`$ through a sigmoid function and store the resultant matrix in $`h_1`$. What is the sum of elements in $`h_1`$?

**Expected answer / accepted response:**

- 3.00, 3.06

**Your submitted answer:** 4.044

## Question 4 (short_answer)

Flatten the matrix $`h_1`$ by concatenating rows (that is, $`[h_{11},h_{12},h_{21},h_{22}]`$ to feed as an input to a sigmoid neuron as follows,

$`a_2 = h_{11}+h_{12}+h_{21}+h_{22}`$

note that this is simply a sum of all the inputs with the weight values fixed to 1 (not a learnable parameter).

$`\hat{y}=h_2 = \sigma(a_2)`$

where, $`\hat{y}`$ is the output of the network.

What is the value of $`\hat{y}`$?

**Expected answer / accepted response:**

- 0.94,0.96

**Your submitted answer:** 0.9828

## Question 5 (short_answer)

Compute the MSE loss $`\mathscr{L}=\frac{1}{2}(\hat{y}-y)^2`$.

**Expected answer / accepted response:**

- 0.3,0.4

**Your submitted answer:** 0.3896

## Question 6 (short_answer)

Now, do backpropagation to compute the gradients and update the weights $`w_1 = 0.6`$ and $`w_2=-0.2`$. Assume $`\eta=1`$.

Enter the value of $`\frac{\partial{L}}{\partial a_2}`$

**Expected answer / accepted response:**

- 0.030,0.050

**Your submitted answer:** 0.0149

## Question 7 (short_answer)

Now, do backpropagation to compute the gradients and update the weights $`w_1 = 0.6`$ and $`w_2=-0.2`$. Assume $`\eta=1`$.

Enter the updated weight value of w_1.

**Expected answer / accepted response:**

- 0.42, 0.58

**Your submitted answer:** 0.5852

---

# Week 9 Practice Assignment 9

Recorded score: **86** | Submitted: **Yes**

## Question 1 (mcq)

Consider the following corpus: ``human machine interface for computer applications.

user opinion of computer system response time. user interface management system.

system engineering for improved response time''. What is the size of the vocabulary of

the above corpus ?

- **0.** 13
- **1.** 14
- **2.** 15  (**CORRECT**; **YOUR SELECTION**)
- **3.** 16

## Question 2 (mcq)

Let $`count(w,c)`$ be the number of times the words $`w`$ and $`c`$ appear together in the corpus

(i.e., occur within a window of few words around each other). Further, let $`count(w)`$ and

$`count(c)`$ be the total number of times the word $`w`$ and $`c`$ appear in the corpus respectively

and let $`N`$ be the total number of words in the corpus. The PMI between $`w`$ and $`c`$ is

then given by:

- **0.** log $`\frac{count(w,c)*count(w)}{N*count(c)}`$
- **1.** log $`\frac{count(w,c)*count(c)}{N*count(w)}`$
- **2.** log $`\frac{count(w,c)*N)}{count(w)*count(c)}`$  (**CORRECT**; **YOUR SELECTION**)

## Question 3 (mcq)

In order to compute SVD for a matrix, the matrix has to be a square matrix. The statement is

- **0.** True
- **1.** False  (**CORRECT**; **YOUR SELECTION**)

## Question 4 (mcq)

Let $`X`$ be the co-occurrence matrix such that the $`(i, j)`$-th entry of $`X`$ captures the PMI

between the $`i`$-th and $`j`$-th word in the corpus. Every row of $`X`$corresponds to the

representation of the $`i-`$th word in the corpus. Suppose each row of$`X`$ is normalized (i.e.,

the $`L_2`$ norm of each row is 1) then the $`(i,j)`$-th entry of $`XX^T`$ captures the:

- **0.** PMI between word $`i`$ and word $`j`$
- **1.** Euclidean distance between word $`i`$ and word $`j`$
- **2.** probability that word $`i`$ co-occurs with word $`j`$
- **3.** cosine similarity between word $`i`$ and word $`j`$  (**CORRECT**; **YOUR SELECTION**)

## Question 5 (mcq)

Let the co-occurrence matrix $`X \in \mathbb{R}^{m \times n}`$ (i.e., there are $`m`$ words and $`n`$ context words).

Once we do a $`k`$-rank approximation of $`X`$ using SVD, we take $`W_{word} = U \Sigma`$ as the matrix

containing the representations of the words. What are the dimensions of $`W_{word}`$ ?

- **0.** m $`\times`$ n
- **1.** n $`\times`$ k
- **2.** m $`\times`$ k  (**CORRECT**; **YOUR SELECTION**)
- **3.** k $`\times`$ m

## Question 6 (mcq)

At the input layer of continuous bag of words model, we multiply a one-hot vector

$`x \in \mathbb{R}^{|V|}`$ with the parameter matrix $`W \in \mathbb{R}^{k \times |v|}`$. What does each column of $`W`$

correspond to ?

- **0.** the representation of the $`i`$-th word in the vocabulary  (**CORRECT**; **YOUR SELECTION**)
- **1.** the $`i`$-th eigen vector of the co-occurrence matrix

## Question 7 (mcq)

Consider the word $`w`$ and a word $`c`$ which appears before it. For example, $`w`$ could be

the word barks and $`c`$ could be the word dog. Let $`v_w`$ and $`u_c`$ be the representations of $`w`$

and $`c`$ respectively. Further, assume that you are training the bag-of-words model using

$`n = 1`$ (i.e., you are training the model to predict the next word given the current word).

Let $`\hat{y}`$ be the output of the model (i.e., $`\hat{y}`$ is the probability distribution over all words in

the vocabulary). In particular, $`\hat{y}_w`$ is the probability assigned by the model to the word

$`w`$. If you are using gradient descent to train the model and $`\eta`$ is the learning rate then

the update rule for $`v_w`$ is given by:

- **0.** v_w=v_w+ $`\eta`$ u_c(1-$`\hat{y_w}`$)  (**CORRECT**)
- **1.** v_w=v_w+ $`\eta`$ $`\hat{y}_w`$ (1-u_c)
- **2.** v_w=v_w- $`\eta`$ $`\hat{y}_w`$ (1-u_c)
- **3.** v_w=v_w- $`\eta`$ u_c(1-$`\hat{y_w}`$)  (**YOUR SELECTION**)

---

# Week 9 - Graded Assignment 9

Recorded score: **89** | Submitted: **Yes**

## Question 1 (mcq)

**Shared question context**

$`\textbf{Common Data for Q1 to Q7}`$

A corpus contains the following sentences,

knowing the name of something is different from knowing something

knowing something about everything is alright

Note: Some calculations require coding. You can use NumPy.

Some useful functions are

np.outer()

np.linalg.svd()

np.transpose()

np.matmul() or @

Suppose that we construct a vocabulary that contains unique words in the corpus. What is the size of the vocabulary,$`\textbf{V}`$?

- **0.** 7
- **1.** 6
- **2.** 11  (**CORRECT**; **YOUR SELECTION**)
- **3.** 5

## Question 2 (short_answer)

Suppose that we use one hot encoding to convert the words in the sentences to vectors. Then each word in the sentences is converted to a vector of size?

**Expected answer / accepted response:**

- 10.9,11.1

**Your submitted answer:** 11

## Question 3 (short_answer)

Construct a co-occurrence matrix using the vocabulary developed in question 1. However, drop the following words from the vocabulary (and hence from the sentences): of, the, alright, about, from. Arrange the words in the vocabulary in alphabetical order. Use a window of size 1, $`k=1`$. How many non-zero entries are there in the matrix?

**Expected answer / accepted response:**

- 16

**Your submitted answer:** 16

## Question 4 (mcq)

By using the cooccurence matrix created in Q3, compute the cosine similarity between the words in the vocabulary. While computing cosine similarity, ensure that each word vector is normalized to have a unit magnitude.  The word $`\textbf{knowing }`$is closest to which of the following words?

- **0.** name
- **1.** something
- **2.** different
- **3.** everything
- **4.** is  (**CORRECT**; **YOUR SELECTION**)

## Question 5 (short_answer)

Compute the Pointwise Mutual Information (PMI) for the pair (knowing,something). Take $`N=9`$ and $`\log`$ to the base 2. (Enter the answer upto 3 decimal places)

**Expected answer / accepted response:**

- 1

**Your submitted answer:** 1

## Question 6 (short_answer)

Calculate the PPMI for Q5 and enter the value upto 3 decimal points

**Expected answer / accepted response:**

- 1

**Your submitted answer:** 1.000

## Question 7 (mcq)

Compute the SVD of the (normalized) co-occurrence matrix and take the rank-1 approximation (round the values in the matrix to 3 decimal points). Which of the following words are closer to the word knowing? We say the word is closer to the word **knowing** if its similarity score is greater than 0.5.

- **0.** different  (**YOUR SELECTION**)
- **1.** everything  (**CORRECT**; **YOUR SELECTION**)
- **2.** name  (**CORRECT**; **YOUR SELECTION**)
- **3.** something  (**YOUR SELECTION**)

## Question 8 (short_answer)

Suppose that we use the  continuous bag of words (CBOW) model to find vector representations of words. Suppose further that we use a context window of size 3 (that is, given the 3 context words, predict the target word $`P(w_t|(w_i,w_j,w_k))`$. The size of  word vectors (vector representation of words) is chosen to be 100 and and the vocabulary contains 10000 words. The input to the network is the one-hot encoding (also called 1-of-V encoding) of word(s). How many parameters (weights), excluding bias, are there in $`W_{word}`$? Enter the answer in thousands. For example, if your answer is 50000, then just enter 50.

**Expected answer / accepted response:**

- 1000

**Your submitted answer:** 1000

---

# Week 10 Practice Assignment 10

Recorded score: **17** | Submitted: **Yes**

## Question 1 (mcq)

RNNs are suitable for Which of the following problems?

- **0.** Given an image, generate a description about it  (**CORRECT**)
- **1.** Given the historical weather data, forecast the weather for the next  $`N`$ days.  (**CORRECT**)
- **2.** Given a speech waveform, convert it into the text.  (**CORRECT**)
- **3.** Given an image, find all objects in the image.

## Question 2 (mcq)

Consider the RNN with the following equations:

$`s_t = \sigma(Ux_t+Ws_{t-1}+b)`$

$`y_t = \mathcal{O}(Vs_t+c)`$

where, $`U,W,V,b,c`$ are parameters of the RNN cell shared across time steps, $`s_t`$ is the state vector at time step $`t`$. Suppose we define the loss $`\mathcal{L}_t(\theta)=- log(y_t)`$,

find $`\frac{\partial \mathcal{L}_t(\theta)}{\partial s_t}`$ at time step 4 ($`t=4`$).

- **0.** $`\frac{\partial \mathcal{L}_t(\theta)}{\partial s_t}`$ = $`\frac{1}{\mathcal{O}(Vs_t+c)}`$
- **1.** $`\frac{\partial \mathcal{L}_t(\theta)}{\partial s_t}`$ = $`\frac{-1}{\mathcal{O}(Vs_t+c)}`$
- **2.** $`\frac{\partial \mathcal{L}_t(\theta)}{\partial s_t}`$ = $`\frac{V\mathcal{O}(Vs_t+c)}{\mathcal{O}(Vs_t+c)}`$
- **3.** $`\frac{\partial \mathcal{L}_t(\theta)}{\partial s_t}`$ = $`\frac{-V \mathcal{O}^{\prime} (Vs_t+c)}{\mathcal{O}(Vs_t+c)}`$  (**CORRECT**; **YOUR SELECTION**)

## Question 3 (mcq)

The statement that both the input and output of RNN should be a sequence is

- **0.** True  (**YOUR SELECTION**)
- **1.** False  (**CORRECT**)

## Question 4 (short_answer)

Suppose that we need to develop an RNN model for sentiment classification. The input to the model is a sentence composed of five words and the output is the sentiments (positive or negative). Assume that each word is represented as a vector of length $`100 \times 1`$ and the output labels are one-hot encoded. Further, the state vector $`s_t`$ is initialized with all zeros of size$`50 \times 1`$. How many parameters (including bias) are there in the network?

**Expected answer / accepted response:**

- 7651.5,7652.5

**Your submitted answer:** [not present in saved_answers]

## Question 5 (mcq)

Select the true statements about BPTT?

- **0.** The gradients of Loss with respect to  parameters are added across time steps  (**CORRECT**)
- **1.** The gradients of Loss with respect to parameters are subtracted across time steps
- **2.** The gradient may vanish or explode, in general,if timesteps are too large  (**CORRECT**)
- **3.** The gradient may vanish or explode if timesteps are too small

**Your submitted answer:** [not present in saved_answers]

## Question 6 (mcq)

The statement that LSTM and GRU solves both the problem of vanishing and exploding gradients in RNN is

- **0.** True  (**YOUR SELECTION**)
- **1.** False  (**CORRECT**)

---

# Week 11 Practice Assignment 11

Recorded score: **100** | Submitted: **Yes**

## Question 1 (mcq)

What is the primary function of the encoder in an encoder-decoder architecture?

- **0.** To generate predictions
- **1.** To compress the input data into a fixed-size context vector  (**CORRECT**; **YOUR SELECTION**)
- **2.** To decode the context vector into output sequences
- **3.** To apply an activation function to the input data

## Question 2 (mcq)

Which of the following applications is commonly associated with encoder-decoder models?

- **0.** Image classification
- **1.** Text summarization  (**CORRECT**; **YOUR SELECTION**)
- **2.** Object detection
- **3.** Anomaly detection

## Question 3 (mcq)

In the context of machine translation, what does the decoder do?

- **0.** Translates the input text directly
- **1.** Encodes the input text into a context vector
- **2.** Generates the target language text from the context vector  (**CORRECT**; **YOUR SELECTION**)
- **3.** Pre-processes the input text for the encoder

## Question 4 (mcq)

What is the main drawback of using a fixed-size context vector in the traditional encoder-decoder architecture?

- **0.** It requires a large amount of training data
- **1.** It can lead to information loss, especially for long sequences  (**CORRECT**; **YOUR SELECTION**)
- **2.** It increases the computational complexity
- **3.** It makes the model difficult to train

## Question 5 (mcq)

Which mechanism is often introduced to address the limitations of a fixed-size context vector in encoder-decoder architectures?

- **0.** Attention mechanism  (**CORRECT**; **YOUR SELECTION**)
- **1.** Dropout
- **2.** Batch normalization
- **3.** Activation function

## Question 6 (mcq)

What is the role of the attention mechanism in an encoder-decoder model?

- **0.** To reduce overfitting by randomly dropping units during training
- **1.** To normalize the input features to have zero mean and unit variance
- **2.** To dynamically focus on different parts of the input sequence during decoding  (**CORRECT**; **YOUR SELECTION**)
- **3.** To apply a non-linear transformation to the input data

## Question 7 (mcq)

Which of the following best describes the function of the attention weights in an encoder-decoder model?

- **0.** They determine the learning rate of the model
- **1.** They scale the output of the encoder
- **2.** They represent the relevance of each input token for generating each output token  (**CORRECT**; **YOUR SELECTION**)
- **3.** They adjust the bias terms in the network

## Question 8 (mcq)

Suppose you have an encoder-decoder model used for translating English sentences to French. If the maximum length of English sentences is 10 words and the maximum length of French sentences is 15 words, how many steps do the encoder and the decoder take, respectively, during the training phase?

- **0.** 10, 15  (**CORRECT**; **YOUR SELECTION**)
- **1.** 1, 15
- **2.** 10, 1
- **3.** 15, 10
- **4.** 1, 1

## Question 9 (short_answer)

Consider an encoder-decoder model with an attention mechanism. The encoder produces hidden states of size 256 for each input token, and the decoder's hidden state is also of size 256. If you are computing the attention weights, what would be the dimension of the resulting attention scores for a single decoder time step, given a source sequence length of 10?

**Expected answer / accepted response:**

- 10

**Your submitted answer:** 10

## Question 10 (short_answer)

**Shared question context**

Common data for Question 10-11:

Consider a simple translation task using an encoder-decoder architecture with attention:

- The encoder processes an input English sentence with 3 words: "I am happy".

- The decoder generates a French sentence with 2 words: $`"J'suis heureux"`$.

- The hidden state size of both the encoder and decoder RNNs is 2.

- Assume we have precomputed alignment scores $`e_{ij}`$ for the attention mechanism.

Given:

- Encoder hidden states $`h_1 = (0.1, 0.3), h_2 = (0.4, 0.5), (h_3 = (0.6, 0.9)`$

- Alignment scores for the first decoder step: $`e_{11} = 0.5, e_{12} = 1.5, e_{13} = 2.5`$

Compute the attention weight $`\alpha _{11}`$ for the first decoder step coming from the first input

word?

**Expected answer / accepted response:**

- 0 ,0.2

**Your submitted answer:** 0.0899

## Question 11 (short_answer)

Compute the sum of the elements of the context vector $`c _{1}`$ for the first decoder step.

**Expected answer / accepted response:**

- 1 ,1.5

**Your submitted answer:** 1.25

---

# Week 11 - Graded Assignment 11

Recorded score: **100** | Submitted: **Yes**

## Question 1 (short_answer)

**Shared question context**

**Common Data:

**In this assignment, we extend the  RNN model implemented in the previous assignment to translate the sequence of characters ``$`x_{source}`$=ariya'' (in Tamil) to ``$`x_{target}`$=learn'' (in English) using a simple encoder decoder architecture as show below. Each character is represented using one hot encoding of size $`5 \times 1`$ as shown in the figure

![image](images/ffba177cd30620a6.png)

The shape of the variables is as follows,

$`U_e,W_e,W_d,U_d,V \in \mathbb{R}^{5 \times 5}`$

$`h_t,s_t,x_{source},x_{target} \in \mathbb{R}^{5 \times 1}`$

$`y_t`$ is a probability distribution over all 5 characters (in the vocabulary) at time step $`t`$. Let the initial state of the decoder is $`s_0=h_5`$. Use cross entropy loss and gradient descent with $`\eta=1`$.

You can download the initial parameters for the network from here. Use the following code to load the weights,

````
np.savez(`parameters_w11',U_e=U_e,W_e=W_e,W_d=W_d,U_d=U_d,V_d=V_d)
parameters = np.load(`parameters.npz')
U_e = parameters.get(`U_e')
````

Suppose that we use the $`\tanh()`$  activation function to compute the state vectors of encoder and decoder $`(h_t, s_t)`$, respectively.

Do forward propagation  with the initialized parameters. What is the total loss value $`\mathscr{L}(\theta)`$?

Assume the character `` n " is encoded as

```math
n=\begin{bmatrix}0 \\ 0 \\ 0 \\ 0 \\ 1 \end{bmatrix}
```

(Helper: the sum of elements in $`s_5=-1.04)`$

**Expected answer / accepted response:**

- 17.1,17.6

**Your submitted answer:** 17.4857

## Question 2 (mcq)

Initialize the decoder with, $`s_0=h_5`$. Run the decoder in Auto-regressive mode. The source sequence is translated into which of the following sequences?

- **0.** rnnrn
- **1.** leenl
- **2.** rnlnn  (**CORRECT**; **YOUR SELECTION**)
- **3.** learn

## Question 3 (short_answer)

Train the model for 20 epochs. What is the total loss value now?

(Helper: the sum of elements in $`s_5=-4.84)`$

**Expected answer / accepted response:**

- 0.04,0.06

**Your submitted answer:** 0.0479

## Question 4 (mcq)

With the updated parameters, compute $`h_5`$ of encoder and initialize the decoder with $`s_0=h_5`$. Run the decoder(with the updated parameters) in Auto-regressive mode. The source sequence is translated into which of the following sequences?

- **0.** rnnrn
- **1.** leenl
- **2.** rnlnn
- **3.** learn  (**CORRECT**; **YOUR SELECTION**)

## Question 5 (short_answer)

Shuffle the characters in the source sequence and repeat Q4. What do you observe?

**Expected answer / accepted response:**

- h

**Your submitted answer:** learn

## Question 6 (mcq)

Suppose that we use attention mechanism in the encoder and decoder model by computing the context vector as follows,

$`c_{t} = \sum \limits_{j=1}^{T}\alpha_{jt}h_j`$

what is the length of $`T`$?

- **0.** 5  (**CORRECT**; **YOUR SELECTION**)
- **1.** 4
- **2.** 10
- **3.** 8

---

# Week 12 Practice Assignment 12

Recorded score: **78** | Submitted: **Yes**

## Question 1 (mcq)

In the Transformer architecture, which of the following statements are true about the self-attention mechanism and its role within the encoder?

Select all that apply:

- **0.** The self-attention mechanism allows each position in the input sequence to attend to all positions, thus capturing dependencies regardless of their distance in the sequence.  (**CORRECT**; **YOUR SELECTION**)
- **1.** In multi-head self-attention, each head learns different aspects of the input data by using distinct sets of learned weight matrices for queries, keys, and values.  (**CORRECT**; **YOUR SELECTION**)
- **2.** The self-attention mechanism can only capture local dependencies due to its fixed receptive field, making it less suitable for tasks requiring long-range context understanding.

## Question 2 (mcq)

In the Transformer decoder, which of the following statements about the decoder's masked multi-head self-attention and encoder-decoder attention mechanisms are true?

Select all that apply:

- **0.** The masked multi-head self-attention mechanism in the decoder ensures that the prediction for a particular position can depend only on known outputs for preceding positions in the sequence.  (**CORRECT**; **YOUR SELECTION**)
- **1.** The encoder-decoder attention mechanism allows the decoder to focus on relevant parts of the input sequence by computing attention scores between the decoder's query vectors and the encoder's output key vectors.  (**CORRECT**; **YOUR SELECTION**)
- **2.** During training, the masked multi-head self-attention mechanism in the decoder is used to prevent the decoder from seeing future tokens by applying a mask that sets attention scores to zero for all future positions.  (**CORRECT**)
- **3.** The output of the encoder-decoder attention mechanism is passed directly to the final softmax layer without any further processing.

## Question 3 (short_answer)

Calculate the number of parameters in a single Transformer encoder layer given the following:

Input dimension: 64

Number of heads in multi-head attention: 4

Dimension of each head: 16

Dimension of feed-forward network: 120

Assume the weight matrices for the linear transformations in multi-head attention and the feed-forward network are the primary contributors to the parameter count.

**Expected answer / accepted response:**

- 27648

**Your submitted answer:** 31744

## Question 4 (short_answer)

**Shared question context**

**Common data for questions 4 to 6:**

Given an input sequence of length 4 with the following token embeddings:

```math
x= \begin{bmatrix}0.1 & 0.3 &0.5 & 0.2\\0.4 & 0.1 & 0.6 & 0.8 \\0.7 & 0.2 & 0.9 & 0.1 \\ 0.5 & 0.4 & 0.2 & 0.6\end{bmatrix}
```

and the following weight matrices for queries $`(W_Q)`$, keys $`(W_K)`$, and values $`(W_V)`$:

```math
W_Q = 
\begin{bmatrix}
0.2 & 0.3 \\
0.4 & 0.1 \\
0.1 & 0.5 \\
0.6 & 0.2 \\
\end{bmatrix}
```

```math
W_K = 
\begin{bmatrix}
0.3 & 0.1 \\
0.2 & 0.4 \\
0.5 & 0.3 \\
0.1 & 0.6 \\
\end{bmatrix}
```

```math
W_V = 
\begin{bmatrix}
0.4 & 0.2 \\
0.3 & 0.7 \\
0.5 & 0.1 \\
0.2 & 0.4 \\
\end{bmatrix}
```

** Note:** Write a python code to solve these questions

Calculate the Query $`(Q)`$ matrix using the input embeddings $`\chi`$ and the weight matrix $`W_{Q}`$. Enter the sum of elements of $`Q`$.

**Expected answer / accepted response:**

- 3.98, 4.12

**Your submitted answer:** 4.03

## Question 5 (short_answer)

Compute the attention weights for the first query vector. Enter the maximum entry in the attention weights.

**Expected answer / accepted response:**

- 0.2, 0.3

**Your submitted answer:** 0.2624

## Question 6 (short_answer)

Calculate the context vector for the first query vector. Enter the maximum entry of the context vector.

**Expected answer / accepted response:**

- 0.5, 0.7

**Your submitted answer:** 0.6101

---

# Week 12 - Graded Assignment 12

Recorded score: **100** | Submitted: **Yes**

## Question 1 (short_answer)

Consider a small sequence of three words: ``The cat sat''.

Assume we have the following word embeddings for the words:

`The': 
```math
\begin{bmatrix}
1 \\
0
\end{bmatrix}
```

`cat':

```math
\begin{bmatrix}
0\\ 1
\end{bmatrix}
```

`sat':

```math
\begin{bmatrix}
1\\ 1
\end{bmatrix}
```

Also, assume we have the following transformation matrices:

- Query matrix ($`W_{q}`$ ):

$`W_{q}`$  =
```math
\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
```

- Key matrix ($`W_{k}`$ ):

$`W_{k}`$  = 
```math
\begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}
```

- Value matrix ($`W_{v}`$ ):

$`W_{v}`$  = 
```math
\begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}
```

1.Create the Query ($`Q`$), Key ($`K`$), and Value ($`V`$) Matrices (containing vectors $`q, k, v`$ for each input word)

**Note:** If $`X`$ is a matrix containing input vectors as columns, the $`W_QX`$ will give a matrix $`Q`$ containing $`q`$ vector as column for each input word. Similarly for $`K`$ and $`V`$.

What is the sum of values in the value vector of the third word?

**Expected answer / accepted response:**

- 3

**Your submitted answer:** 3

## Question 2 (short_answer)

**Compute the Attention Scores.**

Calculate the attention scores (unnormalized) using the dot product of queries and keys (In vector form, we will compute $`Q^TK`$)

How many values will this matrix contain?

**Expected answer / accepted response:**

- 9

**Your submitted answer:** 9

## Question 3 (short_answer)

**Apply the Softmax Function to get the attention weights.**

**Note 1:** The softmax will be applied row-wise on the matrix $`Q^TK`$ and the results will be kept row-wise in a matrix, say $`A`$ called attention weights matrix.

**Note 2:** Here, we could have divided by $`\dfrac{1}{\sqrt{d_k}} = \dfrac{1}{\sqrt{2}}`$ before applying Softmax, but for simplicity, we will skip that.

What is the value of the attention weight coming from the second word for the first word, i.e., $`\alpha_{12}`$?

**Expected answer / accepted response:**

- 0.3 , 0.45

**Your submitted answer:** 0.42

## Question 4 (short_answer)

**Compute the Output, i.e, $`z`$ vectors (one vector for each input word by computing $`VA`$ where $`V`$ is the values matrix and $`A`$ is the attention weights matrix.**

What is the sum of values in the output vector for first works, i.e. $`z_1`$?

**Note:** $`AV^T`$ will give the results in the form of row vectors. As out input matrix X was a matrix containing input vectors as columns, we want to stick with the same for the outputs as well.

**Expected answer / accepted response:**

- 2,3

**Your submitted answer:** 2
