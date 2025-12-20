# Contents
1.Principal Component Analysis (numpy, scipy, and matplotlib)
2. N-gram character-level language models for text generation and analysis
3. Concepts in both computer vision and natural language processing

Two complementary machine learning systems: 
(1) a facial analysis program using PCA for computer vision, and 
(2) an N-gram character-level language model for natural language processing. 

SciPy version >= 1.5.0 

## Dataset

CelebFaces Attributes (CelebA) dataset. 

The original full-resolution dataset
contains 202, 599 sample images of 10, 177 celebrities, each of size 218 × 178. This dataset also contains 40
attribute annotations for computer vision tasks, which we will not use in this. To avoid extremely large
computations on our CPU, we will use a small subset of CelebA and compress our images from 218 × 178 to
60 × 50 . We use n to refer to the number of images (n = 100) and d to refer to the number of features (in
this case, pixels) for each sample image (d = 60 × 50 = 3000). Note, we’ll use xi to refer to the ith sample
image which is a d-dimensional feature vector.
Note: The setup here is different from the example in the PCA lecture. In the lecture, we have a single
large image divided into multiple patches, treating each patch as a data point xi. Here we have multiple
(n = 100) small images, each of which is treated as a data point xi.
The dataset is saved in the celeba_60x50.npy file, which you will find in the hw3.zip file on Canvas.
We also provide a full-resolution version of this dataset in celeba_218x78x3.npy, which you will use for
visualization. The .npy file format is used to store numpy arrays. We will test your code only using this
provided dataset.

### Part A: Principal Component Analysis
1. load_and_center_dataset(filename): load the dataset from the provided .npy file, center it around
the origin, and return it as a numpy array of floats.
2. get_covariance(dataset): calculate and return the covariance matrix of the dataset as a numpy
matrix (d × d array).
3. get_eig(S, k): perform eigendecomposition on the covariance matrix S and return a diagonal matrix
(numpy array) with the largest k eigenvalues on the diagonal in descending order, and a matrix (numpy
array) with the corresponding eigenvectors as columns.
4. get_eig_prop(S, prop): similar to get_eig, but instead of returning the first k, return all eigenval-
ues and corresponding eigenvectors in a similar format that explain more than a prop proproportion
of the variance (specifically, please make sure the eigenvalues are returned in descending order).
5. project_and_reconstruct_image(image, U): project each d × 1 image into your m-dimensional sub-
space (spanned by m vectors of size d × 1) and return the new representation as a d × 1 numpy
array.
6. display_image(im_orig_fullres, im_orig, im_reconstructed): use matplotlib to display a vi-
sual representation of the original (full-res) image, original (low-res + grayscale) image and the recon-
structed (low-res + grayscale) image side-by-side.

### Load and Center the Dataset 
Use the the numpy function load() to load npy dataset files in Python.
x = np.load(filename)
This should give you an n × d dataset, represented as an n-by-d matrix/array x (recall that n = 100 is the
number of images in the dataset and d = 3000 is the number of dimensions of each image). In other words,
each row of x represents an image feature vector x⊤
i (as a row vector).
Your next step is to center this dataset around the origin. Recall the purpose of this step from lecture
— it is a technical condition that makes it easier to perform PCA, but it does not lose any important
information.
To center the dataset is simply to subtract the mean μx from each data point xi (image, in our case),
i.e., xcent
i = xi − ux, where
μx = 1
n
nX
i=1
xi.

Take advantage of the fact that x (as defined above) is a numpy array and, as such, has this
convenient behavior:
x = np.array([[1,2,5],[3,4,7]])
>>> np.mean(x, axis=0)
array([2., 3., 6.])
>>> x - np.mean(x, axis=0)
array([[-1., -1., -1.],
[ 1., 1., 1.]])
2

Observe that the shape of the array after centering is the same as the original array. After you’ve
implemented this function, it should work like this:
>>> x = load_and_center_dataset('celeba_60x50.npy')
>>> len(x)
100
>>> len(x[0])
3000
>>> np.average(x)
4.608106488982836e-16

(Its center isn’t exactly zero, but taking into account precision errors over 100 arrays of 3000 floats, it’s
what we call “close enough.”)
Hint: think about the difference between np.mean() and np.average(). What are each of these measur-
ing in the example above? Try visualizing happens to two points in 2D space when you run these operations.
Note: From now on, we will use xi to refer to xcent
i .

#### Find the Covariance Matrix 
One of the interpretations of PCA is that it is the eigendecomposition of the sample
covariance matrix. We will rely on this interpretation in this assignment, with all of the information you
need below.
The covariance matrix is defined as
S = 1
n − 1
nX
i=1
xix⊤
i .

Note that xi is one of the n images in the (centered) dataset and is considered to be a column vector of size
d × 1. Therefore, S is a d-by-d matrix ; in mathematical notation, we say S ∈ Rd×d.
To calculate S, you’ll need a couple of tools from numpy again:
>>> x = np.array([[1,2,5],[3,4,7]])
>>> np.transpose(x)
array([[1, 3],
[2, 4],
[5, 7]])
>>> np.dot(x, np.transpose(x))
array([[30, 46],
[46, 74]])
>>> np.dot(np.transpose(x), x)
array([[10, 14, 26],
[14, 20, 38],
[26, 38, 74]])

The result of this function for our sample dataset should be a d × d (that is, 3000 × 3000) matrix.

### Get the m Largest Eigenvalues and their Eigenvectors
Eigenvalues and eigenvectors are useful objects that characterize matrices.
Better yet, PCA can be performed by doing an eigendecomposition and taking the eigenvectors corresponding
to the largest eigenvalues.
scipy.linalg.eigh from the scipy library is very helpful when writing this function. The
optional parameter called subset_by_index might be of particular use.

### Return the largest m eigenvalues of S as a m-by-m diagonal matrix Λ, in descending order, and the
corresponding normalized eigenvectors as columns in a d-by-m matrix U . That is,
Λ =





λ1
λ2
. . .
λm





and the j-th column of U is uj , where λj is the j-th largest eigenvalue of S and uj ∈ Rd×1 is the corresponding
eigenvector. In other words, Λ has orthonormal columns, i.e. each pair of column vectors are both
orthogonal (‘perpendicular‘ to each other in the latent space, i.e. their dot product is zero) and are normalized
tp Euclidean norm equal to 1. You can verify this in code with np.linalg.norm().
To return more than one thing from a function in Python, you can do this:
def multi_return ():
return " a string " , 5
my_string , my_int = multi_return ()
Make sure to return the diagonal matrix of eigenvalues first, then the eigenvectors in corresponding
columns. You may have to rearrange the output of eigh() to get the eigenvalues in decreasing order and
make sure to keep the eigenvectors in the corresponding columns after that rearrangement.
>>> S = get_covariance(x)
>>> Lambda, U = get_eig(S, 3)
>>> print(Lambda)
[[4635329.67030613 0. 0. ]
[ 0. 1536838.7681917 0. ]
[ 0. 0. 1014416.34892849]]

#### Get all Eigenvalues/Eigenvectors that Explain More than a Certain pro-
portion of the Variance 
Instead of pre-determining m, the number of top eigenvalues/eigenvectors, one may want to choose m in a
way that includes all the “important” eigenvectors. We do this as follows. Recall that λi is the ith eigenvalue
of the covariance matrix S. Then the following quantity,
λi
Pd
j=1 λj
,
represents the proportion of variance in the dataset explained by the ith eigenvector. The larger this quantity
is, the more important the ith eigenvalue/eigenvector are in capturing the information in the original dataset.
For a given number 0 ≤ p ≤ 1, we want to use all the eigenvalues/eigenvectors that explain more than
a proportion p of the variance. Return the eigenvalues as a diagonal matrix, in descending order, and the
corresponding eigenvectors as columns in a matrix. Hint: subset_by_index was useful for the previous
function, so perhaps something similar could come in handy here. Hint: what is the trace of a matrix?

Again, make sure to return the diagonal matrix of eigenvalues first, then the eigenvectors in corresponding
columns. You may have to rearrange the output of eigh() to get the eigenvalues in decreasing order and
make sure to keep the eigenvectors in the corresponding columns after that rearrangement.
Below is an example with p = 0.07.
>>> Lambda, U = get_eig_prop(S, 0.07)
>>> print(Lambda)
[[4635329.67030613 0. 0. ]
4
[ 0. 1536838.7681917 0. ]
[ 0. 0. 1014416.34892849]]
>>> print(U)
[[-0.03341778 -0.01905075 0.00551891]
[-0.03239126 -0.02007646 0.00331054]
[-0.03307422 -0.0179472 0.0053395 ]
...
[-0.00877291 0.03295192 0.00428658]
[-0.00931975 0.02893783 0.00485262]
[-0.0114543 0.02474475 0.00317719]]

## Mathematical exploration of PCA.
If we have n data points x1, x2, ..., xn, where each xi is a d-dimensional column vector (Notation: xi is
d × 1 or xi ∈ Rd×1). In this section, we will differentiate
1. The PCA Projection of each data point, αi ∈ Rm×1
2. The PCA Reconstruction of each data point, xpca
i ∈ Rd×1
Figure 1: A visualization of PCA [1] with the blue dots representing some data points x1, . . . , xn∈ R2. The
black line is the axis along the first principal component u1, which minimizes the sum of squared projection
errors. The second plot shows the value of the PCA projection as red dots, i.e., α1, . . . , αn∈ R1, where we
have reduced the dimensionality of our data from 2 to 1. Finally the last plot shows the reconstructed data
points xpca
1 , . . . , xpca
n ∈ R2 in black dots, with visible reconstruction error when compared to the original
data in the first plot.

PCA Projection
Recall that the covariance matrix of our data is
S = 1
n − 1
nX
i=1
xix⊤
i ∈ Rd×d
Recall that our goal is to minimize projection error (sums of squared distances) while reducing the data
dimensionality d. To do so, we project each data point xi ∈ Rd×1 on to the linear subspace spanned by the
top-m eigenvectors of S. Explicitly, the PCA Projection (also called "score") of xi is given by
αi = U ⊤xi,
5
where U ∈ Rd×m is the matrix whose columns are the top eigenvectors u1, . . . , um, as defined earlier. As a
sanity test, you can verify that αi is a m × 1 column vector, whose j-th element is αij = u⊤
j xi.
To summarize PCA Projection, the original data point xi ∈ Rd×1 has been projected to αi ∈ Rm×1, and
this projection is determined by the top-m eigenvectors of S contained in U .
5.5.2 PCA Reconstruction
How can we (approximately) reconstruct our data in our original d-dimensional feature space, i.e., compute
xpca
i ∈ Rd×1 from our PCA projection αi? We can use the eigenvectors U again and compute
xpca
i = U αi = U U ⊤xi =
mX
j=1
uj u⊤
j xi =
mX
j=1
αij uj .
It is an exercise in linear algebra to prove that the three right-hand-side terms above are equal. (You do
not need to prove this in this assignment, but feel free to use any of these equivalent expressions in your
implementation.)
Figure 1 illustrates the PCA projection and reconstruction when we reduce the dimension from d = 2 to
m = 1.
Hint: if we had not reduced the number of eigenvectors during PCA projection, i.e. maintained m = d,
then from linear algebra we know that we would have U U ⊤ = I (the identity matrix) and hence xpca
i =
U U ⊤xi = Ixi = xi, in which case we would perfectly reconstruct our original data. You may use this fact
while debugging your code.

Project the Images

Given an image in the dataset and the eigenvectors from get_eig() or get_eig_prop(), compute the PCA
representation of the image.
Recall that uj is the jth column of U . Every uj is an eigenvector of S with size d × 1. If U has m
eigenvectors, the image xi is projected into an m dimensional subspace. The PCA projection represents
images as a weighted sum of the eigenvectors. This projection only needs to store the weight for each
eigenvector (m-dimensions) instead of the entire image (d-dimensions). The projection αi ∈ Rm is computed
such that αij = uT
j xi.
From each αi we can compute the reconstruction xpca
i = Pm
j=1 αij uj . Notice that each eigenvector uj
is multiplied by its corresponding weight αij . The reconstructed image, xpca
i , will not necessarily equal the
original image because of the information lost projecting xi to a smaller subspace. This information loss will
increase as less eigenvectors are used. Implement project_and_reconstruct_image() to compute xpca
i for
an input image.

Visualize 
Follow these steps to visualize your images using matplotlib. Pay careful attention to formatting and
instructions, as this will matter for grading:
1. Reshape the images to be 60 × 50 (before this, they were being thought of as 3000 dimensional vectors
in R3000).
2. Create a figure with one row of three subplots with fig, ax1, ax2 and ax3 objects. ax1 should represent
the original full resolution image, ax2 should represent the original low-resolution image on which we
run PCA, and ax2 should represent the reconstructed image from PCA. Use figsize=(9,3) while
initializing the figure (see starter code).
3. Title the first (leftmost) subplot as “Original High Res”, the second (middle) subplot as “Original” and
the last (rightmost) subplot as “Reconstructed”.
4. Use plt.imshow() with the optional argument aspect='equal' to display the images on the correct
axes. Pay careful attention to the format in which imshow() expects you to pass data.
6
Figure 2: A visualization of the original high-resolution image, the compressed grayscale version of the
original image on which we run PCA, and the reconstructed image after PCA projection with m = 50.
5. Create a colorbar for ax2 and ax3 placed on the right (see sample plot in Figure 2 for a visualization.
Your plot should match this).
6. Return the fig, ax1, ax2 and ax3 objects used in step 2 from display_image().
7. Testing: Render your plots. Note that if the resulting figure needs rotation, you can transpose
the matrix to render it properly. IMPORTANT: Do NOT include plt.show() in your
display_image() function implementation - it will cause issues with the autograder. For
testing purposes, call plt.show() separately after calling display_image(), as shown in the example
snippet below.
Below is a simple snippet of code for you to test your functions. Do not include it in your submission!
>>> X = load_and_center_dataset('celeba_60x50.npy')
>>> S = get_covariance(X)
>>> Lambda, U = get_eig(S, 50)
>>> celeb_idx = 34 # try out different indices to choose your favorite celebrity!
>>> x = X[celeb_idx]
>>> x_fullres = np.load('celeba_218x178x3.npy')[celeb_idx]
>>> reconstructed = project_and_reconstruct_image(x, U)
>>> fig, ax1, ax2, ax3 = display_image(x_fullres, x, reconstructed)
>>> plt.show() # Call this separately for testing, NOT in your function



Part B: N-gram Language Models
A character-level N-gram language model that can learn patterns in text
and generate new text based on those patterns. N-gram models are fundamental building blocks in natural
language processing and provide insight into how language can be modeled probabilistically.
5.8.1 Background: N-gram Language Models
An N-gram language model predicts the next character in a sequence based on the previous n − 1 characters.
For example, a trigram model (n = 3) uses the previous 2 characters to predict the next character.
Given a text corpus, the model learns:
• Vocabulary: The set of all unique characters seen during training
• Context counts: How often each character follows specific contexts
7
• Conditional probabilities: P (char|context) for text generation
P (char|context) = count(context, char)
P
c∈V count(context, c)
where V is the vocabulary.

Implement the following functions and class methods in hw3.py:
NGramCharLM Class Methods
1. fit(text): Train the N-gram model on the given text string. Build the vocabulary from
all characters in the text and count N-gram occurrences. For each position i in the text, extract the
context (at most n − 1 characters before position i) and the target character. Update the counts
dictionary accordingly. Set self.trained = True and return self for method chaining.
Hint: The vocabulary should be stored as a set containing all unique characters from the training
text. The counts should be a nested dictionary with type dict[str, dict[str, int]], where the
outer key is the context string, the inner key is the character, and the value is the count of how many
times that character follows that context. For example, counts["th"]["e"] = 2 means the character
"e" appears 2 times after the context "th".
2. _probs_for_context(context): Calculate the probability distribution over next char-
acters for a given context string. Extract the relevant context (last n − 1 characters), look up counts
for this context, and return normalized probabilities for all characters in the vocabulary.
Hint: The method should return a dictionary of type dict[str, float] mapping each character in
the vocabulary to its probability. For seen contexts, calculate probabilities by dividing each character’s
count by the total count for that context. The returned dictionary must include all characters from
the vocabulary, assigning probability 0 to characters that never follow the given context.
Note: For this assignment, you do not need to handle unseen contexts.
Text Generation For your exploration and enjoyment, we have implemented a text generation function
that allows you to experiment with your trained models. This function is available as the generate method
in the class. Note that implementing this function is not part of your assignment - it is provided for you
to test and play with your models.
Once you have successfully implemented the required methods (fit and _probs_for_context), you can
use this generation function to create interesting text samples. Try experimenting with different training
texts, model parameters (different n values), and generation settings to see what kinds of creative outputs
your model can produce!

3. Example Usage
>>> # Simple example with "banana"
>>> model = NGramCharLM(n=3)
>>> model.fit("banana")
>>> print(model.counts)
{'': {'b': 1}, 'b': {'a': 1}, 'ba': {'n': 1}, 'an': {'a': 2}, 'na': {'n': 1}}
>>>
>>> # Train a trigram model
>>> model = NGramCharLM(n=3)
>>> model.fit("the quick brown fox jumps over the lazy dog")
>>>
>>> # Calculate probabilities
8
>>> prob = model.prob("the")
>>> logprob = model.logprob("the")
>>>
>>> # Generate text
>>> generated = model.generate(10, "the")
>>> print(generated)
the lazy dog
>>> generated = model.generate(10, "fox")
>>> print(generated)
fox jumps ove

Test the N-gram implementation with simple examples:
>>> # Simple test
>>> model = NGramCharLM(n=2)
>>> model.fit("abcabc")
>>> print(model.vocab) # Should show {'a', 'b', 'c'}
>>> print(model.prob("ab")) # Should be > 0
>>>
>>> # Test with sample text file
>>> with open('sample_text.txt', 'r') as f:
>>> text = f.read()
>>> model = NGramCharLM(n=4)
>>> model.fit(text)
>>> generated = model.generate(50, seed="the")

Note: A sample text file sample_text.txt is provided for testing your implementation.
Testing Tool: We have provided a comprehensive test script test_ngram.py that you can use to ver-
ify your N-gram implementation. It’s an interesting example of a simple ngram LM, with training on
Shakespeare. Simply run python test_ngram.py in the same directory as your hw3.py file to check your
implementation.


• Test your N-gram implementation with the provided sample_text.txt file and the test_ngram.py
script to verify correctness before submission.

## References
[1] amoeba. Making sense of principal component analysis, eigenvectors & eigenvalues. Cross Validated. url:
https://stats.stackexchange.com/q/140579 (version: 2022-08-31).
[2] Ziwei Liu, Ping Luo, Xiaogang Wang, and Xiaoou Tang. Deep learning face attributes in the wild. In
Proceedings of International Conference on Computer Vision (ICCV), December 2015.