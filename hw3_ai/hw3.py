from scipy.linalg import eigh
import numpy as np
import matplotlib.pyplot as plt
import math
import random

def load_and_center_dataset(filename):
    """
    Load dataset from .npy file and center it by subtracting the mean.
    Args:
        filename (str): Path to the .npy file
    Returns:
        numpy.ndarray: Centered dataset (n x d matrix)
    """
    dataset = np.load(filename)
    dataset = dataset - np.mean(dataset, axis=0)
    return dataset

def get_covariance(dataset):
    """
    Calculate the sample covariance matrix of the dataset.
    Args:
        dataset (numpy.ndarray): Centered dataset (n x d matrix)
    Returns:
        numpy.ndarray: Covariance matrix (d x d matrix)
    """
    return np.dot(dataset.T, dataset) / (len(dataset) - 1)

def get_eig(S, k):
    """
    Get the k largest eigenvalues and corresponding eigenvectors.

    Args:
        S (numpy.ndarray): Covariance matrix (d x d)
        k (int): Number of largest eigenvalues/eigenvectors to return

    Returns:
        tuple: (Lambda, U) where Lambda is diagonal matrix of eigenvalues
               and U is matrix of corresponding eigenvectors as columns
    """
    # Use subset_by_index to get the last k eigenvalues (largest ones)
    d = S.shape[0]
    eigenvalues, eigenvectors = eigh(S, subset_by_index=(d-k, d-1))
    
    # Sort eigenvalues and eigenvectors in descending order
    # Get indices that would sort eigenvalues in descending order
    sorted_indices = np.argsort(eigenvalues)[::-1]
    
    # Rearrange eigenvalues and eigenvectors
    sorted_eigenvalues = eigenvalues[sorted_indices]
    sorted_eigenvectors = eigenvectors[:, sorted_indices]
    
    # Create diagonal matrix Lambda with eigenvalues in descending order
    Lambda = np.diag(sorted_eigenvalues)
    
    # U is the matrix of eigenvectors as columns
    U = sorted_eigenvectors
    
    return Lambda, U

def get_eig_prop(S, prop):
    """
    Get eigenvalues and eigenvectors that explain more than prop proportion of variance.

    Args:
        S (numpy.ndarray): Covariance matrix (d x d)
        prop (float): Minimum proportion of variance to explain (0 <= prop <= 1)

    Returns:
        tuple: (Lambda, U) where Lambda is diagonal matrix of eigenvalues
               and U is matrix of corresponding eigenvectors as columns
    """
    eigenvalues, eigenvectors = eigh(S)
    
    # Sort eigenvalues and eigenvectors in descending order
    sorted_indices = np.argsort(eigenvalues)[::-1]
    sorted_eigenvalues = eigenvalues[sorted_indices]
    sorted_eigenvectors = eigenvectors[:, sorted_indices]
    
    # Calculate total variance (trace of covariance matrix)
    total_variance = np.trace(S)
    
    # Calculate individual variance proportion for each eigenvalue
    individual_proportion = sorted_eigenvalues / total_variance
    
    # Find eigenvalues that explain more than prop proportion individually
    condition = individual_proportion > prop
    num_components = np.sum(condition)
    
    # If no eigenvalues meet the condition, use at least 1
    if num_components == 0:
        num_components = 1
    
    # Select the first num_components eigenvalues and eigenvectors
    selected_eigenvalues = sorted_eigenvalues[:num_components]
    selected_eigenvectors = sorted_eigenvectors[:, :num_components]
    
    # Create diagonal matrix Lambda with selected eigenvalues
    Lambda = np.diag(selected_eigenvalues)
    
    # U is the matrix of selected eigenvectors as columns
    U = selected_eigenvectors
    
    return Lambda, U

def project_and_reconstruct_image(image, U):
    """
    Project image to PCA subspace and reconstruct it back to original dimension.

    Args:
        image (numpy.ndarray): Flattened image vector (d x 1)
        U (numpy.ndarray): Matrix of eigenvectors (d x m)

    Returns:
        numpy.ndarray: Reconstructed image as flattened d x 1 vector
    """
    # Ensure image is a column vector
    if image.ndim == 1:
        image = image.reshape(-1, 1)
    
    # Compute PCA weights: αij = uj^T * xi
    # U^T has shape (m x d), image has shape (d x 1)
    # Result: alpha has shape (m x 1)
    alpha = np.dot(U.T, image)
    
    # Reconstruct image as weighted sum of eigenvectors
    # U has shape (d x m), alpha has shape (m x 1)
    # Result: reconstructed has shape (d x 1)
    reconstructed = np.dot(U, alpha)
    
    # Return as flattened vector
    return reconstructed.flatten()

def display_image(im_orig_fullres, im_orig, im_reconstructed):
    """
    Display three images side by side: original high-res, original, and reconstructed.

    Args:
        im_orig_fullres (numpy.ndarray): Original high-resolution image
        im_orig (numpy.ndarray): Original low-resolution image
        im_reconstructed (numpy.ndarray): Reconstructed image from PCA

    Returns:
        tuple: (fig, ax1, ax2, ax3) matplotlib figure and axes objects
    """
    # Handle im_orig_fullres - if it's a flattened vector, reshape it
    if im_orig_fullres.ndim == 1:
        # If it's a flattened vector, we need to determine the shape
        total_pixels = im_orig_fullres.size
        import math
        sqrt_pixels = int(math.sqrt(total_pixels))
        
        # Find the closest factors that divide evenly
        height, width = None, None
        for i in range(sqrt_pixels, 0, -1):
            if total_pixels % i == 0:
                height, width = i, total_pixels // i
                break
        
        # If no perfect factors found, use the closest square-like dimensions
        if height is None:
            height = int(math.sqrt(total_pixels))
            width = total_pixels // height
            # Handle remainder by padding
            if height * width < total_pixels:
                # Pad with zeros to make it work
                padded_size = height * width + (total_pixels - height * width)
                im_orig_fullres = np.pad(im_orig_fullres, (0, padded_size - total_pixels))
                width = padded_size // height
        
        im_orig_fullres_reshaped = im_orig_fullres.reshape(height, width)
    else:
        im_orig_fullres_reshaped = im_orig_fullres
    
    # Reshape images to 60×50 from 3000-dimensional vectors
    im_orig_reshaped = im_orig.reshape(60, 50)
    im_reconstructed_reshaped = im_reconstructed.reshape(60, 50)
    
    # Create figure with three subplots
    fig, (ax1, ax2, ax3) = plt.subplots(figsize=(9, 3), ncols=3)
    
    # Set titles for each subplot
    ax1.set_title("Original High Res")
    ax2.set_title("Original")
    ax3.set_title("Reconstructed")
    
    # Display images using imshow with aspect='equal'
    ax1.imshow(im_orig_fullres_reshaped, aspect='equal')
    im2 = ax2.imshow(im_orig_reshaped, aspect='equal')
    im3 = ax3.imshow(im_reconstructed_reshaped, aspect='equal')
    
    # Add colorbars for ax2 and ax3 on the right
    plt.colorbar(im2, ax=ax2)
    plt.colorbar(im3, ax=ax3)
    
    # Apply tight layout
    fig.tight_layout()

    return fig, ax1, ax2, ax3


# =============================================================================
# N-GRAM LANGUAGE MODEL FUNCTIONS
# =============================================================================

class NGramCharLM:
    """
    N-gram Character Language Model
    
    This class implements an n-gram character-level language model.
    Students should implement the missing methods.
    """
    
    def __init__(self, n=5):
        """
        Initialize the n-gram language model.
        
        Args:
            n (int): The order of the n-gram model (must be >= 1)
        """
        assert n >= 1, "n must be at least 1"
        self.n = n
        self.counts = {}  # dict[str, dict[str, int]] - context -> {char: count}
        self.vocab = set()  # set of all characters seen during training
        self.trained = False
    
    def fit(self, text: str):
        """
        Train the n-gram model on the given text.
        
        Args:
            text (str): Training text
            
        Returns:
            NGramCharLM: self (for method chaining)
        Examples:
        If n=3 and text="banana", then counts should look like:
        {
            ""   : {"b": 1},         # at i=0, ctx="", ch="b"
            "b"  : {"a": 1},         # at i=1, ctx="b", ch="a"
            "ba" : {"n": 1},         # at i=2, ctx="ba", ch="n"
            "an" : {"a": 2},         # at i=3,5, ctx="an", ch="a"
            "na" : {"n": 1}          # at i=4, ctx="na", ch="n"
        }

        If n=2 and text="abab", then counts should look like:
        {
            ""  : {"a": 1},          # at i=0, ctx="", ch="a"
            "a" : {"b": 2},          # at i=1,3, ctx="a", ch="b"
            "b" : {"a": 1}           # at i=2, ctx="b", ch="a"
        }

        Note: Context is always the last (n-1) characters before current position.
          For positions near the beginning, context may be shorter than (n-1).
        """
        self.vocab = set(text)
        
        # For each position i in the text, extract context and target character
        for i in range(len(text)):
            # Extract context (at most n-1 characters before position i)
            context = text[max(0, i - (self.n - 1)):i]
            
            # Get target character at position i
            target_char = text[i]
            
            # Initialize context in counts if it doesn't exist
            if context not in self.counts:
                self.counts[context] = {}
            
            # Initialize character count in context if it doesn't exist
            if target_char not in self.counts[context]:
                self.counts[context][target_char] = 0
            
            # Increment count for this character following this context
            self.counts[context][target_char] += 1

        self.trained = True
        return self
    
    def _probs_for_context(self, context: str):
        """
        Get probability distribution over next characters for a given context.
        
        Args:
            context (str): The context string
            
        Returns:
            dict[str, float]: Dictionary mapping characters to probabilities
        """
        # Extract the relevant context (last n-1 characters)
        relevant_context = context[-(self.n - 1):] if len(context) >= (self.n - 1) else context
        
        # Initialize probability dictionary with all vocabulary characters set to 0
        probs = {char: 0.0 for char in self.vocab}
        
        # Look up counts for this context
        if relevant_context in self.counts:
            context_counts = self.counts[relevant_context]

            total_count = sum(context_counts.values())

            if total_count > 0:
                for char, count in context_counts.items():
                    probs[char] = count / total_count
        
        return probs
    
    def prob(self, s: str) -> float:
        """
        Calculate the probability of a string.
        
        Args:
            s (str): String to calculate probability for
            
        Returns:
            float: Probability of the string
        """
        return math.exp(self.logprob(s))
    
    def logprob(self, s: str) -> float:
        """
        Calculate the log-probability of a string.
        
        Args:
            s (str): String to calculate log-probability for
            
        Returns:
            float: Log-probability of the string
        """
        lp = 0.0
        for i in range(len(s)):
            # Get context for character at position i
            ctx = s[max(0, i - (self.n - 1)):i]
            
            # Get probability of character given context
            p_next = self._probs_for_context(ctx).get(s[i], 0.0)
            
            if p_next <= 0.0:
                return float("-inf")
            
            lp += math.log(p_next)
        
        return lp
    
    def next_char_distribution(self, context: str):
        """
        Get the probability distribution over next characters for given context.
        
        Args:
            context (str): Context string
            
        Returns:
            dict[str, float]: Dictionary mapping characters to probabilities,
                            sorted by probability in descending order
        """
        d = self._probs_for_context(context)
        return dict(sorted(d.items(), key=lambda kv: -kv[1]))

    def generate(self, num_chars: int, seed: str = "") -> str:
        """
        Generate text using the trained model.

        Args:
            num_chars (int): Number of characters to generate
            seed (str): Initial string to start generation

        Returns:
            str: Generated text (seed + num_chars new characters)
        """
        out = list(seed)

        for _ in range(num_chars):
            # Get probability distribution for current context
            dist = self._probs_for_context("".join(out))

            if not dist:
                break

            # Extract characters and probabilities
            chars, probs = zip(*dist.items())

            # Cumulative sampling
            r = random.random()
            s = 0.0
            pick = chars[-1]  # fallback to last character

            for ch, p in zip(chars, probs):
                s += p
                if r <= s:
                    pick = ch
                    break

            out.append(pick)

        return "".join(out)
