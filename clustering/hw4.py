import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram

def load_data(filepath):
    """ Takes in a string with a path to a CSV file and returns the data points as a
    list of dictionaries."""
    with open(filepath, 'r', newline='', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        dataset = []
        for row in reader:
            # Convert OrderedDict to regular dict if necessary
            if hasattr(row, 'copy'):
                dataset.append(dict(row))
            else:
                dataset.append(row)
    return dataset

def calc_features(row):
    """ Takes in one row dictionary from the data loaded from the previous function,
    calculates the corresponding feature vector for that country as specified, and returns it as a NumPy
    array of shape (9,). The dtype of this array should be float64."""
    # Extract the 9 numerical features (excluding 'country')
    feature_names = ['child_mort', 'exports', 'health', 'imports', 'income', 
                     'inflation', 'life_expec', 'total_fer', 'gdpp']
    feature_values = [float(row[name]) for name in feature_names]
    feature_vector = np.array(feature_values, dtype=np.float64)
    return feature_vector

def hac(features, linkage_type="complete"):
    """Performs hierarchical agglomerative clustering using different linkage types (single/complete) on the countries using
    the (x1, . . . , x9) feature representation and returns a NumPy array representing the clustering."""
    n = len(features)
    if n <= 1:
        return np.array([]).reshape(0, 4)
    
    # Convert features to numpy array for easier manipulation
    features_array = np.array(features)
    
    # Step 1: Create distance matrix between all pairs of points
    distance_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(features_array[i] - features_array[j])
            distance_matrix[i, j] = dist
            distance_matrix[j, i] = dist
    
    # Initialize clusters - each point is its own cluster
    clusters = {i: [i] for i in range(n)}  # cluster_id: list of point indices
    cluster_distances = {}  # (cluster1, cluster2): distance
    
    # Initialize cluster distances
    for i in range(n):
        for j in range(i + 1, n):
            cluster_distances[(i, j)] = distance_matrix[i, j]
    
    # Step 2: Create result array
    Z = np.zeros((n - 1, 4))
    
    for iteration in range(n - 1):
        # Find the pair of clusters with minimum distance
        min_distance = float('inf')
        best_pair = None
        
        # Apply tie-breaking rule: find all pairs with minimum distance
        candidates = []
        for (c1, c2), dist in cluster_distances.items():
            if dist < min_distance:
                min_distance = dist
                candidates = [(c1, c2)]
            elif dist == min_distance:
                candidates.append((c1, c2))
        
        # Apply tie-breaking: smallest first index, then smallest second index
        best_pair = min(candidates, key=lambda x: (x[0], x[1]))
        
        c1, c2 = best_pair
        if c1 > c2:
            c1, c2 = c2, c1
        
        # Record the merge
        Z[iteration, 0] = c1
        Z[iteration, 1] = c2
        Z[iteration, 2] = min_distance
        Z[iteration, 3] = len(clusters[c1]) + len(clusters[c2])
        
        # Create new cluster
        new_cluster_id = n + iteration
        new_cluster = clusters[c1] + clusters[c2]
        clusters[new_cluster_id] = new_cluster
        
        # Remove old clusters
        del clusters[c1]
        del clusters[c2]
        
        # Update cluster distances
        # Remove old cluster distances
        keys_to_remove = []
        for key in cluster_distances.keys():
            if c1 in key or c2 in key:
                keys_to_remove.append(key)
        for key in keys_to_remove:
            del cluster_distances[key]
        
        # Add new cluster distances
        for existing_cluster_id in clusters.keys():
            if existing_cluster_id != new_cluster_id and existing_cluster_id < new_cluster_id:
                # Calculate distance between new cluster and existing cluster
                if linkage_type == "complete":
                    # Complete linkage: maximum distance between any two points
                    max_dist = 0
                    for p1 in new_cluster:
                        for p2 in clusters[existing_cluster_id]:
                            max_dist = max(max_dist, distance_matrix[p1, p2])
                else:  # single linkage
                    # Single linkage: minimum distance between any two points
                    min_dist = float('inf')
                    for p1 in new_cluster:
                        for p2 in clusters[existing_cluster_id]:
                            min_dist = min(min_dist, distance_matrix[p1, p2])
                    max_dist = min_dist
                
                cluster_distances[(existing_cluster_id, new_cluster_id)] = max_dist
    
    return Z

def fig_hac(Z, names):
    """Visualizes the hierarchical agglomerative clustering of the countries' feature representation."""
    fig = plt.figure()
    
    # Create dendrogram
    dendrogram(Z, labels=names, leaf_rotation=90)
    
    # Apply tight layout to prevent label cutoff
    plt.tight_layout()
    
    return fig


def normalize_features(features):
    """Takes a list of feature vectors and computes the normalized values.
    The output should be a list of normalized feature vectors in the same format as the input."""
    if not features:
        return []
    
    # Convert list of arrays to 2D numpy array for easier computation
    features_array = np.array(features)  # Shape: (n_samples, 9)
    
    # Calculate mean and standard deviation for each of the 9 features
    mean_values = np.mean(features_array, axis=0)  # Shape: (9,)
    std_values = np.std(features_array, axis=0)    # Shape: (9,)
    
    # Avoid division by zero by setting std to 1 where it's 0
    std_values = np.where(std_values == 0, 1, std_values)
    
    # Apply z-score normalization: x' = (x - μ) / σ
    normalized_array = (features_array - mean_values) / std_values
    
    # Convert back to list of numpy arrays with correct dtype
    normalized_features = []
    for i in range(len(features)):
        normalized_features.append(normalized_array[i].astype(np.float64))
    
    return normalized_features

def main():
    data = load_data("Country-data.csv")
    features = [calc_features(row) for row in data]
    names = [row["country"] for row in data]
    features_normalized = normalize_features(features)
    np.savetxt("output2.txt", features_normalized)
    n = 20
    Z = hac(features[:n], linkage_type="complete")
    fig = fig_hac(Z, names[:n])
    plt.show()
    return 0

if __name__ == "__main__":
    main()