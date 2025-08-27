import matplotlib.pyplot as plt
import numpy as np

def plot_silhouette_vs_nmin(n_min, avg_silhouette, percent_noise):
    """
    Plots a scatter plot with:
    - x-axis: n_min
    - y-axis: avg_silhouette
    - point size: scaled based on min/max percent_noise of this specific run
    """
    # Convert to numpy arrays if they aren't already
    n_min = np.array(n_min)
    avg_silhouette = np.array(avg_silhouette)
    percent_noise = np.array(percent_noise)
    
    # Get min and max from THIS specific run
    min_noise = np.min(percent_noise)
    max_noise = np.max(percent_noise)
    range_noise = max_noise - min_noise
    
    # Scale using proportional mapping from this run's range
    if range_noise > 0:
        # Map from [min_noise, max_noise] to [50, 250] proportionally
        normalized = (percent_noise - min_noise) / range_noise  # 0-1 range for this run
        size = 50 + normalized * (250 - 50)  # Linear scaling from 50 to 500
    else:
        # All values are the same, use medium size
        size = np.full_like(percent_noise, 275)  # Medium size
    
    plt.figure(figsize=(8, 6))
    plt.scatter(n_min, avg_silhouette, s=size, alpha=0.7, c='black')
    plt.xlabel('n_min')
    plt.ylabel('Average Silhouette')
    plt.title(f'Silhouette vs n_min (dimensione ∝ % noise: {min_noise:.1f}%-{max_noise:.1f}%)')
    plt.grid(True)
    plt.show()
    plt.close()