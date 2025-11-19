#2.) Study of Python Basic Libraries such as Statistics, Math, numpy and Scipy.
import statistics
import math
import numpy as np
from scipy import stats
def compute_mode_statistics(numbers):
    try:
        mode = statistics.mode(numbers)
    except statistics.StatisticsError:
        mode = None
    return mode
def compute_mode_scipy(numbers):
    result = stats.mode(numbers, keepdims=True)
    mode = result.mode[0]
    if result.count[0] > 1 :
        return mode
    else:
        return None
def compute_variance_custom(numbers):
    if len(numbers) < 2:
        return None
    else:
        mean = sum(numbers) / len(numbers)
        variance = sum((x - mean) ** 2 for x in numbers) / len(numbers) # population variance
        return variance
def compute_variance_numpy(numbers):
    if len(numbers) < 2:
        return None
    else:
        return np.var(numbers, ddof=0) # population variance
def compute_standard_deviation_custom(numbers):
    variance = compute_variance_custom(numbers)
    if variance is None:
        return None
    else:
        return math.sqrt(variance)
def compute_standard_deviation_numpy(numbers):
    if len(numbers) < 2:
        return None
    else:
        return np.std(numbers, ddof=0) # population standard deviation
def main():

    # Get input from the user
    raw_input = (input("Enter numbers separated by commas (e.g., 1,2,3,4): "))
    
    try:
        # Convert input string to a list of integers or floats
        data = [float(num.strip()) for num in raw_input.split(",") if num.strip() != ""]
    except ValueError:
        print("Invalid input. Please enter only numbers separated by commas.")
        return
# Compute statistics using different libraries
    mode_stats = compute_mode_statistics(data)
    mode_scipy = compute_mode_scipy(data)
    variance_custom = compute_variance_custom(data)
    variance_numpy = compute_variance_numpy(data)
    std_dev_custom = compute_standard_deviation_custom(data)
    std_dev_numpy = compute_standard_deviation_numpy(data)
# Print results with 5 decimal places
    print(f"Data: {data}")
    print(f"Mode (Statistics): {mode_stats}")
    print(f"Mode (Scipy): {mode_scipy}")
    if variance_custom is not None:
        print(f"Variance (Custom): {variance_custom:.5f}")
    else:
        print("Variance (Custom): None")
    if variance_numpy is not None:
        print(f"Variance (Numpy): {variance_numpy:.5f}")
    else:
        print("Variance (Numpy): None")
    if std_dev_custom is not None:
        print(f"Standard Deviation (Custom): {std_dev_custom:.5f}")
    else:
        print("Standard Deviation (Custom): None")
    if std_dev_numpy is not None:
        print(f"Standard Deviation (Numpy): {std_dev_numpy:.5f}")
    else:
        print("Standard Deviation (Numpy): None")
if __name__ == "__main__":
        main()
