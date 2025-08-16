#!/usr/bin/env python3
"""
Standalone Large Scale Performance Test: SIBS vs Binary Search
Everything in one file - no imports needed!
Tests on arrays from 1K to 10M elements with iteration counting and timing.
"""

import random
import time
import statistics
import math
from typing import List, Tuple, Optional


# ============================================================================
# SIBS IMPLEMENTATION
# ============================================================================

class BiasBandit:
    """Multi-armed bandit for learning optimal pivot biases."""
    
    def __init__(self, arms=(0.5, 0.6, 0.7, 0.8), seed=None, mode="ucb1"):
        self.arms = list(arms)
        self.n = [0] * len(self.arms)  # counts per arm
        self.r = [0.0] * len(self.arms)  # cumulative rewards per arm
        self.t = 0  # total pulls
        self.mode = mode
        self.rand = random.Random(seed)

    def pick(self) -> Tuple[int, float]:
        """Select an arm (bias) using UCB1 or softmax strategy."""
        self.t += 1
        
        # Ensure each arm is tried at least once
        for i, count in enumerate(self.n):
            if count == 0:
                return i, self.arms[i]
        
        if self.mode == "ucb1":
            # UCB1: balance exploitation and exploration
            ucb_values = []
            for i in range(len(self.arms)):
                avg_reward = self.r[i] / self.n[i]
                exploration = (2.0 * math.log(self.t) / self.n[i]) ** 0.5
                ucb_values.append(avg_reward + exploration)
            
            best_idx = max(range(len(self.arms)), key=lambda k: ucb_values[k])
            return best_idx, self.arms[best_idx]
        
        # Softmax fallback
        tau = 0.2
        avg_rewards = [self.r[i] / self.n[i] for i in range(len(self.arms))]
        exp_values = [math.exp(reward / tau) for reward in avg_rewards]
        total = sum(exp_values)
        probabilities = [exp_val / total for exp_val in exp_values]
        
        # Sample from the probability distribution
        rand_val = self.rand.random()
        cumulative = 0.0
        for i, prob in enumerate(probabilities):
            cumulative += prob
            if rand_val <= cumulative:
                return i, self.arms[i]
        
        return len(self.arms) - 1, self.arms[-1]

    def reward(self, arm_idx: int, value: float):
        """Update reward for the selected arm."""
        self.n[arm_idx] += 1
        # Clip reward to [0, 4] to prevent outliers from dominating
        clipped_value = max(0.0, min(4.0, value))
        self.r[arm_idx] += clipped_value


def sibs_search(arr: List[float], x: float, seed: Optional[int] = None) -> int:
    """
    Stochastic Interpolated Biased Search - faster than binary search on many distributions.
    
    Args:
        arr: Sorted ascending numeric array
        x: Value to search for
        seed: Random seed for reproducible results
    
    Returns:
        Index of x in arr, or -1 if not found
    """
    if not arr:
        return -1
    
    lo, hi = 0, len(arr) - 1
    
    # Quick bounds check
    if x < arr[lo] or x > arr[hi]:
        return -1
    
    # Initialize bandit and RNG
    bandit = BiasBandit(seed=seed, mode="ucb1")
    rand = random.Random(seed)
    prev_len = hi - lo + 1
    
    while lo <= hi:
        # Switch to branchless binary for small intervals
        if hi - lo < 64:
            while lo <= hi:
                m = (lo + hi) >> 1
                v = arr[m]
                if v < x:
                    lo = m + 1
                elif v > x:
                    hi = m - 1
                else:
                    return m
            return -1
        
        # Compute interpolation guess
        den = arr[hi] - arr[lo]
        if den != 0:
            # Interpolation search estimate
            ratio = (x - arr[lo]) / den
            mid_interp = lo + int(ratio * (hi - lo))
        else:
            # Fallback to center if all values in range are equal
            mid_interp = (lo + hi) >> 1
        
        # Get bias from bandit
        arm_idx, bias = bandit.pick()
        
        # Random alpha in [0.7, 0.9] - how much to trust interpolation
        alpha = 0.7 + 0.2 * rand.random()
        
        # Combine biased split with interpolation
        center_biased = lo + bias * (hi - lo)
        m_raw = int(round((1 - alpha) * center_biased + alpha * mid_interp))
        
        # Clamp to avoid getting too close to boundaries
        delta = min(4, (hi - lo) // 64)
        m = max(lo + delta, min(hi - delta, m_raw))
        
        # Make the comparison
        v = arr[m]
        if v == x:
            return m
        elif v < x:
            lo = m + 1
        else:
            hi = m - 1
        
        new_len = hi - lo + 1
        if new_len <= 0:
            break
        
        # Reward the bandit based on interval shrinkage
        shrink_ratio = prev_len / new_len if new_len > 0 else 4.0
        bandit.reward(arm_idx, shrink_ratio)
        
        # Backoff mechanism: if progress is poor, force binary step
        if new_len > 0.85 * prev_len:
            # Force a pure binary step
            m = (lo + hi) >> 1
            v = arr[m]
            if v == x:
                return m
            if v < x:
                lo = m + 1
            else:
                hi = m - 1
            prev_len = hi - lo + 1
        else:
            prev_len = new_len
    
    return -1


def binary_search(arr: List[float], x: float) -> int:
    """Standard binary search baseline."""
    lo, hi = 0, len(arr) - 1
    
    while lo <= hi:
        m = (lo + hi) >> 1
        v = arr[m]
        if v == x:
            return m
        elif v < x:
            lo = m + 1
        else:
            hi = m - 1
    
    return -1


# ============================================================================
# COUNTING VERSIONS FOR PERFORMANCE TESTING
# ============================================================================

class CountingBinarySearch:
    """Binary search with iteration counting."""
    
    def __init__(self):
        self.iterations = 0
    
    def search(self, arr: List[float], x: float) -> int:
        """Binary search that counts iterations."""
        self.iterations = 0
        lo, hi = 0, len(arr) - 1
        
        while lo <= hi:
            self.iterations += 1
            m = (lo + hi) >> 1
            v = arr[m]
            if v == x:
                return m
            elif v < x:
                lo = m + 1
            else:
                hi = m - 1
        
        return -1


class CountingSIBSSearch:
    """SIBS search with iteration counting."""
    
    def __init__(self, seed=None):
        self.iterations = 0
        self.seed = seed
        
    def search(self, arr: List[float], x: float) -> int:
        """SIBS search that counts iterations."""
        if not arr:
            return -1
        
        self.iterations = 0
        lo, hi = 0, len(arr) - 1
        
        # Quick bounds check
        if x < arr[lo] or x > arr[hi]:
            return -1
        
        # Initialize bandit and RNG
        bandit = BiasBandit(seed=self.seed, mode="ucb1")
        rand = random.Random(self.seed)
        prev_len = hi - lo + 1
        
        while lo <= hi:
            self.iterations += 1
            
            # Switch to binary for small intervals
            if hi - lo < 64:
                while lo <= hi:
                    self.iterations += 1
                    m = (lo + hi) >> 1
                    v = arr[m]
                    if v < x:
                        lo = m + 1
                    elif v > x:
                        hi = m - 1
                    else:
                        return m
                return -1
            
            # Compute interpolation guess
            den = arr[hi] - arr[lo]
            if den != 0:
                ratio = (x - arr[lo]) / den
                mid_interp = lo + int(ratio * (hi - lo))
            else:
                mid_interp = (lo + hi) >> 1
            
            # Get bias from bandit
            arm_idx, bias = bandit.pick()
            
            # Random alpha in [0.7, 0.9]
            alpha = 0.7 + 0.2 * rand.random()
            
            # Combine biased split with interpolation
            center_biased = lo + bias * (hi - lo)
            m_raw = int(round((1 - alpha) * center_biased + alpha * mid_interp))
            
            # Clamp to avoid boundaries
            delta = min(4, (hi - lo) // 64)
            m = max(lo + delta, min(hi - delta, m_raw))
            
            # Make comparison
            v = arr[m]
            if v == x:
                return m
            elif v < x:
                lo = m + 1
            else:
                hi = m - 1
            
            new_len = hi - lo + 1
            if new_len <= 0:
                break
            
            # Reward bandit
            shrink_ratio = prev_len / new_len if new_len > 0 else 4.0
            bandit.reward(arm_idx, shrink_ratio)
            
            # Backoff mechanism
            if new_len > 0.85 * prev_len:
                self.iterations += 1
                m = (lo + hi) >> 1
                v = arr[m]
                if v == x:
                    return m
                if v < x:
                    lo = m + 1
                else:
                    hi = m - 1
                prev_len = hi - lo + 1
            else:
                prev_len = new_len
        
        return -1


# ============================================================================
# DATA GENERATION
# ============================================================================

def generate_test_data(size: int, distribution: str) -> List[float]:
    """Generate test arrays of different distributions."""
    random.seed(42)  # Consistent data generation
    
    if distribution == "uniform":
        # Evenly spaced with small noise
        step = 1000.0 / size
        arr = []
        for i in range(size):
            base = i * step
            noise = random.uniform(-step*0.05, step*0.05)
            arr.append(base + noise)
        return sorted(arr)
    
    elif distribution == "clustered":
        # 70% in first 20% of range, 30% spread out
        cluster_size = int(0.7 * size)
        spread_size = size - cluster_size
        
        cluster_vals = [random.uniform(0, 200) for _ in range(cluster_size)]
        spread_vals = [random.uniform(200, 1000) for _ in range(spread_size)]
        
        return sorted(cluster_vals + spread_vals)
    
    elif distribution == "exponential":
        # Exponentially increasing gaps
        arr = []
        val = 1.0
        for i in range(size):
            arr.append(val)
            gap = 1.0 + i / size  # Increasing gaps
            val += gap
        return arr
    
    elif distribution == "zipf":
        # Zipf-like distribution (many small, few large gaps)
        arr = [0.0]
        for i in range(1, size):
            # Smaller gaps are much more common
            if random.random() < 0.8:
                gap = random.uniform(0.1, 1.0)  # Small gap
            else:
                gap = random.uniform(10.0, 100.0)  # Large gap
            arr.append(arr[-1] + gap)
        return arr
    
    else:  # random
        return sorted([random.uniform(0, 10000) for _ in range(size)])


# ============================================================================
# PERFORMANCE TESTING
# ============================================================================

def run_performance_test(sizes: List[int], distributions: List[str], num_queries: int = 10000):
    """Run comprehensive performance comparison."""
    
    print("🚀 Large Scale Performance Test: SIBS vs Binary Search")
    print("=" * 70)
    print(f"Query count per test: {num_queries:,}")
    print()
    
    # Results storage
    all_results = []
    
    # Header
    print(f"{'Size':<10} {'Distribution':<12} {'SIBS Iter':<10} {'Bin Iter':<10} "
          f"{'SIBS Time':<12} {'Bin Time':<12} {'Iter Ratio':<10} {'Time Ratio':<10}")
    print("-" * 95)
    
    for size in sizes:
        print(f"\n📊 Testing size: {size:,} elements")
        
        for dist in distributions:
            # Generate test data
            print(f"   Generating {dist} distribution...", end=" ", flush=True)
            arr = generate_test_data(size, dist)
            print("✓")
            
            # Generate queries (mix of found and not found)
            queries = []
            # 80% queries for existing elements
            existing_queries = random.sample(arr, min(int(0.8 * num_queries), len(arr)))
            # 20% queries for non-existing elements (gaps)
            gap_queries = []
            for _ in range(int(0.2 * num_queries)):
                # Random value likely not in array
                gap_val = random.uniform(arr[0] - 100, arr[-1] + 100)
                gap_queries.append(gap_val)
            
            queries = existing_queries + gap_queries
            random.shuffle(queries)
            queries = queries[:num_queries]
            
            # Test SIBS
            print(f"   Testing SIBS...", end=" ", flush=True)
            sibs_searcher = CountingSIBSSearch(seed=42)
            sibs_iterations = []
            
            start_time = time.perf_counter()
            for query in queries:
                result = sibs_searcher.search(arr, query)
                sibs_iterations.append(sibs_searcher.iterations)
            sibs_time = time.perf_counter() - start_time
            print("✓")
            
            # Test Binary Search
            print(f"   Testing Binary Search...", end=" ", flush=True)
            binary_searcher = CountingBinarySearch()
            binary_iterations = []
            
            start_time = time.perf_counter()
            for query in queries:
                result = binary_searcher.search(arr, query)
                binary_iterations.append(binary_searcher.iterations)
            binary_time = time.perf_counter() - start_time
            print("✓")
            
            # Calculate statistics
            avg_sibs_iter = statistics.mean(sibs_iterations)
            avg_binary_iter = statistics.mean(binary_iterations)
            iter_ratio = avg_binary_iter / avg_sibs_iter
            time_ratio = binary_time / sibs_time
            
            # Store results
            result = {
                'size': size,
                'distribution': dist,
                'sibs_iterations': avg_sibs_iter,
                'binary_iterations': avg_binary_iter,
                'sibs_time': sibs_time,
                'binary_time': binary_time,
                'iteration_ratio': iter_ratio,
                'time_ratio': time_ratio
            }
            all_results.append(result)
            
            # Print row
            print(f"{size:<10,} {dist:<12} {avg_sibs_iter:<10.1f} {avg_binary_iter:<10.1f} "
                  f"{sibs_time:<12.3f}s {binary_time:<12.3f}s {iter_ratio:<10.2f} {time_ratio:<10.2f}")
    
    # Summary statistics
    print("\n" + "=" * 70)
    print("📈 SUMMARY STATISTICS")
    print("=" * 70)
    
    iteration_ratios = [r['iteration_ratio'] for r in all_results]
    time_ratios = [r['time_ratio'] for r in all_results]
    
    sibs_wins_iter = sum(1 for r in iteration_ratios if r > 1.0)
    sibs_wins_time = sum(1 for r in time_ratios if r > 1.0)
    
    print(f"Total test scenarios: {len(all_results)}")
    print(f"SIBS wins (iterations): {sibs_wins_iter}/{len(all_results)} ({sibs_wins_iter/len(all_results)*100:.1f}%)")
    print(f"SIBS wins (time): {sibs_wins_time}/{len(all_results)} ({sibs_wins_time/len(all_results)*100:.1f}%)")
    print()
    
    print("Iteration Performance:")
    print(f"  Mean speedup: {statistics.mean(iteration_ratios):.2f}×")
    print(f"  Median speedup: {statistics.median(iteration_ratios):.2f}×")
    print(f"  Best speedup: {max(iteration_ratios):.2f}×")
    print(f"  Worst speedup: {min(iteration_ratios):.2f}×")
    print()
    
    print("Time Performance:")
    print(f"  Mean speedup: {statistics.mean(time_ratios):.2f}×")
    print(f"  Median speedup: {statistics.median(time_ratios):.2f}×")
    print(f"  Best speedup: {max(time_ratios):.2f}×")
    print(f"  Worst speedup: {min(time_ratios):.2f}×")
    
    # Best and worst cases
    print("\n🏆 Best Cases for SIBS:")
    best_results = sorted(all_results, key=lambda x: x['time_ratio'], reverse=True)[:3]
    for r in best_results:
        print(f"  {r['size']:,} {r['distribution']}: {r['time_ratio']:.2f}× faster, "
              f"{r['iteration_ratio']:.2f}× fewer iterations")
    
    print("\n⚠️  Worst Cases for SIBS:")
    worst_results = sorted(all_results, key=lambda x: x['time_ratio'])[:3]
    for r in worst_results:
        print(f"  {r['size']:,} {r['distribution']}: {r['time_ratio']:.2f}× speed, "
              f"{r['iteration_ratio']:.2f}× iterations")
    
    return all_results


def quick_demo():
    """Quick demonstration on smaller data."""
    print("\n🔬 Quick Demo: Iteration Counting")
    print("=" * 40)
    
    # Small array for clear visualization
    arr = [i * 3.7 for i in range(100)]  # 100 elements
    target = arr[75]  # Known target
    
    print(f"Array size: {len(arr)}")
    print(f"Searching for: {target:.1f} (at index 75)")
    print()
    
    # SIBS search
    sibs = CountingSIBSSearch(seed=42)
    sibs_result = sibs.search(arr, target)
    
    # Binary search  
    binary = CountingBinarySearch()
    binary_result = binary.search(arr, target)
    
    print(f"SIBS: Found at index {sibs_result}, took {sibs.iterations} iterations")
    print(f"Binary: Found at index {binary_result}, took {binary.iterations} iterations")
    print(f"Improvement: {binary.iterations / sibs.iterations:.1f}× fewer iterations")


# ============================================================================
# MAIN PROGRAM
# ============================================================================

if __name__ == "__main__":
    print("🎯 Large Scale SIBS Performance Test")
    print("Choose test type:")
    print("1. Quick demo (100 elements)")
    print("2. Medium test (1K-100K elements)")
    print("3. Large test (1K-1M elements)")
    print("4. Extreme test (1K-10M elements)")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        quick_demo()
    
    elif choice == "2":
        sizes = [1_000, 10_000, 100_000]
        distributions = ["uniform", "clustered", "exponential"]
        run_performance_test(sizes, distributions, num_queries=5000)
    
    elif choice == "3":
        sizes = [1_000, 10_000, 100_000, 1_000_000]
        distributions = ["uniform", "clustered", "exponential", "zipf"]
        run_performance_test(sizes, distributions, num_queries=10000)
    
    elif choice == "4":
        sizes = [1_000, 10_000, 100_000, 1_000_000, 10_000_000]
        distributions = ["uniform", "clustered", "exponential", "zipf", "random"]
        run_performance_test(sizes, distributions, num_queries=20000)
    
    else:
        print("Running default medium test...")
        sizes = [1_000, 10_000, 100_000]
        distributions = ["uniform", "clustered", "exponential"]
        run_performance_test(sizes, distributions, num_queries=5000)
