import json
import os
import argparse
from src.simulator import SwimmerBody, SwimSimulator
from src.optimizer import SwimOptimizer
from src.visualizer import plot_comparison, generate_report, plot_swimmer_posture, create_animation

def main():
    parser = argparse.ArgumentParser(description="Swim Form Optimization Demo")
    parser.add_argument("--body", type=str, default="src/data/body_template.json", help="Path to body JSON")
    parser.add_argument("--iterations", type=int, default=30, help="Number of BO iterations")
    args = parser.parse_args()

    # 1. Load Body
    abs_body_path = os.path.abspath(args.body) # Ensure path is absolute if relative passed
    if not os.path.exists(abs_body_path):
        # Fallback to absolute workspace path if running from subdir
        abs_body_path = os.path.join(os.getcwd(), args.body)
        
    if not os.path.exists(abs_body_path):
        print(f"Error: Body file {args.body} not found.")
        # Create a default one if missing (scaffold)
        print("Creating default body template...")
        os.makedirs(os.path.dirname(abs_body_path), exist_ok=True)
        default_body = {
          "id": "demo_swimmer_A",
          "height": 1.82,
          "mass": 75,
          "arm_length": 0.78,
          "forearm_length": 0.32,
          "leg_length": 0.95,
          "elbow_pos_fraction": 0.42,
          "shoulder_width": 0.44,
          "torso_length": 0.50
        }
        with open(abs_body_path, 'w') as f:
            json.dump(default_body, f, indent=2)
    
    with open(abs_body_path, 'r') as f:
        body_data = json.load(f)
    
    body = SwimmerBody.from_dict(body_data)
    print(f"Loaded swimmer: {body_data.get('id', 'Unknown')}")

    # 2. Setup Simulator & Optimizer
    sim = SwimSimulator(body)
    optimizer = SwimOptimizer(sim)

    # 3. Run Baseline
    print("\nSimulating baseline stroke...")
    baseline_res = optimizer.generate_baseline()
    print(f"Baseline Score: {baseline_res['score']:.4f}")
    print(f"Baseline Velocity: {baseline_res['metrics']['avg_velocity']:.2f} m/s")

    # 4. Run Optimization
    print(f"\nRunning Optimization ({args.iterations} iterations)...")
    optimized_res = optimizer.optimize(n_calls=args.iterations)
    print(f"Optimized Score: {optimized_res['best_score']:.4f}")
    print(f"Optimized Velocity: {optimized_res['best_metrics']['avg_velocity']:.2f} m/s")

    # 5. Visualize & Report
    print("\nGenerating outputs...")
    plot_comparison(baseline_res, optimized_res, save_path="comparison_plot.png")
    plot_swimmer_posture(baseline_res['params'], optimized_res['best_params'], save_path="posture_comparison.png")
    create_animation(baseline_res, optimized_res, save_path="swimmer_comparison.gif")
    generate_report(baseline_res, optimized_res, save_path="optimization_report.md")
    
    print("\nDone! Check comparison_plot.png, posture_comparison.png, swimmer_comparison.gif, and optimization_report.md")

if __name__ == "__main__":
    main()
