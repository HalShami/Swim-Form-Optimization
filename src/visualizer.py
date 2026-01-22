import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

def create_animation(baseline_res, optimized_res, save_path="swimmer.gif"):
    base_ts = baseline_res["metrics"]["time_series"]
    opt_ts = optimized_res["best_metrics"]["time_series"]
    
    # Check if poses exist
    if "poses" not in base_ts:
        print("No pose data found in simulation results. Cannot animate.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-1.5, 1.5)
    
    # Water surface
    ax.axhline(0, color='blue', linestyle='-', alpha=0.5, lw=2)
    ax.text(0, 0.1, "Water Surface", color='blue', alpha=0.5)

    # Initialize plotting elements
    def init_skeleton(color, label):
        # Body parts: Head-Shoulder, Shoulder-Hip, Shoulder-Elbow-Wrist, Hip-Knee-Ankle
        lines = {
            "torso": ax.plot([], [], 'o-', lw=4, color=color, label=label)[0],
            "arm": ax.plot([], [], 'o-', lw=3, color=color)[0],
            "leg": ax.plot([], [], 'o-', lw=3, color=color)[0],
            "head": ax.plot([], [], 'o', ms=10, color=color)[0]
        }
        return lines

    base_lines = init_skeleton('red', 'Baseline')
    opt_lines = init_skeleton('green', 'Optimized')
    
    ax.legend()
    
    frame_count = len(base_ts["time"])
    
    def update(frame):
        # Handle different lengths if any (should be same if same duration)
        idx_b = min(frame, len(base_ts["time"])-1)
        idx_o = min(frame, len(opt_ts["time"])-1)
        
        base_pose = base_ts["poses"][idx_b]
        opt_pose = opt_ts["poses"][idx_o]
        
        def set_pose_data(lines, pose):
            # Torso: Head -> Shoulder -> Hip
            lines["torso"].set_data(
                [pose["head"][0], pose["shoulder"][0], pose["hip"][0]],
                [pose["head"][1], pose["shoulder"][1], pose["hip"][1]]
            )
            # Arm: Shoulder -> Elbow -> Wrist
            lines["arm"].set_data(
                [pose["shoulder"][0], pose["elbow"][0], pose["wrist"][0]],
                [pose["shoulder"][1], pose["elbow"][1], pose["wrist"][1]]
            )
            # Leg: Hip -> Knee -> Ankle
            lines["leg"].set_data(
                [pose["hip"][0], pose["knee"][0], pose["ankle"][0]],
                [pose["hip"][1], pose["knee"][1], pose["ankle"][1]]
            )
            lines["head"].set_data([pose["head"][0]], [pose["head"][1]])

        set_pose_data(base_lines, base_pose)
        set_pose_data(opt_lines, opt_pose)
        
        # Camera tracking (follow optimized swimmer)
        cx = opt_pose["hip"][0]
        ax.set_xlim(cx - 2.0, cx + 3.0)
        ax.set_title(f"Time: {opt_ts['time'][idx_o]:.2f}s | Dist: {opt_ts['pos_x'][idx_o]:.2f}m")
        
        return list(base_lines.values()) + list(opt_lines.values())

    print("Generating animation frames...")
    ani = animation.FuncAnimation(fig, update, frames=frame_count, interval=50, blit=False)
    
    # Save as GIF
    try:
        ani.save(save_path, writer='pillow', fps=20)
        print(f"Animation saved to {save_path}")
    except Exception as e:
        print(f"Animation save failed: {e}")
        # Try MP4 if GIF fails? Or just print error.
    plt.close()

def plot_comparison(baseline_res, optimized_res, save_path="comparison.png"):
    base_m = baseline_res["metrics"]
    opt_m = optimized_res["best_metrics"]
    
    base_ts = base_m["time_series"]
    opt_ts = opt_m["time_series"]
    
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    
    # Velocity Comparison
    axs[0, 0].plot(base_ts["time"], base_ts["vel_x"], label="Baseline", linestyle="--", color="red")
    axs[0, 0].plot(opt_ts["time"], opt_ts["vel_x"], label="Optimized", color="green")
    axs[0, 0].set_title("Forward Velocity vs Time")
    axs[0, 0].set_xlabel("Time (s)")
    axs[0, 0].set_ylabel("Velocity (m/s)")
    axs[0, 0].legend()
    axs[0, 0].grid(True)

    # Distance Comparison
    axs[0, 1].plot(base_ts["time"], base_ts["pos_x"], label="Baseline", linestyle="--", color="red")
    axs[0, 1].plot(opt_ts["time"], opt_ts["pos_x"], label="Optimized", color="green")
    axs[0, 1].set_title("Forward Displacement vs Time")
    axs[0, 1].set_xlabel("Time (s)")
    axs[0, 1].set_ylabel("Distance (m)")
    axs[0, 1].legend()
    axs[0, 1].grid(True)

    # Power/Effort
    axs[1, 0].plot(base_ts["time"], base_ts["power"], label="Baseline", linestyle="--", color="red")
    axs[1, 0].plot(opt_ts["time"], opt_ts["power"], label="Optimized", color="green")
    axs[1, 0].set_title("Effort (Power Proxy) vs Time")
    axs[1, 0].set_xlabel("Time (s)")
    axs[1, 0].set_ylabel("Arbitrary Units")
    axs[1, 0].legend()
    axs[1, 0].grid(True)
    
    # Bar Chart of Key Metrics
    metrics_names = ["Avg Vel (m/s)", "Dist/Stroke (m)", "EnergyCost"]
    base_vals = [base_m["avg_velocity"], base_m["distance_per_stroke"], base_m["energy_cost"]]
    opt_vals = [opt_m["avg_velocity"], opt_m["distance_per_stroke"], opt_m["energy_cost"]]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    rects1 = axs[1, 1].bar(x - width/2, base_vals, width, label='Baseline', color='red', alpha=0.7)
    rects2 = axs[1, 1].bar(x + width/2, opt_vals, width, label='Optimized', color='green', alpha=0.7)
    
    axs[1, 1].set_ylabel('Scores')
    axs[1, 1].set_title('Metrics Summary')
    axs[1, 1].set_xticks(x)
    axs[1, 1].set_xticklabels(metrics_names)
    axs[1, 1].legend()

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Comparison plot saved to {save_path}")

def plot_swimmer_posture(baseline_params, optimized_params, save_path="posture_comparison.png"):
    """
    Visualize the arm posture for "Catch" phase based on params.
    """
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    
    # Simplified 2D side view arm
    # Shoulder at (0,0)
    # Upper arm len = 1, Forearm len = 1 (normalized for viz)
    
    def get_arm_points(elbow_angle_deg, pitch_deg, color, label, ax_idx):
        # Shoulder
        sx, sy = 0, 0
        
        # Elbow: Angle is elevation. 0 is down, 90 is forward/horizontal?
        # In sim: efficiency = sin(elbow). 
        # If elbow=90 (high elbow), arm is effectively providing better leverage.
        # Let's map "elbow_elevation" to the angle of the upper arm relative to body (horizontal).
        # 0 = vertical down (along body), 90 = horizontal forward.
        
        # Actually in swimming "High Elbow Catch":
        # Upper arm rotates internally, elbow stays high near surface.
        # Let's visualize: 
        # View from Side. Surface at y=0.
        # Shoulder at y=-0.2 (underwater).
        
        # Baseline
        rad = np.radians(elbow_angle_deg)
        # For viz, let's say elbow angle 0 is pointing down (y=-1), 90 is pointing forward (x=1).
        # x_elbow = cos(angle_from_down)
        # y_elbow = -sin(angle_from_down)
        # But parameter is "elevation".
        
        # Let's assume standard frame: Shoulder (0,0).
        # Upper arm vector (length 1)
        # If elevation is 90 (high), elbow is at same depth as shoulder?
        # Or relative to vertical?
        # Let's approximate: 2D side projection.
        # angle implies angle with vertical?
        # 0 deg = arm straight down.
        # 90 deg = arm straight forward (Superman).
        # The catch happens when arm is forward. "High elbow" means elbow is above hand.
        
        # Simplified:
        # Upper arm angle: -45 deg (entering) to -90 (vertical).
        # We visualize the "Catch" moment.
        # Assume upper arm is at 45 deg forward-down.
        # "Elbow Elevation" in this context usually refers to the internal angle or position relative to hand.
        # Let's just use the parameter as the angle of the upper arm for simplicity of the visual.
        
        ux = np.cos(np.radians(-45)) 
        uy = np.sin(np.radians(-45))
        
        ex, ey = ux, uy
        
        # Forearm flaring down
        # Hand pitch or "High elbow" implies forearm is vertical?
        # A high elbow stroke has the forearm dangling vertical while elbow is high.
        # Deep catch (bad) has straight arm.
        
        # If elbow is high (param high), forearm points down more.
        # If elbow is low (param low), forearm is flat?
        
        # Let's use `elbow_elevation` as a proxy for "How vertical is the forearm?"
        # Actually "Elbow Elevation" usually means High Elbow CATCH.
        
        # Let's just draw two segments.
        # Segment 1 (Upper Arm): Fixed angle for catch start (e.g. 30 deg below surface)
        # Segment 2 (Forearm): Angle depends on "Efficiency".
        # If Efficiency/Elevation is high, Forearm is vertical (paddle).
        # If Low, Forearm is inline (slipping).
        
        # Logic: 
        # UpperArm: (0,0) to (1, -0.5)
        # Forearm: depends on param.
        
        # Good stroke (High param): Forearm points DOWN (-90 deg).
        # Bad stroke (Low param): Forearm points BACK/DOWN (-45 deg).
        
        # Let's heuristicize:
        forearm_angle = -90 if elbow_angle_deg > 60 else -45 - (elbow_angle_deg/2)
        
        fx = ex + np.cos(np.radians(forearm_angle))
        fy = ey + np.sin(np.radians(forearm_angle))
        
        ax[ax_idx].plot([sx, ex], [sy, ey], 'o-', lw=4, color=color, label="Upper Arm")
        ax[ax_idx].plot([ex, fx], [ey, fy], 'o-', lw=4, color=color, alpha=0.6, label="Forearm")
        ax[ax_idx].set_xlim(-0.5, 2.5)
        ax[ax_idx].set_ylim(-2, 0.5)
        ax[ax_idx].axhline(0, color='blue', linestyle='--', alpha=0.3, label="Water Surface")
        ax[ax_idx].set_title(f"{label}\nElbow Elev: {elbow_angle_deg:.0f}°")
        ax[ax_idx].set_aspect('equal')

    get_arm_points(baseline_params['elbow_elevation_deg'], baseline_params['hand_pitch_deg'], 'red', "Baseline (Catch)", 0)
    get_arm_points(optimized_params['elbow_elevation_deg'], optimized_params['hand_pitch_deg'], 'green', "Optimized (Catch)", 1)
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Posture comparison saved to {save_path}")

def generate_report(baseline_res, optimized_res, save_path="report.md"):
    base_p = baseline_res["params"]
    opt_p = optimized_res["best_params"]
    
    lines = []
    lines.append("# Swim Form Optimization Report")
    lines.append("## Parameter Recommendations")
    lines.append("| Parameter | Baseline | Optimized | Change | Recommendation |")
    lines.append("|---|---|---|---|---|")
    
    for k in base_p.keys():
        b_val = base_p[k]
        o_val = opt_p[k]
        delta = o_val - b_val
        
        # Simple rule-based recommendations
        rec = ""
        if k == "elbow_elevation_deg":
            if delta > 5: rec = "Raise elbow higher during catch"
            elif delta < -5: rec = "Lower elbow slightly"
        elif k == "kick_amplitude_cm":
            if delta < -5: rec = "Reduce kick size (too wide)"
            elif delta > 5: rec = "Increase kick power/width"
        elif k == "hand_pitch_deg":
            if abs(delta) > 5: rec = "Adjust hand entry angle"
            
        lines.append(f"| {k} | {b_val:.2f} | {o_val:.2f} | {delta:+.2f} | {rec} |")
        
    lines.append("\n## Performance Gains")
    base_m = baseline_res["metrics"]
    opt_m = optimized_res["best_metrics"]
    
    vel_gain = (opt_m["avg_velocity"] - base_m["avg_velocity"]) / base_m["avg_velocity"] * 100
    
    lines.append(f"- **Velocity Improvement**: {vel_gain:.1f}%")
    lines.append(f"- **Distance Per Stroke**: {base_m['distance_per_stroke']:.2f}m -> {opt_m['distance_per_stroke']:.2f}m")
    
    with open(save_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Report saved to {save_path}")
