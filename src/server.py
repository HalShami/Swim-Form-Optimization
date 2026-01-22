from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import uuid
import os
import threading
import json
import time

# Import our existing logic
from src.simulator import SwimmerBody, SwimSimulator
from src.optimizer import SwimOptimizer
from src.visualizer import create_animation, plot_comparison, generate_report, plot_swimmer_posture

app = Flask(__name__)
CORS(app) # Allow all origins for demo purposes

# In-memory storage for demo
SESSIONS = {} 
JOBS = {}
# Use absolute paths for uploads/outputs to be safe
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
OUTPUT_FOLDER = os.path.join(BASE_DIR, 'outputs')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route('/api/sessions/create', methods=['POST'])
def create_session():
    data = request.json
    session_id = str(uuid.uuid4())
    
    # Store session data
    SESSIONS[session_id] = {
        "athlete": data.get("athlete", {}),
        "stroke_type": data.get("stroke_type", "freestyle"),
        "created_at": time.time()
    }
    
    return jsonify({
        "session_id": session_id,
        "upload_url": f"/api/sessions/{session_id}/upload"
    })

@app.route('/api/sessions/<session_id>/upload', methods=['PUT', 'POST'])
def upload_files(session_id):
    if session_id not in SESSIONS:
        return jsonify({"error": "Session not found"}), 404
        
    # In a real app, we'd save the files.
    # For this demo, we just acknowledge receipt
    # files would be in request.files
    
    return jsonify({"file_ids": ["demo_sensors_01", "demo_video_01"]})

@app.route('/api/sessions/<session_id>/optimize', methods=['POST'])
def start_optimization(session_id):
    if session_id not in SESSIONS:
        return jsonify({"error": "Session not found"}), 404

    job_id = str(uuid.uuid4())
    data = request.json
    
    # Start async job
    thread = threading.Thread(target=run_optimization_job, args=(session_id, job_id, data))
    thread.start()
    
    return jsonify({
        "job_id": job_id,
        "status": "running"
    })

@app.route('/api/jobs/<job_id>', methods=['GET'])
def get_job_status(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    
    return jsonify(job)

@app.route('/outputs/<path:filename>')
def serve_output(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)

def run_optimization_job(session_id, job_id, options):
    JOBS[job_id] = {"status": "running"}
    
    try:
        session = SESSIONS[session_id]
        athlete_data = session["athlete"]
        
        # 1. Setup Body
        # If athlete data is incomplete/missing, use default from body_template.json
        if not athlete_data or "height_m" not in athlete_data:
             # Use scaffold default
             body = SwimmerBody(1.82, 75, 0.78, 0.32, 0.95, 0.42, 0.44, 0.50)
        else:
            # Map API keys to SwimmerBody keys
            body = SwimmerBody(
                height=athlete_data.get("height_m", 1.82),
                mass=athlete_data.get("mass_kg", 75),
                arm_length=athlete_data.get("arm_length_m", 0.78),
                forearm_length=athlete_data.get("forearm_length_m", 0.32),
                leg_length=athlete_data.get("leg_length_m", 0.95),
                elbow_pos_fraction=athlete_data.get("elbow_pos_fraction", 0.42),
                shoulder_width=athlete_data.get("shoulder_width_m", 0.44),
                torso_length=athlete_data.get("torso_length_m", 0.50)
            )

        # 2. Simulator & Optimizer
        sim = SwimSimulator(body)
        optimizer = SwimOptimizer(sim)
        
        # 3. Baseline (Simulate "current" stroke)
        # In a real app, we'd extract params from uploaded sensor files.
        # Here we use the generic baseline.
        baseline_res = optimizer.generate_baseline()
        
        # 4. Optimize
        # Use small budget for demo speed
        budget = options.get("optimization_options", {}).get("budget", 20)
        optimized_res = optimizer.optimize(n_calls=int(budget))
        
        # 5. Generate Outputs
        job_dir = os.path.join(OUTPUT_FOLDER, job_id)
        os.makedirs(job_dir, exist_ok=True)
        
        gif_path = os.path.join(job_dir, "overlay.gif")
        create_animation(baseline_res, optimized_res, save_path=gif_path)
        
        # 6. Construct Result JSON
        base_m = baseline_res["metrics"]
        opt_m = optimized_res["best_metrics"]
        
        instr_list = []
        # Simple instruction logic
        deltas = {}
        for k in baseline_res["params"]:
            b_val = baseline_res["params"][k]
            o_val = optimized_res["best_params"][k]
            diff = o_val - b_val
            deltas[k] = diff
            
            if k == "elbow_elevation_deg" and diff > 5:
                instr_list.append({
                    "phase": "Catch",
                    "instruction": f"Raise elbow by ~{int(diff)}°",
                    "drill": "High-elbow scull"
                })
            elif k == "kick_amplitude_cm" and diff < -5:
                instr_list.append({
                    "phase": "Kick",
                    "instruction": "Reduce kick amplitude (too wide)",
                    "drill": "Tight flutter kick with board"
                })
            elif k == "hand_pitch_deg" and diff > 5:
                 instr_list.append({
                    "phase": "Catch",
                    "instruction": "Adjust hand entry pitch",
                    "drill": "Fingertip drag"
                })

        # Calculate improvement
        v_base = base_m["avg_velocity"]
        v_opt = opt_m["avg_velocity"]
        pct_imp = 0
        if v_base > 0:
            pct_imp = ((v_opt - v_base) / v_base) * 100

        result_payload = {
            "baseline_metrics": {
                "meters_per_stroke": base_m["distance_per_stroke"],
                "velocity": base_m["avg_velocity"],
                "energy_cost": base_m["energy_cost"]
            },
            "optimized_metrics": {
                "meters_per_stroke": opt_m["distance_per_stroke"],
                "velocity": opt_m["avg_velocity"],
                "energy_cost": opt_m["energy_cost"]
            },
            "percent_improvement": pct_imp,
            "delta_actions": deltas,
            "instruction_set": instr_list,
            "rendered_files": {
                "overlay_gif_url": f"/outputs/{job_id}/overlay.gif"
            }
        }
        
        JOBS[job_id] = {
            "status": "done",
            "results": result_payload
        }
        
    except Exception as e:
        print(f"Job failed: {e}")
        import traceback
        traceback.print_exc()
        JOBS[job_id] = {"status": "failed", "error": str(e)}

if __name__ == '__main__':
    # Run on 0.0.0.0 to be accessible
    app.run(host='0.0.0.0', port=5000, debug=True)
