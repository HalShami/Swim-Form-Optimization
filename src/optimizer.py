import numpy as np
from skopt import gp_minimize
from skopt.space import Real, Integer
from src.simulator import SwimSimulator, SwimmerBody, calculate_objective
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SwimOptimizer:
    def __init__(self, simulator: SwimSimulator):
        self.sim = simulator
        
        # Define search space for the 8 parameters
        # action_vector: [
        #     entry_angle_deg,          (-20, 20)
        #     elbow_elevation_deg,      (0, 90)
        #     hand_pitch_deg,           (0, 45)
        #     pull_curve_param,         (0.0, 1.0)
        #     kick_amplitude_cm,        (10, 50)
        #     kick_frequency_hz,        (0.5, 4.0)
        #     ankle_pointing_deg,       (0, 30) (flexibility limit?) 
        #     recovery_elbow_angle_deg  (45, 135)
        # ]
        self.space = [
            Real(-20.0, 20.0, name='entry_angle_deg'),
            Real(20.0, 110.0, name='elbow_elevation_deg'), # 90 is high elbow
            Real(0.0, 45.0, name='hand_pitch_deg'),
            Real(0.0, 1.0, name='pull_curve_param'),
            Real(10.0, 60.0, name='kick_amplitude_cm'),
            Real(0.5, 5.0, name='kick_frequency_hz'),
            Real(0.0, 45.0, name='ankle_pointing_deviation_deg'), 
            Real(45.0, 160.0, name='recovery_elbow_angle_deg')
        ]
        
        self.param_names = [d.name for d in self.space]

    def objective_wrapper(self, x):
        """
        Wrapper for skopt. Note skopt minimizes, so we return negative objective.
        """
        metrics = self.sim.simulate_cycle(x)
        score = calculate_objective(metrics)
        return -score  # Minimize negative score

    def optimize(self, n_calls=50):
        logger.info(f"Starting Bayesian Optimization with {n_calls} calls...")
        
        res = gp_minimize(
            self.objective_wrapper,
            self.space,
            n_calls=n_calls,
            random_state=42,
            n_initial_points=10,
            verbose=False
        )
        
        best_params = res.x
        best_score = -res.fun
        
        logger.info(f"Optimization finished. Best Score: {best_score:.4f}")
        
        # Run one last sim to get metrics for best params
        best_metrics = self.sim.simulate_cycle(best_params)
        
        return {
            "best_params": dict(zip(self.param_names, best_params)),
            "best_score": best_score,
            "best_metrics": best_metrics,
            "full_result": res
        }

    def generate_baseline(self):
        # A "typical" average swimmer profile
        baseline_params = [
            -5.0,   # entry_angle
            30.0,   # elbow_elevation (low elbow, common error)
            20.0,   # hand_pitch
            0.5,    # pull_curve
            30.0,   # kick_amplitude
            1.5,    # kick_freq
            15.0,   # ankle_pointing
            90.0    # recovery_elbow
        ]
        metrics = self.sim.simulate_cycle(baseline_params)
        return {
            "params": dict(zip(self.param_names, baseline_params)),
            "metrics": metrics,
            "score": calculate_objective(metrics)
        }
