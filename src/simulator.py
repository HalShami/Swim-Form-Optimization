import numpy as np
import dataclasses
from typing import Dict, List, Tuple

@dataclasses.dataclass
class SwimmerBody:
    height: float
    mass: float
    arm_length: float
    forearm_length: float
    leg_length: float
    elbow_pos_fraction: float
    shoulder_width: float
    torso_length: float

    @classmethod
    def from_dict(cls, data: Dict):
        return cls(
            height=data["height"],
            mass=data["mass"],
            arm_length=data["arm_length"],
            forearm_length=data["forearm_length"],
            leg_length=data["leg_length"],
            elbow_pos_fraction=data["elbow_pos_fraction"],
            shoulder_width=data["shoulder_width"],
            torso_length=data["torso_length"]
        )

class SwimSimulator:
    def __init__(self, body: SwimmerBody):
        self.body = body
        self.dt = 0.05  # timestep
        self.rho = 1000.0  # water density
        # Simplified drag coefficients
        self.Cd_hand = 1.1 
        self.Cd_body = 0.5 
        
        # Approximate areas
        self.area_hand = 0.015  # m^2
        self.area_forearm = 0.03 # m^2
        self.area_body = 0.12 # m^2 (frontal)

    def simulate_cycle(self, action_vector: List[float], cycle_duration: float = 1.5) -> Dict:
        """
        Simulate one stroke cycle.
        
        action_vector: [
            entry_angle_deg,
            elbow_elevation_deg,
            hand_pitch_deg,
            pull_curve_param,
            kick_amplitude_cm,
            kick_frequency_hz,
            ankle_pointing_deg,
            recovery_elbow_angle_deg
        ]
        """
        # Unpack actions
        (entry_angle, elbow_elev, hand_pitch, pull_curve, 
         kick_amp, kick_freq, ankle_point, rec_elbow) = action_vector

        timesteps = int(cycle_duration / self.dt)
        
        # State initialization
        pos_x = 0.0 # forward distance
        vel_x = 0.0
        
        time_series = {
            "time": [],
            "vel_x": [],
            "pos_x": [],
            "power": [],
            "instability": [],
            "poses": []
        }
        
        total_energy = 0.0
        instability_accum = 0.0
        
        # Very simplified kinematic model for propulsion
        # We model the cycle phases: Entry, Catch, Pull, Push, Recovery
        
        for t in range(timesteps):
            time = t * self.dt
            phase = (time % cycle_duration) / cycle_duration
            
            # --- Kinematic Pose Calculation (Visualization) ---
            # Body Center (Hip) usually moves forward. We track Shoulder relative to it.
            # Local coords: Shoulder at (0, 0) relative to body frame? 
            # Let's say Hip is at (pos_x, -0.2)
            # Torso is horizontal (simplified).
            
            hip_x = pos_x
            hip_y = -0.3 # depth
            
            shoulder_x = hip_x + self.body.torso_length
            shoulder_y = hip_y
            
            head_x = shoulder_x + 0.2
            head_y = shoulder_y
            
            # Arm Kinematics
            # Phase 0.0 - 0.2: Entry/Glide (Arm forward)
            # Phase 0.2 - 0.7: Pull (Arm rotates down and back)
            # Phase 0.7 - 1.0: Recovery (Arm rotates forward over water)
            
            # Shoulder Angle (0 is forward, -90 down, -180 back)
            if phase < 0.2:
                # Glide: 0 deg roughly
                shoulder_angle = -10 * (phase/0.2) # minor dip
            elif phase < 0.7:
                # Pull: 0 to -180
                p_pull = (phase - 0.2) / 0.5
                shoulder_angle = -10 - (170 * p_pull)
            else:
                # Recovery: -180 to 0 (over water, visualize as +angle or just loop)
                p_rec = (phase - 0.7) / 0.3
                shoulder_angle = -180 + (180 * p_rec)
                
            # Elbow Angle depends on phase and parameters
            if 0.2 <= phase <= 0.7:
                # Pull phase
                # High elbow parameter (elbow_elev) means elbow stays high (y near surface)
                # while hand goes deep? Or elbow flexes more?
                # Let's map elbow_elev to flexion. 
                # If elbow_elev is high (90), we have significant flexion ~90 deg during pull.
                # If low, straight arm.
                
                # Param elbow_elevation_deg ~ 20 (straight) to 110 (bent).
                # Peak flexion at mid-pull
                p_pull = (phase - 0.2) / 0.5
                flex_profile = np.sin(p_pull * np.pi) # 0 -> 1 -> 0
                elbow_flexion = (elbow_elev) * flex_profile 
                
                # Arm Orientation
                # Upper arm follows shoulder angle?
                # Actually "High Elbow" means upper arm stays horizontal longer while forearm drops.
                # This is too complex for 5 mins.
                # Simple Hierarchical Model:
                # Upper Arm angle = shoulder_angle
                # Forearm angle = shoulder_angle - elbow_flexion
                
                pass 
            else:
                # Recovery
                # Flexion driven by recovery_elbow_angle_deg
                p_rec = (phase - 0.7) / 0.3
                flex_profile = np.sin(p_rec * np.pi)
                elbow_flexion = (rec_elbow - 20) * flex_profile # heuristic relative
            
            # Enforce constraints for simple viz
            uarm_angle_rad = np.radians(shoulder_angle)
            elbow_x = shoulder_x + self.body.arm_length * np.cos(uarm_angle_rad)
            elbow_y = shoulder_y + self.body.arm_length * np.sin(uarm_angle_rad)
            
            # Forearm relative to upper arm
            # If "High Elbow", forearm points down vertical while upper arm is horizontal.
            # Our simple model: global forearm angle = upper_arm_angle - flexion
            farm_angle_rad = np.radians(shoulder_angle - elbow_flexion)
            wrist_x = elbow_x + self.body.forearm_length * np.cos(farm_angle_rad)
            wrist_y = elbow_y + self.body.forearm_length * np.sin(farm_angle_rad)
            
            # Leg Kinematics (Kick)
            # Hip Angle (Body Roll? No, simple flutter)
            # Thigh moves sin wave
            kick_phase = (time * kick_freq * 2 * np.pi)
            thigh_angle = (kick_amp / 5.0) * np.sin(kick_phase) # degrees
            
            # Knee Flexion (passive or active lag)
            knee_flex = (kick_amp / 3.0) * np.sin(kick_phase - 1.0) # phase lag
            
            thigh_rad = np.radians(270 + thigh_angle) # 270 is down? No, swimmers horizontal. 180 is back.
            # Legs extend BACK (180 deg) from Hip.
            thigh_rad = np.radians(180 + thigh_angle)
            
            knee_x = hip_x + (self.body.leg_length * 0.5) * np.cos(thigh_rad)
            knee_y = hip_y + (self.body.leg_length * 0.5) * np.sin(thigh_rad)
            
            # Shank/Ankle
            shank_rad = np.radians(180 + thigh_angle - abs(knee_flex)) # Knee only bends one way?
            ankle_x = knee_x + (self.body.leg_length * 0.5) * np.cos(shank_rad)
            ankle_y = knee_y + (self.body.leg_length * 0.5) * np.sin(shank_rad)
            
            pose = {
                "head": (head_x, head_y),
                "shoulder": (shoulder_x, shoulder_y),
                "elbow": (elbow_x, elbow_y),
                "wrist": (wrist_x, wrist_y),
                "hip": (hip_x, hip_y),
                "knee": (knee_x, knee_y),
                "ankle": (ankle_x, ankle_y)
            }
            time_series["poses"].append(pose)

            # Simplified: Horizontal component of hand velocity generates thrust
            
            # Model the propulsive phase (Catch + Pull + Push) roughly 0.2 to 0.7 of cycle
            is_propulsive = 0.2 <= phase <= 0.7
            
            # Base force generation capability based on parameters
            propulsive_force = 0.0
            resistive_drag = 0.0
            
            # Current body velocity drag
            resistive_drag = 0.5 * self.rho * self.Cd_body * self.area_body * (vel_x**2) * np.sign(vel_x)
            
            if is_propulsive:
                # Effective lever arm depends on elbow elevation (mechanics proxy)
                lever_efficiency = np.sin(np.radians(elbow_elev)) 
                
                # Hand pitch affects drag area catching water
                # Optimal pitch is near perpendicular to motion (90 deg to flow), 
                # but input is likely relative to something. 
                # Let's say 0 is flat (bad), 90 is vertical (good for catching water).
                # Parameter "hand_pitch_deg" usually means pitch deviation from optimal 90.
                # If pitch=0 (ideal), cos(0)=1. If pitch=90, cos(90)=0.
                # Wait, earlier I said "hand_pitch_deg" is orientation.
                # Let's assume the parameter is "deviation from ideal".
                # 0 = perfect.
                pitch_efficiency = np.cos(np.radians(hand_pitch)) 
                
                # Pull curve param (0..1) - linearity of pull. 
                # S-curve (higher param) might capture more still water? 
                # Let's assume a sweet spot around 0.5, penalize extremes.
                curve_factor = 1.0 - 2.0 * abs(pull_curve - 0.5)**2
                
                # Hand velocity relative to water (backward speed)
                # Should exceed forward swimming speed to generate thrust
                # Assume a stroke length based on arm length * efficiency
                stroke_len = self.body.arm_length * 2.0 * lever_efficiency
                hand_speed_backward = (stroke_len / (0.5 * cycle_duration)) # approx speed during propulsive phase
                
                # Relative velocity: hand moving back vs water
                # v_hand_world = v_hand_body - v_body_world (scalar, + is forward)
                # v_hand_body is negative (moving back)
                v_hand_body = -hand_speed_backward
                v_rel = v_hand_body - vel_x # velocity of hand relative to still water
                
                # Drag force on hand (propulsion) = 0.5 * rho * Cd * A * v_rel^2
                # But only if v_rel < 0 (moving backwards relative to water)
                if v_rel < 0:
                     # Force on hand is forward (positive)
                    f_hand = 0.5 * self.rho * self.Cd_hand * self.area_hand * (v_rel**2) * pitch_efficiency * curve_factor
                    propulsive_force += f_hand
            
            # Kick component
            # Kick amplitude and frequency contribute to propulsion but high cost
            kick_vel = (kick_amp / 100.0) * kick_freq * 2.0 # approx avg speed
            # Kick propulsion (very simplified)
            f_kick = 0.5 * self.rho * 0.8 * 0.05 * (kick_vel**2) # small area for feet
            
            # Ankle flexibility (pointing) improves kick efficiency
            ankle_factor = np.cos(np.radians(ankle_point)) # 0 deg is straight? Assume input is deviation from straight
            propulsive_force += f_kick * ankle_factor

            # Net Force
            net_force = propulsive_force - resistive_drag
            
            # Acceleration
            acc = net_force / self.body.mass
            
            # Integrate
            vel_x += acc * self.dt
            if vel_x < 0: vel_x = 0 # Can't drift backwards easily in this simple model
            pos_x += vel_x * self.dt
            
            # Energy / Effort estimate
            # Power = Force * Velocity (internal) ~ Force * HandSpeed + KickPower
            # Effort proportional to force squared or similar (metabolic cost)
            effort_instant = (propulsive_force**1.5) + (kick_freq**3) * (kick_amp/10.0) 
            total_energy += effort_instant * self.dt
            
            # Instability (roll/yaw) proxy
            # High recovery elbow angle might cause roll
            # High kick amplitude might cause instability
            instability_instant = (abs(rec_elbow - 90) * 0.1) + (kick_amp * 0.05)
            instability_accum += instability_instant * self.dt

            time_series["time"].append(time)
            time_series["vel_x"].append(vel_x)
            time_series["pos_x"].append(pos_x)
            time_series["power"].append(effort_instant)
            time_series["instability"].append(instability_instant)

        # Metrics
        avg_velocity = pos_x / cycle_duration
        meters_per_stroke = pos_x 
        
        metrics = {
            "distance_per_stroke": meters_per_stroke,
            "avg_velocity": avg_velocity,
            "energy_cost": total_energy,
            "instability_score": instability_accum / cycle_duration,
            "time_series": time_series
        }
        
        return metrics

def calculate_objective(metrics: Dict, alpha=5.0, beta=0.001, gamma=0.05) -> float:
    """
    objective = alpha * avg_vel - beta * energy - gamma * instability
    """
    return (alpha * metrics["avg_velocity"] 
            - beta * metrics["energy_cost"] 
            - gamma * metrics["instability_score"])
