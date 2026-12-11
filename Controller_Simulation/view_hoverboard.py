import mujoco
import mujoco.viewer
import numpy as np
import matplotlib.pyplot as plt
import time
import torch
import torch.nn as nn
import torch.nn.functional as f

xml_path = "/mnt/c/Users/Admin/Documents/Github/Hoverboard_RL_Controls/Hoverboard_MJCF_Files/hoverboard_4.xml"
weights  = "/mnt/c/Users/admin/Documents/Github/Hoverboard_RL_Controls/PPO_Implementation/PPO_attempt_2_Actor.pth"

model = mujoco.MjModel.from_xml_path(xml_path)
data  = mujoco.MjData(model)

h       = model.body("pendulum_mass").pos[2]
g       = abs(model.opt.gravity[2])
R       = model.body("chassis").pos[2]                   # wheel radius (chassis starts at wheel-axle height)
n_sub   = 10                                             # physics steps per control action
v_scale = np.sqrt(h/g)                                   # angular velocity scale
l_scale = 1/h                                            # length scale
low     = model.actuator_ctrlrange[:,0]
high    = model.actuator_ctrlrange[:,1]

# =================================================================================================================================================================================================================
# Actor Definition
class Policy_Net(nn.Module):
    def __init__(self,input_dim,h1_dim,h2_dim,output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, h1_dim)
        self.fc2 = nn.Linear(h1_dim, h2_dim)
        self.fc3 = nn.Linear(h2_dim, output_dim)
        self.log_std = nn.Parameter(-0.5*torch.ones(2))

    def forward(self,x):
        x = f.relu(self.fc1(x))
        x = f.relu(self.fc2(x))
        mean = self.fc3(x)
        std = torch.exp(self.log_std)
        return mean,std

nn_policy = Policy_Net(11,64,64,2)
nn_policy.load_state_dict(torch.load(weights, map_location="cpu"))
nn_policy.eval()

# Indices
th_id      = model.joint("pend_hinge_y").qposadr[0]
gamma_id   = model.joint("pend_hinge_x").qposadr[0]
xi_id      = model.joint("chassis_hinge_x").qposadr[0]
z_id       = model.joint("chassis_z").qposadr[0]
thdot_id   = model.joint("pend_hinge_y").dofadr[0]
gammadot_id= model.joint("pend_hinge_x").dofadr[0]
psidot_id  = model.joint("chassis_hinge_z").dofadr[0]
phidot_R_id= model.joint("right_hinge").dofadr[0]
phidot_L_id= model.joint("left_hinge").dofadr[0]
xidot_id   = model.joint("chassis_hinge_x").dofadr[0]
zdot_id    = model.joint("chassis_z").dofadr[0]
left_motor_id  = model.actuator("left_motor").id
right_motor_id = model.actuator("right_motor").id

def get_obs():
    """Identical to Hoverboard._get_obs() in Hbd_Env.py"""
    disp = [data.qpos[th_id], data.qpos[gamma_id], data.qpos[xi_id], data.qpos[z_id]*l_scale]
    vel  = [data.qvel[thdot_id]*v_scale, data.qvel[gammadot_id]*v_scale, data.qvel[psidot_id]*v_scale,
            data.qvel[phidot_R_id]*v_scale, data.qvel[phidot_L_id]*v_scale,
            data.qvel[xidot_id]*v_scale, data.qvel[zdot_id]*v_scale*l_scale]
    return np.concatenate([disp, vel])

def policy_torques(obs):
    """Deterministic action: tanh(mean), then affine map to the control range."""
    with torch.no_grad():
        mean, _ = nn_policy(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
    a = torch.tanh(mean).squeeze(0).numpy()
    return low + (a + 1)*(high - low)/2

def failed():
    """Same limits as Hoverboard._check_done()"""
    return (abs(data.qpos[th_id])    >= np.deg2rad(30) or
            abs(data.qpos[gamma_id]) >= np.deg2rad(30) or
            abs(data.qpos[xi_id])    >= np.deg2rad(5)  or
            abs(data.qpos[z_id])     >= 0.1)

# =================================================================================================================================================================================================================
#Initial condition
data.qpos[th_id]    = np.deg2rad(15)
data.qpos[gamma_id] = np.deg2rad(-15)
mujoco.mj_forward(model, data)

# =================================================================================================================================================================================================================
#Logs
time_log, theta_log, thetadot_log, gamma_log, gammadot_log = [], [], [], [], []
Ml_log, Mr_log, psidot_log, phidot_log, r_log = [], [], [], [], []

duration = 100
step_i = 0
torques = policy_torques(get_obs())

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running() and data.time < duration:
        step_start = time.time()

        if step_i % n_sub == 0:                              # new action every dt_ctrl, held in between
            torques = policy_torques(get_obs())
        data.ctrl[left_motor_id]  = torques[0]
        data.ctrl[right_motor_id] = torques[1]

        mujoco.mj_step(model, data)
        step_i += 1
        viewer.sync()

        time_log.append(data.time)
        theta_log.append(data.qpos[th_id])
        gamma_log.append(data.qpos[gamma_id])
        thetadot_log.append(data.qvel[thdot_id])
        gammadot_log.append(data.qvel[gammadot_id])
        psidot_log.append(data.qvel[psidot_id])
        phidot_log.append((data.qvel[phidot_L_id] + data.qvel[phidot_R_id])/2)
        Ml_log.append(torques[0])
        Mr_log.append(torques[1])
        psid = data.qvel[psidot_id]
        r_log.append(0 if psid == 0 else R*(data.qvel[phidot_L_id] + data.qvel[phidot_R_id])/(2*psid))

        if failed():
            print(f"Limits exceeded at t = {data.time:.2f} s  "
                  f"(th={np.rad2deg(data.qpos[th_id]):.1f} deg, gamma={np.rad2deg(data.qpos[gamma_id]):.1f} deg, "
                  f"xi={np.rad2deg(data.qpos[xi_id]):.1f} deg, z={data.qpos[z_id]:.3f} m)")
            break

        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)

# =================================================================================================================================================================================================================
# Plots
fig, (ax1,ax2,ax3,ax4) = plt.subplots(4,1, figsize=(10,12), sharex=True)
for ax, y, lab in [(ax1, np.rad2deg(theta_log), 'Theta [deg]'), (ax2, np.rad2deg(gamma_log), 'Gamma [deg]'),
                   (ax3, np.rad2deg(thetadot_log), 'Thetadot [deg/sec]'), (ax4, np.rad2deg(gammadot_log), 'Gammadot [deg/sec]')]:
    ax.plot(time_log, y, color='red')
    ax.axhline(0, color='black', linestyle='--', linewidth=1.2)
    ax.set_ylabel(lab); ax.set_xlabel('Time [sec]'); ax.grid(True, alpha=0.3)
#ax1.set_ylim(-10,10); ax2.set_ylim(-10,10)
plt.tight_layout(); plt.show()

fig, ax1 = plt.subplots(1,1, figsize=[10,6])
ax1.plot(time_log, Ml_log, color='blue', label='Left Wheel Torque')
ax1.plot(time_log, Mr_log, color='red',  label='Right Wheel Torque')
ax1.axhline(0, color='black', linestyle='--', linewidth=1.2)
ax1.grid(True, alpha=0.3); ax1.set_xlabel('Time [sec]'); ax1.set_ylabel('Motor Torque [N.m]'); ax1.legend()
plt.tight_layout(); plt.show()

fig, (ax1,ax2) = plt.subplots(2,1, figsize=[10,12], sharex=True)
ax1.plot(time_log, r_log, color='black', label='Radius of Curvature')
ax1.plot(time_log, h*np.sin(gamma_log), color='red', label='h*sin(gamma)')
ax1.grid(True, alpha=0.3); ax1.set_ylabel('Radius of Curvature [m]'); ax1.set_ylim(-10,10); ax1.legend()
ax2.plot(time_log, psidot_log, color='red', label='Yaw Rate [rad/sec]')
ax2.axhline(0, color='black', linestyle='--', linewidth=1.2)
ax2.grid(True, alpha=0.3); ax2.set_xlabel('Time [sec]'); ax2.set_ylabel('Yaw Rate [rad/sec]'); ax2.set_ylim(-10,10); ax2.legend()
plt.tight_layout(); plt.show()