import numpy as np
import mujoco
import gymnasium

# =================================================================================================================================================================================================================
# Class Definition
class Hoverboard(gymnasium.Env):
    def __init__(self,XML_path):
        super().__init__()
        input_dim = 11
        self.hbmodel = mujoco.MjModel.from_xml_path(XML_path)
        self.hbdata = mujoco.MjData(self.hbmodel)
        self.step_count = 0                                                                                                                    # Step counter in Mujoco Step function

        # Hoverboard-Rider System Parameters
        self.R = self.hbmodel.body("chassis").pos[2]
        self.h = self.hbmodel.body("pendulum_mass").pos[2]
        self.pm_id = self.hbmodel.body("pendulum_mass").id

        # Impulse Parameters (Internal Torque on Rider-Board Joint)
        self.rid_sigma = np.array([15.0, 10.0])
        self.rid_tau = 0.5
        self.rid_scale = 1.0
        self.rid_state = np.zeros(2)
    
        ## Hoverboard Data
        self.timestep = self.hbmodel.opt.timestep                                                                                               # Timestep [sec]
        self.n_sub = 10                                                                                                                         # Frameskips
        self.dt_ctrl = self.n_sub*self.timestep                                                                                                 # Timestep of Control Input [sec]
        self.max_count = int(round(10/self.dt_ctrl))                                                                                            # Max number of Timesteps [.]
        self.g = self.hbmodel.opt.gravity[2]                                                                                                    # Gravity [m/sec^2]
        self.ctrl_dim = self.hbmodel.nu                                                                                                         # Number of control inputs
        self.ctrl_low = self.hbmodel.actuator_ctrlrange[:,0]                                                                                    # Lower Bound for Control Inputs [N.m]
        self.ctrl_high = self.hbmodel.actuator_ctrlrange[:,1]                                                                                   # High Bound for Control Inputs [N.m]        
        self.observation_space = gymnasium.spaces.Box(low= -np.inf, high= np.inf, shape=(input_dim,), dtype=np.float64)                         # Observation space definition
        self.action_space = gymnasium.spaces.Box(low= self.ctrl_low, high= self.ctrl_high, shape=(self.ctrl_dim,), dtype=np.float64)            # Action space definition

        ## States indices
        self.th = self.hbmodel.joint("pend_hinge_y").qposadr[0]
        self.gamma = self.hbmodel.joint("pend_hinge_x").qposadr[0]
        self.phi_R = self.hbmodel.joint("right_hinge").qposadr[0]
        self.phi_L = self.hbmodel.joint("left_hinge").qposadr[0]
        self.psi = self.hbmodel.joint("chassis_hinge_z").qposadr[0]
        self.xi = self.hbmodel.joint("chassis_hinge_x").qposadr[0]
        self.z = self.hbmodel.joint("chassis_z").qposadr[0]

        # Velocity indices
        self.thdot = self.hbmodel.joint("pend_hinge_y").dofadr[0]
        self.gammadot = self.hbmodel.joint("pend_hinge_x").dofadr[0]
        self.phidot_R = self.hbmodel.joint("right_hinge").dofadr[0]
        self.phidot_L = self.hbmodel.joint("left_hinge").dofadr[0]
        self.psidot = self.hbmodel.joint("chassis_hinge_z").dofadr[0]
        self.xidot = self.hbmodel.joint("chassis_hinge_x").dofadr[0]
        self.zdot = self.hbmodel.joint("chassis_z").dofadr[0]

    def _schedule_impulses(self):
        self.events = []
        if self.imp_scale <= 0:
            return
        horizon = self.max_count*self.dt_ctrl
        for _ in range(self.np_random.poisson(self.imp_rate*horizon)):
            t = self.np_random.uniform(self.imp_t0, horizon)
            dur = self.np_random.uniform(*self.imp_T)
            F_mag = self.imp_scale*self.np_random.uniform(*self.imp_F)
            phi = self.np_random.uniform(0, 2*np.pi)
            s0 = int(t/self.timestep)
            s1 = s0 + max(1, int(dur/self.timestep))
            self.events.append((s0, s1, F_mag*np.array([np.cos(phi), np.sin(phi), 0.0])))

    def reset(self,seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.hbmodel, self.hbdata)
        self.rid_state = np.zeros(2)
        self.hbdata.qfrc_applied[:] = 0
        self.step_count = 0

        th_ini = self.np_random.uniform(-np.deg2rad(20), np.deg2rad(20))
        gamma_ini = self.np_random.uniform(-np.deg2rad(20), np.deg2rad(20))
        thdot_ini = 0
        gammadot_ini = 0

        self.hbdata.qpos[self.th] = th_ini             # th_ini
        self.hbdata.qpos[self.gamma] = gamma_ini          # gamma_ini

        self.hbdata.qvel[self.thdot] = thdot_ini
        self.hbdata.qvel[self.gammadot] = gammadot_ini
        mujoco.mj_forward(self.hbmodel,self.hbdata)
        return self._get_obs(),{}

    def step(self, action):
        self.hbdata.ctrl[:] = action
        terminate = False
        a = np.exp(-self.dt_ctrl/self.rid_tau)
        self.rid_state = a*self.rid_state + np.sqrt(1 - a*a)*self.rid_sigma*self.np_random.standard_normal(2)
        tau = self.rid_scale*self.rid_state
        self.hbdata.qfrc_applied[self.thdot]    = tau[0]
        self.hbdata.qfrc_applied[self.gammadot] = tau[1]
        for _ in range(self.n_sub):
            mujoco.mj_step(self.hbmodel, self.hbdata)
            terminate, *_ = self._check_done()
            if terminate:
                break
        reward = self._compute_reward(terminate)
        self.step_count += 1
        obs = self._get_obs()
        truncate = self.step_count >= self.max_count
        return obs, reward, terminate, truncate, {}

    def _get_obs(self):
        angular_velocity_scale = np.sqrt(np.abs(self.h/self.g))
        length_scale = 1/self.h
        th = self.hbdata.qpos[self.th]
        gamma = self.hbdata.qpos[self.gamma]
        xi = self.hbdata.qpos[self.xi]
        z = self.hbdata.qpos[self.z]*length_scale

        thdot = self.hbdata.qvel[self.thdot]*angular_velocity_scale
        gammadot = self.hbdata.qvel[self.gammadot]*angular_velocity_scale
        psidot = self.hbdata.qvel[self.psidot]*angular_velocity_scale
        phidot_R = self.hbdata.qvel[self.phidot_R]*angular_velocity_scale
        phidot_L = self.hbdata.qvel[self.phidot_L]*angular_velocity_scale
        xidot = self.hbdata.qvel[self.xidot]*angular_velocity_scale
        zdot = self.hbdata.qvel[self.zdot]*angular_velocity_scale*length_scale

        displacement = [th,gamma,xi,z]
        velocity = [thdot,gammadot,psidot,phidot_R,phidot_L,xidot,zdot]
        observation = np.concatenate([displacement,velocity])
        return observation

    def _check_done(self):
        th = self.hbdata.qpos[self.th]
        gamma = self.hbdata.qpos[self.gamma]
        xi = self.hbdata.qpos[self.xi]
        z = self.hbdata.qpos[self.z]
        status_th = bool(abs(th) >= np.deg2rad(40))
        status_gamma = bool(abs(gamma) >= np.deg2rad(40))
        status_xi = bool(abs(xi) >= np.deg2rad(5))
        status_z = bool(abs(z) >= 0.1)
        status = status_th or status_gamma or status_xi or status_z
        return status,status_th,status_gamma,status_xi,status_z

    def _compute_reward(self, terminated):
        # Position Term
        angle_scale = 0.2#np.deg2rad(20)
        th = self.hbdata.qpos[self.th]
        gamma = self.hbdata.qpos[self.gamma]
        xi = self.hbdata.qpos[self.xi]
        z = self.hbdata.qpos[self.z]

        # Velocity Term
        v_long = self.R*(self.hbdata.qvel[self.phidot_R] + self.hbdata.qvel[self.phidot_L])/2
        yawrate = self.hbdata.qvel[self.psidot]

        # Rewards
        alive_bonus = 1
        balance_reward = -(th/angle_scale)**2 - (gamma/angle_scale)**2
        xi_penalty = 0.5*(xi / np.deg2rad(5))**2
        z_penalty  = 0.5*(z / 0.1)**2
        v_penalty = 0.05*min((v_long/0.2)**2, 4)
        yawrate_penalty = 0.05*min((yawrate/0.5)**2, 4)
        
        reward = alive_bonus + balance_reward - xi_penalty - z_penalty - v_penalty - yawrate_penalty
        if terminated:
            reward -= 100
        return reward
        