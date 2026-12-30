import robotic

from robotic_env import *
from pprint import pp
print(robotic.__version__)

## this overwrites a helper method for desribing a push as NLP...
class KOMO_ManipulationHelper_Tweaked (ry.KOMO_ManipulationHelper):
    def straight_push(self, time_interval, obj, gripper, table):
        helperStart = f'_straight_pushStart_{gripper}_{obj}_{time_interval[0]}'
        if not self.komo.getConfig().getFrame(helperStart, False):
            helper_frame = self.komo.addFrameDof(helperStart, obj, ry.JT.hingeZ, True)

        self.komo.addObjective([time_interval[1]], ry.FS.AlignYWithDiff, [helperStart, obj], ry.OT.eq, [1e0], [], 1)

        self.komo.addObjective([time_interval[0]], ry.FS.negDistance, [gripper, obj], ry.OT.eq, [1e1], [-.035])
        self.komo.addObjective([time_interval[0]], ry.FS.positionRel, [gripper, helperStart], ry.OT.eq, 1e1*np.array([[1., 0., 0.], [0., 0., 1.]]))
        self.komo.addObjective([time_interval[0]], ry.FS.positionRel, [gripper, helperStart], ry.OT.ineq, 1e1*np.array([[0., 1., 0.]]), [.0, -.03, .0])
        self.komo.addObjective([time_interval[0]], ry.FS.vectorXDiff, [gripper, helperStart], ry.OT.eq, [1e0])

        self.freeze_relativePose([time_interval[1]], gripper, obj)
    
        return helperStart


class PrivilegedTeacher:
    def generate_data(self, n_episodes, verbose=1):
        env = RoboticGym(time_limit=3., withArm=True, controlMode='qPos', random_reset=True, sim_verbose=0)
        self.C = env.C
        dataset = { 'observations': [], 'actions': [], 'next_observations':[],
                    'rewards':[], 'terminals':[],
                    'episode_seed':[], 'episode_start':[] }

        episode = 0
        seed = -1
        print('-- generating data --')
        while episode<n_episodes:
            seed += 1
            env.reset(seed=seed)
            # C.view(True, f'reset {i}')
            # continue

            # first 'geometrically' plan a manipulation, using an NLP solver
            path = self.plan(self.C, verbose)
            if path is None:
                continue

            pathT = path.shape[0]
            envT = env.time_limit/env.tau_env

            if env.controlMode=='qDelta':
                # then open-loop rollout the action sequence in the gym.Env
                vel_scale = 70. #pathT/env.time_limit

                # the policy maps state+time to a delta (rescaled to velocities) relative to the path reference
                pi = lambda x, t: vel_scale*(path[min(int(pathT*t/(envT-5)),pathT-1)] - x[:7])
            elif env.controlMode=='eeDelta':
                def pi(x,t):
                    idx = min(int(pathT * t / envT), pathT - 1)
                    # idx = t
                    joint_pos = path[idx]
                    C_copy = ry.Config()
                    C_copy.addConfigurationCopy(env.C)
                    C_copy.setJointState(joint_pos)

                    ee_target = C_copy.getFrame("l_gripper").getTransform()
                    ee_current = env.C.getFrame("l_gripper").getTransform()

                    ee_delta = np.linalg.inv(ee_current) @ ee_target
                    ee_so3 = ry.Quaternion().setMatrix(ee_delta[:3, :3]).getLog()
                    ee_trans = ee_delta[:3, 3].squeeze()
                    action = np.concatenate([ee_trans, ee_so3, [path[idx, -1]]])

                    return action

            else:
                pi = lambda x, t: path[min(int(pathT*t/(envT-5)),pathT-1)]

            # rollout and save data
            dataset['episode_seed'].append(np.array(seed, dtype=np.int32))
            dataset['episode_start'].append(np.array(len(dataset['observations']), dtype=np.int32))
            env.random_reset=False
            env.rollout(pi, dataset, view=verbose>0)
            env.random_reset=True

            print(episode, seed, end='\r', flush=True)
            episode += 1

        print('\n-- done --')


        # convert the data lists to np arrays
        for k,v in dataset.items():
            v = np.vstack(v)
            dataset[k] = v
            print(f'dataset {k}: shape={v.shape} min={v.min()} max={v.max()} mean={v.mean()} std={v.std()}')

        return dataset

    def plan(self, C: ry.Config, verbose):
        viewer = C.get_viewer()
        gripper = 'gripper'
        obj = 'box'
        table = 'table'
        target = 'target'

        manip = KOMO_ManipulationHelper_Tweaked()
        manip.setup_sequence(C, 2)

        manip.komo.addFrameDof('obj_trans', table, ry.JT.transXY, False, obj)
        manip.komo.addRigidSwitch(1., ['obj_trans', obj])
        manip.straight_push([1.,2.], obj, gripper, table)
        manip.komo.addObjective([2.], ry.FS.positionDiff, [obj, target], ry.OT.eq, 1e1*np.array([[1,0,0],[0,1,0]]))
        manip.solve(verbose)
        if not manip.ret.feasible:
            return None
        else:
            # manip.komo.view(True, f'feasible: {manip.ret}')
            pass

        motion0 = manip.sub_motion(0, accumulated_collisions=False)
        motion0.approachPush([.85, 1.], gripper, .03)
        motion0.no_collisions([.15,.85], [obj, 'plate'], .02)
        motion0.no_collisions([], [table, 'plate'], .0)
        motion0.solve(verbose)
        if not motion0.ret.feasible:
            return None
        else:
            if verbose>0:
                motion0.komo.set_viewer(viewer)
                motion0.komo.view_play()

        motion1 = manip.sub_motion(1, accumulated_collisions=False)
        motion1.solve(verbose)
        if not motion1.ret.feasible:
            return None
        else:
            if verbose>0:
                motion1.komo.set_viewer(viewer)
                motion1.komo.view_play()

        
        path0 = motion0.komo.getPath()
        path1 = motion1.komo.getPath()[:,:7]
        path = np.concatenate((path0, path1), axis=0)
        return path


def render_data(dataset):
    # this is not simulation! just displaying the data in the view window
    env = RoboticGym(time_limit=3., withArm=True, controlMode='qPos', random_reset=True, sim_verbose=0)
    i = 0
    box = env.C.getFrame('box')
    for s in dataset['observations']:
        env.C.setJointState(s[:7])
        box.setPosition(s[14:17])
        env.C.view(False, f'state {i}')
        time.sleep(.01)
        i += 1


if __name__ == '__main__':
    n = 200
    filename = f'dataset-{n}.npy'
    np.random.seed(0)

    teacher = PrivilegedTeacher()
    # dataset = teacher.generate_data(n, verbose=0)
    # np.save(filename, [dataset], allow_pickle=True)
    
    dataset = np.load(filename, allow_pickle=True)[0]
    render_data(dataset)
