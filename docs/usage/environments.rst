.. _environments:

Environments
============

``panda-gym`` includes:

- 1 robot: 
    - the Franka Emika Panda robot,
- 6 tasks:
    - **Reach**: the robot must place its end-effector at a target position,
    - **Push**: the robot has to push a cube to a target position,
    - **Slide**: the robot has to slide an object to a target position,
    - **Pick and place**: the robot has to pick up and place an object at a target position,
    - **Stack**: the robot has to stack two cubes at a target position,
    - **Flip**: the robot must flip the cube to a target orientation,
- 2 control modes:
    - **End-effector displacement control**: the action corresponds to the displacement of the end-effector.
    - **Joints control**: the action corresponds to the individual motion of each joint,
- 2 reward types:
    - **Sparse**: the environment return a reward if and only if the task is completed,
    - **Dense**: the closer the agent is to completing the task, the higher the reward.

By default, the reward is sparse and the control mode is the end-effector displacement.
The complete set of environments present in the package is presented in the following list.

Sparse reward, end-effector control (default setting)
-----------------------------------------------------

* ``PandaReach-v3``
* ``PandaPush-v3``
* ``PandaSlide-v3``
* ``PandaPickAndPlace-v3``
* ``PandaStack-v3``
* ``PandaFlip-v3``

Dense reward, end-effector control
----------------------------------

* ``PandaReachDense-v3``
* ``PandaPushDense-v3``
* ``PandaSlideDense-v3``
* ``PandaPickAndPlaceDense-v3``
* ``PandaStackDense-v3``
* ``PandaFlipDense-v3``

Sparse reward, joints control
-----------------------------

* ``PandaReachJoints-v3``
* ``PandaPushJoints-v3``
* ``PandaSlideJoints-v3``
* ``PandaPickAndPlaceJoints-v3``
* ``PandaStackJoints-v3``
* ``PandaFlipJoints-v3``

Dense reward, joints control
----------------------------

* ``PandaReachJointsDense-v3``
* ``PandaPushJointsDense-v3``
* ``PandaSlideJointsDense-v3``
* ``PandaPickAndPlaceJointsDense-v3``
* ``PandaStackJointsDense-v3``
* ``PandaFlipJointsDense-v3``

Push observations
-----------------

The four Push variants (``PandaPush-v3``, ``PandaPushDense-v3``,
``PandaPushJoints-v3`` and ``PandaPushJointsDense-v3``) return the same
observation dictionary. The ``Joints`` suffix changes the action space, not
the observation layout, and the ``Dense`` suffix changes the reward.

The dictionary contains three ``float32`` arrays:

.. list-table::
   :header-rows: 1
   :widths: 20 10 70

   * - Key
     - Shape
     - Meaning
   * - ``observation``
     - ``(18,)``
     - Robot and object state, in the order described below.
   * - ``achieved_goal``
     - ``(3,)``
     - Current position of the object's center, equal to ``observation[6:9]``.
   * - ``desired_goal``
     - ``(3,)``
     - Target position of the object's center. It is sampled on reset and
       remains fixed during the episode.

The 18 entries in ``observation`` are concatenated as follows. The slices use
Python's zero-based, stop-exclusive indexing.

.. list-table::
   :header-rows: 1
   :widths: 15 60 25

   * - Slice
     - Meaning
     - Units
   * - ``[0:3]``
     - End-effector position ``(x, y, z)``
     - m
   * - ``[3:6]``
     - End-effector linear velocity ``(vx, vy, vz)``
     - m/s
   * - ``[6:9]``
     - Object center position ``(x, y, z)``
     - m
   * - ``[9:12]``
     - Object orientation as Euler angles ``(roll, pitch, yaw)``
     - rad
   * - ``[12:15]``
     - Object linear velocity ``(vx, vy, vz)``
     - m/s
   * - ``[15:18]``
     - Object angular velocity ``(wx, wy, wz)``
     - rad/s

Positions, orientations and velocities are expressed in the PyBullet world
frame. The gripper is blocked in Push, so its opening is not included. Arm
joint angles are not included, even with joints control. The target position
is provided separately in ``desired_goal`` rather than in the 18-entry vector.

For example:

.. code-block:: python

    import gymnasium as gym
    import panda_gym

    env = gym.make("PandaPushJointsDense-v3")
    try:
        obs, info = env.reset(seed=0)
        print(obs["observation"].shape)  # (18,)
        print(obs["observation"][6:9])  # current object position
        print(obs["achieved_goal"])  # the same object position
        print(obs["desired_goal"])  # target position
    finally:
        env.close()
