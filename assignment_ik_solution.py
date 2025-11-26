import numpy as np
import matplotlib.pyplot as plt
import time



#Robot parameters

L1 = 1.0
L2 = 0.7



#Forward kinematics r(q)

def r_of_q(q):
    """
    End-point position r(q) in the base frame
    q: [q1, q2] (radians)
    returns: np.array([x, y])
    """
    q1, q2 = q
    x = L1 * np.cos(q1) + L2 * np.cos(q1 + q2)
    y = L1 * np.sin(q1) + L2 * np.sin(q1 + q2)
    return np.array([x, y])



#Analytical Jacobian J(q) = dr/dq

def jacobian_2link(q):
    """
    Analytical Jacobian J(q) = ∂r/∂q.
    Maps joint velocity qdot to endpoint velocity rdot
    """
    q1, q2 = q
    s1 = np.sin(q1)
    c1 = np.cos(q1)
    s12 = np.sin(q1 + q2)
    c12 = np.cos(q1 + q2)

    j11 = -L1 * s1 - L2 * s12
    j12 = -L2 * s12
    j21 =  L1 * c1 + L2 * c12
    j22 =  L2 * c12

    return np.array([[j11, j12],
                     [j21, j22]])


#Numerical Jacobian (finite difference)
def numeric_jacobian(q, h=1e-6):
    """
    Finite-difference approximation of the Jacobian:
    J_ij ≈ (r_i(q + h e_j) - r_i(q)) / h
    """
    q = np.array(q, dtype=float)
    r0 = r_of_q(q)
    J = np.zeros((2, 2))
    for j in range(2):
        dq = np.zeros(2)
        dq[j] = h
        r1 = r_of_q(q + dq)
        J[:, j] = (r1 - r0) / h
    return J



#Velocity test:  rdot = J(q) qdot

def test_jacobian_velocity(q, qdot):
    """
    Check rdot = J(q) qdot using numerical differentiation of r(q)
    """
    J = jacobian_2link(q)
    rdot_analytic = J @ qdot

    eps = 1e-6
    r_now = r_of_q(q)
    r_next = r_of_q(q + eps * qdot)
    rdot_numeric = (r_next - r_now) / eps

    print("=== Jacobian velocity test ===")
    print("q       =", q)
    print("qdot    =", qdot)
    print("rdot (J*qdot)   =", rdot_analytic)
    print("rdot (finite-d) =", rdot_numeric)
    print("difference       =", rdot_numeric - rdot_analytic)
    print("difference norm  =", np.linalg.norm(rdot_numeric - rdot_analytic))
    print()



#IK Method 1: Jacobian inverse / pseudoinverse

def ik_jacobian_inverse(q_init, r_goal,
                        max_iters=500,
                        tol=1e-4,
                        gain=0.5,
                        dq_max=0.3):
    """
    Inverse kinematics using Jacobian pseudoinverse
    q_{k+1} = q_k + gain * dq
    with dq = J^+(q_k) * (r_goal - r(q_k)), clipped to dq_max
    """
    q = np.array(q_init, dtype=float)
    history = [q.copy()]

    for k in range(max_iters):
        r_now = r_of_q(q)
        e = r_goal - r_now
        err_norm = np.linalg.norm(e)

        if err_norm < tol:
            print(f"[J-inverse] converged in {k} iterations, error = {err_norm:.3e}")
            return q, np.array(history)

        J = jacobian_2link(q)
        J_pinv = np.linalg.pinv(J)
        dq = J_pinv @ e

        # Limit step size in joint space for smoother paths
        step_norm = np.linalg.norm(dq)
        if step_norm > dq_max and step_norm > 0.0:
            dq = dq * (dq_max / step_norm)

        q = q + gain * dq
        history.append(q.copy())

    print(f"[J-inverse] Max iterations reached. Final error = {err_norm:.3e}")
    return q, np.array(history)


#IK Method 2: Jacobian transpose (gradient descent)

def ik_jacobian_transpose(q_init, r_goal,
                          max_iters=2000,
                          tol=1e-4,
                          alpha=0.05):
    """
    Inverse kinematics using Jacobian transpose (gradient descent)
    q_{k+1} = q_k + alpha * J(q_k)^T * (r_goal - r(q_k))

    This is a simple, fixed-step version (no adaptive step size),
    which gives a much smoother EE trajectory (no zigzag),
    while keeping the same animation including the workspace circle
    """
    q = np.array(q_init, dtype=float)
    history = [q.copy()]

    for k in range(max_iters):
        r_now = r_of_q(q)
        e = r_goal - r_now
        err_norm = np.linalg.norm(e)

        if err_norm < tol:
            print(f"[J-transpose] converged in {k} iterations, error = {err_norm:.3e}")
            return q, np.array(history)

        J = jacobian_2link(q)
        dq = alpha * (J.T @ e)

        # (Optional) very gentle safeguard on maximum step:
        max_step = 0.3
        step_norm = np.linalg.norm(dq)
        if step_norm > max_step and step_norm > 0.0:
            dq = dq * (max_step / step_norm)

        q = q + dq
        history.append(q.copy())

    print(f"[J-transpose] Max iterations reached. Final error = {err_norm:.3e}")
    return q, np.array(history)



#Animation of the 2-link arm

def animate_trajectory(Q_hist, r_goal=None, title="2-link IK"):
    """
    Draw the 2-link arm over time using matplotlib.
    """
    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect('equal')

    # Pre-compute end-effector trajectory
    Q_hist = np.array(Q_hist)
    ee_traj = np.array([r_of_q(q) for q in Q_hist])
    x_traj = ee_traj[:, 0]
    y_traj = ee_traj[:, 1]

    reach = L1 + L2
    ax.set_xlim(-reach - 0.3, reach + 0.3)
    ax.set_ylim(-reach - 0.3, reach + 0.3)
    
    # Determine skip factor for long trajectories
    total_frames = len(Q_hist)
    if total_frames > 200:
        skip = max(1, int(total_frames / 200))
        indices = list(range(0, total_frames, skip)) + [total_frames - 1]
        print(f"  Animating {len(indices)} frames out of {total_frames}")
    else:
        indices = range(total_frames)

    for idx in indices:
        q = Q_hist[idx]
        q1, q2 = q
        base = np.array([0.0, 0.0])
        joint = np.array([L1 * np.cos(q1), L1 * np.sin(q1)])
        end = r_of_q(q)

        ax.cla()
        ax.set_aspect('equal')
        ax.set_xlim(-reach - 0.3, reach + 0.3)
        ax.set_ylim(-reach - 0.3, reach + 0.3)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(title)
        ax.grid(True)

        # Plot full end-effector trajectory
        ax.plot(x_traj, y_traj, "c--", linewidth=1, alpha=0.6, label="EE trajectory")

        # Robot links and joints
        ax.plot([base[0], joint[0]], [base[1], joint[1]], "-o",
                linewidth=3, markersize=6, label="Link 1")
        ax.plot([joint[0], end[0]], [joint[1], end[1]], "-o",
                linewidth=3, markersize=6, label="Link 2")

        # Base joint
        ax.plot(base[0], base[1], "ko", markersize=10, label="Base")

        # First joint
        ax.plot(joint[0], joint[1], "o", markersize=10, label="Joint 1")

        # End-effector
        ax.plot(end[0], end[1], "ro", markersize=10, label="End-effector")

        # Start and final EE positions
        start = ee_traj[0]
        final = ee_traj[-1]
        ax.plot(start[0], start[1], "go", markersize=12, label="Start EE", alpha=0.7)
        ax.plot(final[0], final[1], "bo", markersize=12, label="Final EE", alpha=0.7)

        # Target position
        if r_goal is not None:
            ax.plot(r_goal[0], r_goal[1], "r*", markersize=15, label="Target",
                    markeredgecolor='black', markeredgewidth=1)

        # Workspace circle
        circle = plt.Circle((0, 0), L1 + L2, fill=False,
                            linestyle='--', alpha=0.3, label='Max reach')
        ax.add_patch(circle)

        # Legend
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize=8)

        plt.pause(0.005)

    plt.ioff()
    plt.show()



#TASK 1: Simple kinematic simulator

def task1_simulator():
    """Simple kinematic simulator (Task 1)"""
    print("=== TASK 1: Kinematic Simulator ===")
    q_start = np.array([0.0, 0.0])
    q_end   = np.array([np.pi/4, -np.pi/3])

    print(f"q_start = {q_start}, r_start = {r_of_q(q_start)}")
    print(f"q_end   = {q_end}, r_end   = {r_of_q(q_end)}")

    steps = 100
    Q_hist = [
        q_start + (q_end - q_start) * (i / steps)
        for i in range(steps + 1)
    ]
    animate_trajectory(Q_hist, title="Task 1: 2-link simulator")



#TASK 2: Jacobian calculation and velocity test

def task2_jacobian_velocity():
    """Task 2: Jacobian calculation and velocity test"""
    print("=== TASK 2: Jacobian Calculation and Velocity Test ===")

    q0 = np.array([0.5, -0.3])
    print(f"q0 = {q0}")
    print(f"r0 = {r_of_q(q0)}")

    # Calculate Jacobian using both methods
    J_analytical = jacobian_2link(q0)
    J_numerical = numeric_jacobian(q0)
    
    print("Analytical Jacobian J(q0):")
    print(J_analytical)
    print("\nNumerical Jacobian J(q0):")
    print(J_numerical)
    print("\nDifference (numerical - analytical):")
    print(J_numerical - J_analytical)
    print(f"Max abs difference in J: {np.max(np.abs(J_numerical - J_analytical))}")

    # Desired end-effector velocity
    v_dir = np.array([1.0, 0.0])
    v_dir = v_dir / np.linalg.norm(v_dir)
    v_des = 0.2 * v_dir
    
    print(f"\nDesired EE velocity v_des = {v_des}")

    # Compute joint velocities
    J0 = jacobian_2link(q0)
    qdot = np.linalg.pinv(J0) @ v_des
    
    print(f"Computed joint velocities qdot = {qdot}")

    # Verify
    test_jacobian_velocity(q0, qdot)

    # Build trajectory
    T = 1.5
    steps = 150
    ts = np.linspace(0.0, T, steps + 1)
    Q_hist = [q0 + t * qdot for t in ts]

    r0 = r_of_q(q0)
    r_goal_dir = r0 + 2.0 * v_des

    animate_trajectory(Q_hist, r_goal=r_goal_dir, 
                      title="Task 2: EE velocity direction test")



#TASK 3: IK methods - individual functions

def task3A_standard_inverse():
    """Task 3A: Standard case with Jacobian Inverse"""
    print("=== TASK 3A: IK (Jacobian Inverse, standard) ===")
    q0 = np.array([0.0, 0.0])
    r_goal = np.array([1.0, 0.5])
    
    print(f"q0     = {q0}")
    print(f"r_goal = {r_goal}")
    
    q_final, hist = ik_jacobian_inverse(q0, r_goal)
    print(f"Final q = {q_final}")
    print(f"Final r = {r_of_q(q_final)}")
    
    animate_trajectory(hist, r_goal, title="Task 3A: IK (Jacobian Inverse, standard)")


def task3B_standard_transpose():
    """Task 3B: Standard case with Jacobian Transpose"""
    print("=== TASK 3B: IK (Jacobian Transpose, standard) ===")
    q0 = np.array([0.0, 0.0])
    r_goal = np.array([1.0, 0.5])
    
    print(f"q0     = {q0}")
    print(f"r_goal = {r_goal}")
    
    q_final, hist = ik_jacobian_transpose(q0, r_goal)
    print(f"Final q = {q_final}")
    print(f"Final r = {r_of_q(q_final)}")
    
    animate_trajectory(hist, r_goal, title="Task 3B: IK (Jacobian Transpose, standard)")


def task3A_different_start_inverse():
    """Task 3A: Different start with Jacobian Inverse"""
    print("=== TASK 3A: IK (Jacobian Inverse, different start) ===")
    q0 = np.array([np.pi/4, np.pi/4])
    r_goal = np.array([0.5, 1.2])
    
    print(f"q0     = {q0}")
    print(f"r_goal = {r_goal}")
    
    q_final, hist = ik_jacobian_inverse(q0, r_goal)
    print(f"Final q = {q_final}")
    print(f"Final r = {r_of_q(q_final)}")
    
    animate_trajectory(hist, r_goal, title="Task 3A: IK (Jacobian Inverse, different start)")


def task3B_different_start_transpose():
    """Task 3B: Different start with Jacobian Transpose"""
    print("=== TASK 3B: IK (Jacobian Transpose, different start) ===")
    q0 = np.array([np.pi/4, np.pi/4])
    r_goal = np.array([0.5, 1.2])
    
    print(f"q0     = {q0}")
    print(f"r_goal = {r_goal}")
    
    q_final, hist = ik_jacobian_transpose(q0, r_goal)
    print(f"Final q = {q_final}")
    print(f"Final r = {r_of_q(q_final)}")
    
    animate_trajectory(hist, r_goal, title="Task 3B: IK (Jacobian Transpose, different start)")




if __name__ == "__main__":
    print("="*60)
    print("ROBOTICS I - 2-Link Manipulator IK Assignment")
    print("="*60)
    print("Choose ONE function below, uncomment it, and run:")
    print("  task1_simulator()")
    print("  task2_jacobian_velocity()")
    print("  task3A_standard_inverse()")
    print("  task3B_standard_transpose()")
    print("  task3A_different_start_inverse()")
    print("  task3B_different_start_transpose()")
    print("Currently, nothing is executing.")
    

    # Uncomment
    task1_simulator()
    #task2_jacobian_velocity()
    #task3A_standard_inverse()
    #task3B_standard_transpose()
    #task3A_different_start_inverse()
    #task3B_different_start_transpose()
