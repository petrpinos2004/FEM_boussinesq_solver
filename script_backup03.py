#####################################################################################
#                               Imports and init                                    #
#####################################################################################

import gmshMesh_class as g
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from tqdm import tqdm
import time
from scipy.sparse.linalg import bicgstab, spilu, LinearOperator

test_load = g.gmshMesh('BL_refined2.msh', 3)
print('Ok')

test_load.inspect_mesh()
print('---------------------------------------')

test_load.calculate_volumes()
print(f'Volumes: {len(test_load.element_volumes)}')

test_load.calculate_shape_functions()
print(f'gradients: {len(test_load.element_gradients)}')
print('---------------------------------------')

# --- Define Boundaries ---
bottom_plate_set = set()
top_plate_set = set()
wall_nodes_set = set()

# Iterate through all elements to find those belonging to our physical surfaces
for element_id, element_data in test_load.elements.items():
    element_type, tags, element_nodes = element_data
    
    # In .msh files, tags[0] is usually the Physical Group ID
    if tags[0] == 1: # Physical Surface "bottom"
        bottom_plate_set.update(element_nodes)
    elif tags[0] == 2: # Physical Surface "top"
        top_plate_set.update(element_nodes)
    elif tags[0] == 3: # Physical Surface "side"
        wall_nodes_set.update(element_nodes)

# Convert sets to sorted lists for your BC logic
bottom_plate = sorted(list(bottom_plate_set))
top_plate    = sorted(list(top_plate_set))
wall_nodes   = sorted(list(wall_nodes_set))

print(f"Nodes found: Bottom={len(bottom_plate)}, Top={len(top_plate)}, Wall={len(wall_nodes)}")

print(f"Nodes found: Bottom={len(bottom_plate)}, Top={len(top_plate)}, Wall={len(wall_nodes)}")


N = len(test_load.nodes)


#####################################################################################
#                  Simulation initial conditions and parameters                     #
#####################################################################################

#Numerics
time_step=0.005
time_steps=500

#Physics
Ra = 1e4
Pr = 0.774

u_x = np.zeros((time_steps, N))
u_y = np.zeros((time_steps, N))
u_z = np.zeros((time_steps, N))
#noise in velocity to trigger convection
u_z[0, :] = 1e-4 * np.random.rand(N)

theta = np.zeros((time_steps, N))
#trigger convection
#theta[0, :] = 1e-3 * np.random.rand(N)
p = np.zeros((time_steps, N))

#Extres
plot_special=False
plot_special2=False


#####################################################################################
#                           Build FEM system                                        #
#####################################################################################

start_sim = time.perf_counter()  # Start global timer

time_pbar = tqdm(range(time_steps - 1), desc="Overall Simulation", position=0)

for n in time_pbar:
    start_iteration = time.perf_counter()  # Start iteration timer
    
    # 1. Reset Global Matrices
    RESULTING_GLOBAL_STIFFNESS_MATRIX = lil_matrix((5*N, 5*N))
    RESULTING_GLOBAL_RHS_VECTOR = np.zeros(5*N)

    # 2. Assembly Loop
    inner_pbar = tqdm(test_load.elements.items(), 
                      desc=f"  Step {n+1} Assembly", 
                      total=len(test_load.elements), 
                      leave=False, 
                      position=1)

    #Iterate through ALL elements
    for element_id, element_data in inner_pbar:
        element_type, tags, element_nodes = element_data
        
        # Only process 3D elements (tetrahedra)
        if element_type != test_load.element_types['tetrahedron']:
            continue

        volume = test_load.element_volumes[element_id]
        gradients = test_load.element_gradients[element_id]  # List of 4 gradients (one per node)
        
        # Compute centroid for quadrature
        vertices_coords = np.array([test_load.nodes[node] for node in element_nodes])
        centroid = np.mean(vertices_coords, axis=0)
        
        # Get shape functions at centroid
        shape_funcs = test_load.get_shape_functions_at_point(element_id, centroid[0], centroid[1], centroid[2])
        
        n_nodes = len(element_nodes)
        
        #Build LOCAL continuity, energy and momentum matricies
        m_local = np.zeros((5*n_nodes, 5*n_nodes))
        E_local = np.zeros((5*n_nodes, 5*n_nodes))
        E_local_RHS = np.zeros((5*n_nodes))
        p_local = np.zeros((5*n_nodes, 5*n_nodes, 3))
        p_local_RHS = np.zeros((5*n_nodes, 3))

        #Loop across neighbor-nodes
        for i in range(n_nodes):
            row_m = 5*i + 3
            row_E = 5*i + 4
            Ni = shape_funcs[i]
            grad_i = np.array(gradients[i][:3])

            for j in range(n_nodes):
                Nj = shape_funcs[j]      
                grad_j = np.array(gradients[j][:3])
                u_vec = np.array([u_x[n, element_nodes[j] - 1], u_y[n, element_nodes[j] - 1], u_z[n, element_nodes[j] - 1]])

                val = Ni * grad_j * volume  # Continuity equation term (div u) 
                val2 = 1/np.sqrt(Ra*Pr) * np.dot(grad_i, grad_j) * volume #Energy equation (Laplace)
                val3 = Ni * np.dot(u_vec, grad_j) * volume  #Material derivative (spaceterm)
                val_BDF = 1/time_step * ((volume / 10.0) if i == j else (volume / 20.0))  #Material derivative (timeterm)
                val4 = np.sqrt(Pr/Ra) * np.dot(grad_i,grad_j) * volume #Momentum equation (Laplace)

                tau = 0.1 * volume # Stabilization parameter for continuity equation
                stab = tau * np.dot(grad_i, grad_j) * volume

                m_local[row_m, 5*j + 0] += val[0]  # u
                m_local[row_m, 5*j + 1] += val[1]  # v
                m_local[row_m, 5*j + 2] += val[2]  # w
                m_local[row_m, 5*j + 3] += stab  # Coupling pressure equation to pressure variable to improve convergence

                E_local[row_E, 5*j + 4] += val2 + val3 + val_BDF #theta
                E_local_RHS[row_E] += val_BDF*theta[n, element_nodes[j] - 1] #theta RHS

                #Loop across 3 velocity components
                for x in range(3):
                    row_p = 5*i + x
                    val5 = Ni * grad_j[x] * volume  #
                    if x==2:
                        val6 = -(volume / 10.0) if i == j else -(volume / 20.0)
                    else:
                        val6 = 0
                    p_local[row_p, 5*j + x, x] += val3 + val4 + val_BDF   #u
                    p_local[row_p, 5*j + 3, x] += val5 #p
                    p_local[row_p, 5*j + 4, x] += val6  #theta
                    p_local_RHS[row_p, x] += val_BDF*u_vec[x]  #RHS

            #Optinal plots showing visually local
            if plot_special2:
                if element_id==4659:
                    if i==3:
                        g.gmshMesh.check_plot(m_local, 'Continuity_matrix_visual_test')
                        g.gmshMesh.check_plot(E_local, 'Energy_matrix_visual_test')
                        g.gmshMesh.check_plot(E_local_RHS, 'Energy_RHS_vector_visual_test')
                        g.gmshMesh.check_plot(p_local[:, :, x], f'Momentum_{x}_component_matrix_visual_test')
                        g.gmshMesh.check_plot(p_local_RHS[:, x], f'Momentum_{x}_component_RHS_vector_visual_test')

        RESULTING_local_STIFFNESS_MATRIX = m_local + E_local + p_local[:, :, 0] + p_local[:, :, 1] + p_local[:, :, 2] 
        RESULTING_local_RHS_VECTOR = E_local_RHS + p_local_RHS[:, 0] + p_local_RHS[:, 1] + p_local_RHS[:, 2]

        if plot_special2:
            if element_id==4659:
                g.gmshMesh.check_plot(RESULTING_local_STIFFNESS_MATRIX, f'Final_local_matrix_visual_test')
                g.gmshMesh.check_plot(RESULTING_local_RHS_VECTOR, f'Final_local_RHS_vector_visual_test')

        for i_local in range(20):
            node_idx_i = element_nodes[i_local // 5] - 1
            dof_i = i_local % 5
            global_row = 5 * node_idx_i + dof_i
                
            RESULTING_GLOBAL_RHS_VECTOR[global_row] += RESULTING_local_RHS_VECTOR[i_local]
                
            for j_local in range(20):
                node_idx_j = element_nodes[j_local // 5] - 1
                dof_j = j_local % 5
                global_col = 5 * node_idx_j + dof_j
                    
                RESULTING_GLOBAL_STIFFNESS_MATRIX[global_row, global_col] += RESULTING_local_STIFFNESS_MATRIX[i_local, j_local]

    if plot_special:
        g.gmshMesh.check_global(RESULTING_GLOBAL_STIFFNESS_MATRIX, f'Final_global_matrix_visual_test')
        g.gmshMesh.check_global(RESULTING_GLOBAL_RHS_VECTOR, f'Final_global_RHS_vector_visual_test')


    #####################################################################################
    #                                  Force BCS                                        #
    #####################################################################################

    print("Applying BCs (Vectorized)...")

    # 1. Gather all indices and values in lists first
    bc_indices = []
    bc_values = []

    # Velocity DOFs (0, 1, 2) set to 0.0
    all_fixed_nodes = set(bottom_plate + top_plate + wall_nodes)
    for node in all_fixed_nodes:
        for d in [0, 1, 2]:
            bc_indices.append(5 * (node - 1) + d)
            bc_values.append(0.0)

    # Temperature DOFs (4)
    for node in bottom_plate:
        bc_indices.append(5 * (node - 1) + 4)
        bc_values.append(-0.5)
    for node in top_plate:
        bc_indices.append(5 * (node - 1) + 4)
        bc_values.append(0.5)

    # Pressure Pin (3)
    bc_indices.append(5 * (top_plate[0] - 1) + 3)
    bc_values.append(0.0)

    # 2. Apply them directly to the LIL matrix in one pass
    # This bypasses the slow slicing and column-searching logic
    for idx, val in zip(bc_indices, bc_values):
        # Set the RHS
        RESULTING_GLOBAL_RHS_VECTOR[idx] = val
        # Zero the row and put 1.0 on the diagonal
        RESULTING_GLOBAL_STIFFNESS_MATRIX.rows[idx] = [idx]
        RESULTING_GLOBAL_STIFFNESS_MATRIX.data[idx] = [1.0]

    
    #####################################################################################
    #                           Solve system matrix                                     #
    #####################################################################################

    print("Solving the global system matrix")

    sol = spsolve(RESULTING_GLOBAL_STIFFNESS_MATRIX.tocsr(), RESULTING_GLOBAL_RHS_VECTOR)

    #A_csr = RESULTING_GLOBAL_STIFFNESS_MATRIX.tocsr()

    # 1. Create a Preconditioner (This makes the solver MUCH faster)
    #print("Computing ILU preconditioner...")
    # drop_tol=1e-3 is a good balance for 3D Boussinesq
    #ilu = spilu(A_csr, drop_tol=1e-3)
    #M_x = lambda x: ilu.solve(x)
    #M = LinearOperator(A_csr.shape, M_x)

    # 2. Solve using BiCGSTAB with the preconditioner M
    #print("Solving with BiCGSTAB + ILU...")
    #sol, info = bicgstab(A_csr, RESULTING_GLOBAL_RHS_VECTOR, M=M, tol=1e-6, maxiter=1000)

    #if info > 0:
     #   print(f"Warning: BiCGSTAB failed to converge after {info} iterations.")
    #elif info < 0:
    #    print("Error: Illegal input or breakdown in BiCGSTAB.")
    #else:
    #    print("System solved successfully!")

    # --- UNPACK TO n+1 ---
    for i in range(N):
        u_x[n+1, i]   = sol[5*i + 0]
        u_y[n+1, i]   = sol[5*i + 1]
        u_z[n+1, i]   = sol[5*i + 2]
        p[n+1, i]     = sol[5*i + 3]
        theta[n+1, i] = sol[5*i + 4]

    # Update Timers
    iter_time = time.perf_counter() - start_iteration
    total_time = time.perf_counter() - start_sim
    time_pbar.set_postfix({"Step(s)": f"{iter_time:.1f}", "Total(s)": f"{total_time:.1f}", "MaxT": f"{np.max(theta[n+1, :]):.2f}"})

    g.gmshMesh.plot_temperature_slice(n, test_load, theta)
    g.gmshMesh.plot_convection_2d(n, test_load, theta, u_x, u_y, u_z)
    g.gmshMesh.plot_convection_3d(n, test_load, theta, u_x, u_y, u_z)


#####################################################################################
#                               Save Results                                        #
#####################################################################################

results_dict = {
    'u_x': u_x,
    'u_y': u_y,
    'u_z': u_z,
    'p': p,
    'theta': theta,
    'nodes': np.array(list(test_load.nodes.values())) # Saving node coords is helpful
}

filename = f"simulation_results_{Ra}_{Pr}_{time_step}.npz"
np.savez_compressed(filename, **results_dict)
print(f"Results saved to {filename}")

#####################################################################################
#                           Results visualization                                   #
#####################################################################################

print(f"Simulation Complete. Total time: {time.perf_counter() - start_sim:.2f}s")

for t in range(time_steps):
    g.gmshMesh.plot_temperature_slice(t, test_load, theta)

