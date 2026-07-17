#####################################################################################
#                               Imports and init                                    #
#####################################################################################

import gmshMesh_class as g
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from tqdm import tqdm

test_load = g.gmshMesh('cylinder.msh', 3)
print('Ok')

test_load.inspect_mesh()
print('---------------------------------------')

test_load.calculate_volumes()
print(f'Volumes: {len(test_load.element_volumes)}')

test_load.calculate_shape_functions()
print(f'gradients: {len(test_load.element_gradients)}')

print('---------------------------------------')
N = len(test_load.nodes)


#####################################################################################
#                  Simulation initial conditions and parameters                     #
#####################################################################################

#Numerics
time_step=0.1
time_steps=10

#Physics
Ra = 20
Pr = 1

u_x = np.zeros((time_steps, N))
u_y = np.zeros((time_steps, N))
u_z = np.zeros((time_steps, N))

theta = np.zeros((time_steps, N))
p = np.zeros((time_steps, N))

#Extres
plot_special=True
plot_special2=False


#####################################################################################
#                           Build FEM system                                        #
#####################################################################################

#Initialize global matrices
RESULTING_GLOBAL_STIFFNESS_MATRIX = lil_matrix((5*N, 5*N))
RESULTING_GLOBAL_RHS_VECTOR = np.zeros(5*N)

#Iterate through ALL elements
for element_id, element_data in tqdm(test_load.elements.items(), desc="Assembling Global Matrix", total=len(test_load.elements)):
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
    n=0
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

            m_local[row_m, 5*j + 0] += val[0]  # u
            m_local[row_m, 5*j + 1] += val[1]  # v
            m_local[row_m, 5*j + 2] += val[2]  # w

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

    if plot_special:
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
