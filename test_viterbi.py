import viterbi_python
import numpy as np

initial_state_distribution = np.array([.45, .55], dtype=np.float64)
state_transistion_matrix = np.array([
    [.5, .5],
    [.1, .9]
], dtype = np.float64, order='C')
observation_matrix = np.array([
    [.2, .8],
    [.3, .7]
], dtype = np.float64)
observations = np.array([0,1,0,1,0,0,0,1], dtype = np.uintp)
viterbi_python.run_viterbi(initial_state_distribution, state_transistion_matrix, observation_matrix, observations)
