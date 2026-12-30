import viterbi_python
import numpy as np

initial_state_distribution = np.array([1.], dtype=np.float64)
state_transistion_matrix = np.array([
    [1.]
], dtype = np.float64)
observation_matrix = np.array([
    [.2, .8],
], dtype = np.float64)
observations = np.array([0,0,1], dtype = np.uintp)
out_opt_path = np.zeros((2,), dtype = np.uintp)
opt_log_prob = np.array(0., dtype = np.float64)
viterbi_python.run_viterbi(initial_state_distribution, state_transistion_matrix, observation_matrix, observations, out_opt_path, opt_log_prob)
print(np.exp(opt_log_prob))
print(f"Expected: {0.2**2 * 0.8}")
