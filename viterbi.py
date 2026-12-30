import viterbi_python
import numpy as np

def viterbi(
    initial_state_distribution: np.ndarray,
    state_transition_matrix: np.ndarray,
    observation_matrix: np.ndarray,
    observations: np.ndarray,
    ):
    initial_state_distribution = np.ascontiguousarray(initial_state_distribution, dtype = np.float64)
    state_transition_matrix = np.ascontiguousarray(state_transition_matrix, dtype = np.float64)
    observation_matrix = np.ascontiguousarray(observation_matrix, dtype = np.float64)
    observations = np.ascontiguousarray(observations, dtype = np.uintp)

    if initial_state_distribution.ndim != 1:
        raise Exception(f"initial_state_distribution must be 1-dimensional, but shape is {initial_state_distribution.shape}")
    num_hidden_states = initial_state_distribution.shape[0]
    if state_transition_matrix.shape != (num_hidden_states, num_hidden_states):
        raise Exception(f"Expected shape { (num_hidden_states, num_hidden_states) } for state_transition_matrix, but got {state_transition_matrix.shape}")
    if observations.ndim != 1:
        raise Exception(f"observations must be 1-dimensional, but shape is {observations.shape}")
    if observation_matrix.ndim != 2:
        raise Exception(f"observation_matrix must be 2-dimensional, but shape is {observation_matrix.shape}")


    out_opt_path = np.zeros((observations.shape[0],), dtype = np.uintp)
    out_opt_log_prob = np.array(0.0, dtype = np.float64)

    viterbi_python.run_viterbi(
            initial_state_distribution,
            state_transition_matrix,
            observation_matrix,
            observations,
            out_opt_path,
            out_opt_log_prob
    )

    return (out_opt_path, out_opt_log_prob.item())

path, log_prob = viterbi([1.], [[1.]], [[0.1, 0.9]], [0,1])
print(path)
print(np.exp(log_prob))

