import numpy as np

from viterbi import _native
from viterbi import viterbi


def test_native_run_viterbi():
    initial_state_distribution = np.array([1.], dtype = np.float64)
    state_transistion_matrix = np.array([
        [1.]
    ], dtype = np.float64)
    observation_matrix = np.array([
        [.2, .8],
    ], dtype = np.float64)
    observations = np.array([0, 0, 1], dtype = np.uintp)
    out_opt_path = np.zeros((observations.shape[0],), dtype = np.uintp)
    opt_log_prob = np.array(0., dtype = np.float64)
    _native.run_viterbi(initial_state_distribution, state_transistion_matrix, observation_matrix, observations, out_opt_path, opt_log_prob)
    assert np.isclose(np.exp(opt_log_prob), 0.2**2 * 0.8)


def test_wrapper_viterbi():
    path, log_prob = viterbi([1.], [[1.]], [[0.1, 0.9]], [0, 1])
    assert path.shape == (2,)
    assert np.isclose(np.exp(log_prob), 0.1 * 0.9)
