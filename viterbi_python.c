#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdbool.h>
#include "viterbi.h"
#include <numpy/arrayobject.h>

static PyObject *say_hello(PyObject *self, PyObject *args) {
    printf("hello!\n");
    Py_RETURN_NONE;
}

static PyObject *print_list(PyObject *self, PyObject *args) {
    printf("Args tuple? %d\n", PyTuple_Check(args));
    printf("Tuple size: %d\n", PyTuple_Size(args));
    PyObject *list;
    int ok = PyArg_ParseTuple(args, "O", &list);
    printf("ok? %d\n", ok);
    printf("length: %d\n", PyObject_Length(list));
    printf("is list? %d\n", PyList_Check(list));
    Py_RETURN_NONE;
}

static bool is_aligned(PyObject *np_array) {
    return (PyArray_FLAGS(np_array) & NPY_ARRAY_CARRAY_RO) == NPY_ARRAY_CARRAY_RO;
}

static PyObject *run_viterbi(PyObject *self, PyObject *args) {
    // Signature:
    //    size_t num_hidden_states,
    //    size_t num_observations,
    //    const double *initial_state_distribution,
    //    const double *state_transistion_matrix,
    //    const double *observation_matrix,
    //    const size_t *observations,
    //    size_t *out_optimal_path,
    //    double *out_optimal_log_prob
    //
    //    Python Signature:
    //    initial_state_distribution: List[float]
    //    state_transistion_matrix: List[List[float]]
    //    observation_matrix: List[List[float]]
    //    observations: List[int]
    PyObject *np_initial_state_distribution;
    PyObject *np_state_transition_matrix;
    PyObject *np_observation_matrix;
    PyObject *np_observations;
    int ok = PyArg_ParseTuple(
            args,
            "OOOO",
            &np_initial_state_distribution,
            &np_state_transition_matrix,
            &np_observation_matrix,
            &np_observations
            );
    if(!ok) return NULL;
    PyArray_Descr *descr;
    int flags;

    if(!PyArray_Check(np_initial_state_distribution)) return NULL;
    if(PyArray_NDIM(np_initial_state_distribution) != 1) return NULL;
    descr = PyArray_DESCR(np_initial_state_distribution);
    if(!is_aligned(np_state_transition_matrix)) return NULL;

    if(!PyArray_Check(np_state_transition_matrix)) return NULL;
    if(PyArray_NDIM(np_state_transition_matrix) != 2) return NULL;
    descr = PyArray_DESCR(np_state_transition_matrix);
    if(!is_aligned(np_state_transition_matrix)) return NULL;

    if(!PyArray_Check(np_observation_matrix)) return NULL;
    if(PyArray_NDIM(np_observation_matrix) != 2) return NULL;
    descr = PyArray_DESCR(np_observation_matrix);
    if(!is_aligned(np_observation_matrix)) return NULL;

    if(!PyArray_Check(np_observations)) return NULL;
    if(PyArray_NDIM(np_observations) != 1) return NULL;
    descr = PyArray_DESCR(np_observations);
    if(!is_aligned(np_observations)) return NULL;

    double *initial_state_distribution = PyArray_DATA(np_initial_state_distribution);
    double *state_transistion_matrix = (double*) PyArray_DATA(np_state_transition_matrix);
    double *observation_matrix = (double*) PyArray_DATA(np_observation_matrix); 
    size_t *observations = (size_t*) PyArray_DATA(np_observations);

    npy_intp *np_initial_state_distribution_shape = PyArray_DIMS(np_initial_state_distribution);
    size_t num_hidden_states = (size_t) *np_initial_state_distribution_shape;
    npy_intp *np_observations_shape = PyArray_DIMS(np_observations);
    size_t num_observations = (size_t) *np_observations_shape;
    npy_intp *np_observation_matrix_shape = PyArray_DIMS(np_observation_matrix);
    size_t num_possible_observations = (size_t) np_observation_matrix_shape[1];

    size_t *out_optimal_path = malloc(sizeof(size_t) * num_observations);
    double out_optimal_log_prob;
    viterbi(
        num_hidden_states,
        num_observations,
        num_possible_observations,
        initial_state_distribution,
        state_transistion_matrix,
        observation_matrix,
        observations,
        out_optimal_path,
        &out_optimal_log_prob
    );
    

    Py_RETURN_NONE;
}

static PyMethodDef viterbi_methods[] = {
    {"say_hello", say_hello, METH_VARARGS, "yeah nice"},
    {"print_list", print_list, METH_VARARGS, "prints a list lol"},
    {"run_viterbi", run_viterbi, METH_VARARGS, "runs viterbi"},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef viterbi_python = {
    .m_base = PyModuleDef_HEAD_INIT,
    .m_name = "viterbi",
    .m_methods = viterbi_methods,
};

PyMODINIT_FUNC PyInit_viterbi_python() {
    if(PyArray_ImportNumPyAPI() < 0) {
        return NULL;
    }
    return PyModuleDef_Init(&viterbi_python);
}

