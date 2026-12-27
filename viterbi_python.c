#define PY_SSIZE_T_CLEAN
#include <Python.h>

static PyObject *say_hello(PyObject *self, PyObject *args) {
    printf("hello!\n");
    Py_RETURN_NONE;
}

static PyMethodDef viterbi_methods[] = {
    {"say_hello", say_hello, METH_VARARGS, "yeah nice"},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef viterbi_python = {
    .m_base = PyModuleDef_HEAD_INIT,
    .m_name = "viterbi",
    .m_methods = viterbi_methods,
};

PyMODINIT_FUNC PyInit_viterbi_python() {
    return PyModuleDef_Init(&viterbi_python);
}

