#define PY_SSIZE_T_CLEAN
#include <Python.h>

/* Scan the exact initialized positions and independently check the prompt.
   The Python caller still compares the resulting debt to its controller. */
static PyObject *
scan(PyObject *self, PyObject *args)
{
    PyObject *cached, *expected, *valid, *prompt;
    if (!PyArg_ParseTuple(args, "O!O!OO!", &PyList_Type, &cached,
                          &PyList_Type, &expected, &valid, &PyTuple_Type, &prompt)) {
        return NULL;
    }
    Py_ssize_t cached_len = PyList_GET_SIZE(cached);
    Py_ssize_t expected_len = PyList_GET_SIZE(expected);
    Py_ssize_t prompt_len = PyTuple_GET_SIZE(prompt);
    if (cached_len < prompt_len) {
        PyErr_SetString(PyExc_RuntimeError, "KV token versions diverged from prompt or dirty debt");
        return NULL;
    }
    for (Py_ssize_t pos = 0; pos < prompt_len; ++pos) {
        int equal = PyObject_RichCompareBool(
            PyList_GET_ITEM(cached, pos), PyTuple_GET_ITEM(prompt, pos), Py_EQ);
        if (equal != 1) {
            if (equal == 0) {
                PyErr_SetString(PyExc_RuntimeError, "KV token versions diverged from prompt or dirty debt");
            }
            return NULL;
        }
    }
    PyObject *iterator = PyObject_GetIter(valid);
    if (iterator == NULL) {
        return NULL;
    }
    PyObject *debt = PySet_New(NULL);
    if (debt == NULL) {
        Py_DECREF(iterator);
        return NULL;
    }
    PyObject *index;
    while ((index = PyIter_Next(iterator)) != NULL) {
        Py_ssize_t pos = PyLong_AsSsize_t(index);
        if (pos < 0 || pos >= cached_len || pos >= expected_len) {
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_IndexError, "initialized position outside KV token ledger");
            }
            Py_DECREF(index);
            break;
        }
        int different = PyObject_RichCompareBool(
            PyList_GET_ITEM(cached, pos), PyList_GET_ITEM(expected, pos), Py_NE);
        if (different != 0 && (different < 0 || PySet_Add(debt, index) < 0)) {
            Py_DECREF(index);
            break;
        }
        Py_DECREF(index);
    }
    Py_DECREF(iterator);
    if (PyErr_Occurred()) {
        Py_DECREF(debt);
        return NULL;
    }
    return debt;
}

static PyMethodDef methods[] = {
    {"scan", scan, METH_VARARGS, "Collect differing initialized KV entries and check the prompt."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_mixedq_gap_kv_ledger", NULL, -1, methods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC
PyInit__mixedq_gap_kv_ledger(void)
{
    return PyModule_Create(&module);
}
