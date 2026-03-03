#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION

#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdint.h>

#define INPUT_BYTES 7000
#define NSAMPLES    4000
#define ROWS        2000
#define COLS        2

/* Core unpacker: 14‑bit big‑endian packed -> int16 */
static void
unpack_14be_to_int16(const uint8_t *in, int16_t *out, size_t nsamples)
{
    uint32_t buf = 0;
    int bits_in_buf = 0;
    size_t i = 0;
    size_t byte_idx = 0;

    while (i < nsamples) {
        /* Fill buffer until we have at least 14 bits */
        while (bits_in_buf < 14 && byte_idx < INPUT_BYTES) {
            buf = (buf << 8) | in[byte_idx++];
            bits_in_buf += 8;
        }

        // /* Take the top 14 bits (MSB‑first) */
        // int shift = bits_in_buf - 14;
        // uint16_t v = (uint16_t)((buf >> shift) & 0x3FFFu);
        // bits_in_buf -= 14;

        // out[i++] = (int16_t)v;

        /* Take the top 14 bits (MSB‑first) */
        int shift = bits_in_buf - 14;
        uint16_t raw = (uint16_t)((buf >> shift) & 0x3FFFu);
        bits_in_buf -= 14;

        /* SIGN‑EXTEND 14‑bit value */
        int16_t v = (raw & 0x2000) ? (raw - 0x4000) : raw;

        out[i++] = v;

    }
}

/* Python wrapper: expects a bytes/bytearray/memoryview of length 7000,
   returns a NumPy array of shape (2000, 2), dtype=int16 */
static PyObject *
py_unpack_14be(PyObject *self, PyObject *args)
{
    PyObject *obj;
    if (!PyArg_ParseTuple(args, "O", &obj))
        return NULL;

    Py_buffer view;
    if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) < 0)
        return NULL;

    if (view.len != INPUT_BYTES) {
        PyErr_Format(PyExc_ValueError,
                     "Expected %d bytes, got %zd", INPUT_BYTES, view.len);
        PyBuffer_Release(&view);
        return NULL;
    }

    npy_intp dims[2] = { ROWS, COLS };
    PyObject *arr = PyArray_SimpleNew(2, dims, NPY_INT16);
    if (!arr) {
        PyBuffer_Release(&view);
        return NULL;
    }

    int16_t *out = (int16_t *)PyArray_DATA((PyArrayObject *)arr);
    unpack_14be_to_int16((const uint8_t *)view.buf, out, NSAMPLES);

    PyBuffer_Release(&view);
    return arr;
}

static PyMethodDef UnpackMethods[] = {
    {"unpack_14be", py_unpack_14be, METH_VARARGS,
     "Unpack 7000 bytes of tightly packed 14‑bit big‑endian ints "
     "into a (2000, 2) int16 NumPy array."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef unpackmodule = {
    PyModuleDef_HEAD_INIT,
    "unpack14be",
    "Unpack 14‑bit big‑endian packed data to int16 NumPy array.",
    -1,
    UnpackMethods
};

PyMODINIT_FUNC
PyInit_unpack14be(void)
{
    import_array();
    return PyModule_Create(&unpackmodule);
}
