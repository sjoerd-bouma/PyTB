import numpy as np
import json
from multiprocessing import shared_memory

import logging

logger = logging.getLogger("PyTB.utils")

def _itemsize(dtype):
    """Return size (in bytes) of given dtype"""
    itemsize = np.dtype(dtype).itemsize
    return max(itemsize, 1) # some dtypes (such as 'bytes') for some reason have itemsize 0
class SharedBuffer:

    def __init__(self, name, create=False, shape=1024, dtype=np.int16, metadata_shape=None, metadata_dtype=np.int64):
        logger.info(f"Creating SharedBuffer with name {name}, shape {shape}, dtype {dtype} and size {np.prod(shape)} * {_itemsize(dtype)}.")
        self._shm = shared_memory.SharedMemory(name=name, create=create, size=np.prod(shape) * _itemsize(dtype))
        self._index = shared_memory.SharedMemory(name=name+'__index', create=create, size=16)

        if create:
            sequence = [
                json.dumps(shape), np.dtype(dtype).str,
                json.dumps(metadata_shape), np.dtype(metadata_dtype).str,
                0] # shape, dtype, metadata shape, metadata dtype, n_connections
        else:
            sequence = None
        self._registry = shared_memory.ShareableList(name=name+'__registry', sequence=sequence)

        self.shape = tuple(json.loads(self._registry[0]))
        self.index = np.ndarray(2, np.int64, buffer=self._index.buf)
        self.dtype = np.dtype(self._registry[1])
        self._metadata_shape = json.loads(self._registry[2])
        self._metadata_dtype = np.dtype(self._registry[3])

        if self._metadata_shape is not None: # initialize metadata
            # assert tuple(metadata_shape)[0] == tuple(shape)[0], "Metadata shape does not match data shape"
            self._shm_meta = shared_memory.SharedMemory(
                name=name+'__meta', create=create,
                size=np.prod(self._metadata_shape) * _itemsize(self._metadata_dtype)
            )
            self._metadata = np.ndarray(self._metadata_shape, dtype=self._metadata_dtype, buffer=self._shm_meta.buf)
        else:
            self._shm_meta = None
            self._metadata = self.shape[0] * [None,]

        self.name = name
        self._registry[-1] += 1 # add a connection

        self._store = np.ndarray(self.shape, dtype=self.dtype, buffer=self._shm.buf)

    def put(self, data=None, metadata=None):
        first_index, last_index = self.index
        new_index = (last_index + 1) % self.shape[0]
        if new_index == first_index: # buffer is full
            raise ValueError(f"SharedBuffer '{self.name}' is full, cannot accept more data...") #TODO replace with waiting / timeout logic?

        if data is not None:
            self._store[last_index] = data

        if metadata is not None:
            self._metadata[last_index] = metadata

        self.index[1] = new_index # update new last index

        return self._store[last_index]

    def read(self):
        first_index, last_index = self.index

        if last_index != first_index:
            return self._store[first_index], self._metadata[first_index]
        return None, None # buffer is empty

    def free(self):
        first_index, last_index = self.index

        if first_index == last_index: # buffer is empty
            return None

        first_index = (first_index + 1) % self.shape[0]
        self.index[0] = first_index

    def close(self):
        self._shm.close()
        self._index.close()
        if self._shm_meta is not None:
            self._shm_meta.close()

        self._registry[-1] -= 1
        n_connections = self._registry[-1]
        self._registry.shm.close()

        if n_connections <= 0:
            self.unlink() # automatically close underlying memory if no processes are connected

        # finally, set all shared memory objects to None to avoid weird crashes
        # if SharedBuffer is accessed after 'close()' has been called
        self._store = None
        self._registry = None
        self._metadata = None

        return n_connections

    def unlink(self):
        self._shm.unlink()
        self._index.unlink()
        self._registry.shm.unlink()
        if self._shm_meta is not None:
            self._shm_meta.unlink()

    @property
    def n_connections(self):
        """Number of connections to SharedBuffer"""
        if self._registry: # if closed
            return self._registry[-1]


#TODO - consider implementing this by modifying __setitem__ and flush() of a h5py.Dataset instead
class WriteBuffer():

    def __init__(self, ds, maxlen=64, chunk_size=2000):
        self._ds = ds
        self._buffer = {}
        self._maxlen = maxlen
        self._chunk_size = chunk_size
        pass

    def write(self, index, data):
        self._buffer[index] = data
        if len(self._buffer) > self._maxlen:
            self._flush_partial()

    def _flush_partial(self):
        if self._buffer:
            min_index = min(self._buffer.keys())
            max_index = min_index
            while max_index in self._buffer:
                max_index += 1

            self._ds[min_index*self._chunk_size:max_index*self._chunk_size] = np.concat(
                [self._buffer.pop(k) for k in range(min_index, max_index)]
                )

            return max_index - min_index

        return 0

    def flush(self):
        """Flush the write buffer"""
        while self._buffer:
            self._flush_partial()