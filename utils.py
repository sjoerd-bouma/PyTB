import numpy as np
import json
from multiprocessing import shared_memory

class SharedBuffer:

    def __init__(self, name, create=False, shape=1024, dtype=np.int16, metadata_shape=None, metadata_dtype=np.int64):
        self._shm = shared_memory.SharedMemory(name=name, create=create, size=np.prod(shape) * np.dtype(dtype).itemsize)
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
                size=np.prod(metadata_shape) * np.dtype(metadata_dtype).itemsize
            )
            self._metadata = np.ndarray(self._metadata_shape, dtype=self._metadata_dtype, buffer=self._shm_meta)
        else:
            self._shm_meta = None
            self._metadata = self.shape[0] * [None,]

        self.name = name
        self._registry[-1] += 1 # add a connection

        self._store = np.ndarray(self.shape, dtype=self.dtype, buffer=self._shm.buf)

    def put(self, data=None, metadata=None):
        first_index, last_index = self.index
        last_index = (last_index + 1) % self.shape[0]
        if last_index == first_index: # buffer is full
            raise ValueError(f"SharedBuffer '{self.name}' is full, cannot accept more data...") #TODO replace with waiting / timeout logic?

        if data is not None:
            self._store[last_index][:] = data

        if metadata is not None:
            self._metadata[last_index] = metadata

        self.index[1] = last_index # update new last index

        return self._store[last_index]

    def read(self):
        first_index, last_index = self.index

        if last_index != first_index:
            return self._store[first_index], self._metadata[first_index]
        pass # buffer is empty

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

        return n_connections

    def unlink(self):
        self._shm.unlink()
        self._index.unlink()
        self._registry.shm.unlink()
        if self._shm_meta is not None:
            self._shm_meta.unlink()
