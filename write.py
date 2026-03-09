import h5py
import numpy as np
import os
import logging
import read
import utils

logger = logging.getLogger('PyTB.write')


class HDF5Writer:

    def __init__(self, debug : bool = False):
        """
        Write transient-buffer data to HDF5

        Parameters
        ----------
        debug : bool, default False
            If True, produce some debug plots.
        """
        self._packets = dict()
        self._debug = debug
        pass

    def parse(self, packet : bytes):
        """
        Parse a UDP transient raw data packet

        Parameters
        ----------
        packet : bytes
            The UDP packet to read. Should be 7066 bytes
            (66-byte header + 7000 bytes data).

        Returns
        -------
        int
           0 if successfully parsed, 1 if not.
        """

        try:
            results_dict = read.parse_packet(packet)
            header = results_dict['header']
            station_info = header['station_info']
            antenna_input_index = header['antenna_input_index']
            if (station_info, antenna_input_index) not in self._packets:
                self._packets[(station_info, antenna_input_index)] = dict(
                    headers=[], data=[])
            self._packets[(station_info, antenna_input_index)]['headers'].append(header)
            self._packets[(station_info, antenna_input_index)]['data'].append(results_dict['data'])
            return 0

        except Exception as e:
            logger.error("Failed to parse UDP packet", exc_info=e)
            return 1


    def write(self, filename : str):
        """
        Write data to HDF5 output file

        Parameters
        ----------
        filename : str
            Filename to write data to

        """

        if os.path.exists(filename):
            logger.warning(f'Previous file exists at {filename}, data may be overwritten...')

        with h5py.File(filename, 'a') as f:
            n_packets = 0
            for key, d in self._packets.items():
                hdrs = d['headers']
                rsn, idx, counts = np.unique(
                    [hdr['RSN'] for hdr in hdrs], return_index=True, return_counts=True)

                # check for duplicates (same timestamp)
                duplicate_packets = len(hdrs) - len(rsn)
                if duplicate_packets:
                    logger.error(
                        f'Station, antenna {key} contains {duplicate_packets} packets with duplicate timestamps:'
                        f" {str(rsn[counts>1])}"
                    )

                # check that packets come in 2000 sample intervals
                dt = np.diff(rsn)
                dt_expected = dt == 2000
                if not all(dt_expected):
                    weird_dt = dt % 2000
                    missing = np.sum((dt - 2000) // 2000)

                    if any(weird_dt):
                        logger.error(
                            f"Station, antenna {key} contains {np.sum(weird_dt.astype(bool))} timestamps"
                            f" that differ by {str(np.unique(weird_dt))} samples from the expectation (2000)."
                        )

                    if missing:
                        logger.error(
                            f'Station, antenna {key} is missing {missing} packets.'
                        )

                # check that all packets come with the same source_info
                # (= sampling rate, ...)
                # TODO: double check that gn_index should always be constant
                src_info, src_index, src_counts = np.unique(
                    [hdr['source_info'] for hdr in hdrs],
                    return_index=True, return_counts=True)

                if len(src_info) > 1:
                    logger.error(
                        f"{key} got different values for property 'source_info':"
                        f" {str(src_info)} occurring {str(src_counts)} times..."
                    )
                # TODO - exclude packets with 'different' source info rather than
                # pretending everything is okay?
                source_info = read.unpack_source_info(src_info[np.argmax(src_counts)])
                sampling_rate = read.sampling_rate_from_f_adc[source_info['f_adc']]
                times = (rsn - min(rsn)) / sampling_rate # time in ns since first packet

                # combine the packets, sort according to timestamp
                data = np.vstack([d['data'][i] for i in idx])

                # write the data to file - we create one group per antenna
                group = f.create_group('{}/{}'.format(*key))
                group.create_dataset('times[ns]', data=times)
                group.create_dataset('data', data=data)
                group.attrs['sampling_rate[GHz]'] = sampling_rate
                group.attrs['antenna_band_index'] = source_info['antenna_band_index']
                group.attrs['nyquist_zone_index'] = source_info['nyquist_zone_index']
                group.attrs['rsn'] = min(rsn)
                n_packets += len(times)

                if self._debug:
                    import pytb.plot
                    try:
                        pytb.plot.make_debug_plots(times, data, sampling_rate, save_fig='./{}_{}.pdf'.format(*key))
                    except Exception as e:
                        logger.error(
                            'An exception occurred while trying to produce debug plots.',
                            exc_info=e)

        logger.info(f'Wrote {n_packets} packets to {filename}')


# TODO replace with lotus logic at some point
def write_to_hdf5(filename : str, input_buffers : list, specifications : dict) -> int:
    """
    Write (unpacked) TBuf data from multiple SharedBuffer objects to an HDF5 file

    """
    dataset_map = {}
    try:
        with h5py.File(filename, 'a') as f: #TODO: switch to 'w'?
            # create & map datasets to write to
            for key, d in specifications.items():
                dataset_map[d['antenna_index']] = tuple(
                    utils.WriteBuffer(
                        f.require_dataset(
                            name=_dataset_name_from_spec(d) + pol,
                            shape=d['n_samples'], dtype=np.int16)
                        )
                    for pol in ('X', 'Y'))

            logger.info(f'Datasets: {dataset_map}')
            # initialize buffers from which we get input
            buffers = [utils.SharedBuffer(buffer_name) for buffer_name in input_buffers]
            while buffers:
                for i, buffer in enumerate(buffers):
                    data, index = buffer.read()
                    if data is not None: # write!
                        xbuf, ybuf = dataset_map[index[0]]
                        xbuf.write(index[1], data[:,0])
                        ybuf.write(index[1], data[:,1])
                        buffer.free()
                    elif buffer._registry[-1] <= 1: # no more input expected
                        # TODO: may need safeguard in case we reach this point before the unpacker has started?
                        buffer.close()
                        buffers.pop(i) # remove buffer from input list
                    # else: risk of infinite loop if something goes wrong in SharedBuffer logic?

            # finally - flush all remaining data in WriteBuffers
            for d in dataset_map.values():
                for buffer in d:
                    buffer.close()
    except Exception as e:
        logger.exception(exc_info=e)


def _dataset_name_from_spec(spec : dict) -> str:
    station = spec.get('station', "UN000")
    field = spec.get('field', 'UNK')
    antenna_id = spec.get('antenna_index', '000')

    return f'CS{station:03d}/{field}/{antenna_id}'