import h5py
import numpy as np
import os
import logging
import read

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

