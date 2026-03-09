"""
Module to read in transient-buffer (TB) raw data packets

"""
import numpy as np
import struct
import time
import logging

from utils import SharedBuffer

np.set_printoptions(threshold=25) # for printing debug info

logger = logging.getLogger('PyTB.read')

HEADER_FORMAT = '>cBIHHxxxBHQ' #: struct format of TBuf header

# convert 1-bit f_adc to sampling rate in GHz
sampling_rate_from_f_adc = {0: 0.16, 1: 0.2}

# constant arrays to convert tightly-packed 14-bit data to 16-bits
sign_conversion = np.array([0, 2**13], dtype=np.int16)
bit_multiplier = np.array([0,] + [2**k for k in range(12, -1, -1)], dtype=np.int16)

def unpack_source_info(source_info: int) -> dict:
    """
    Unpack source info into dictionary

    Unpacks the information contained in the long integer
    source info into its labelled components, as described in
    section 3.9.3 L3-SDP to L2-CEP: Transient raw data
    of the LOFAR2.0 STAT to CEP Interface Control Document

    Parameters
    ----------
    source_info : int
        Short (2-byte) integer from raw data packet header

    Returns
    -------
    dict
        Dictionary with the following entries:

        - 'gn_index': global node index (8-bit, used for debugging)
        - 'sample_width': number of bits per sample (4-bit, usually 14);
          note that a 16-bit sample width is stored as 0
        - 'f_adc': bool encoding the sampling rate used
          (0 for 160 MHz, 1 for 200 MHz)
        - 'nyquist_zone_index': index of the Nyquist zone (2-bit)
          0 indicates first Nyquist zone, 1 second Nyquist zone, etc.
        - 'antenna_band_index': 1-bit, 0 for Low Band, 1 for High Band

    """
    # extract bits n+m:n (inclusive) by dividing by 2**n,
    # then take only m+1 bits by using modulo 2**(m+1)
    source_info_dict = dict(
        gn_index = source_info % 2**8,
        sample_width = source_info // 2**8 % 2**4,
        f_adc = source_info // 2**11 % 2,
        nyquist_zone_index = source_info // 2**12 % 4,
        antenna_band_index = source_info // 2**14
    )

    return source_info_dict

def unpack_raw_header(header : bytes, assert_valid : bool = True) -> dict:
    """
    Unpack transient-buffer (TB) header to Python dict.

    Parameters
    ----------
    header : bytes
        The 24-byte transient raw data header.
    assert_valid : bool, default True
        If True, assert that the 'marker', 'version_id', and 'nof_raw_data_per_packet'
        conform to expected values for TB packets.

    Returns
    -------
    dict
        A dict containing the information in the raw data header,
        with the following keys:

        - 'marker' (should be b'r' for raw TB data)
        - 'version_id'
        - 'observation_id'
        - 'station_info'
        - 'source_info' (can be further unpacked using `unpack_source_info`)
        - 'antenna_input_index'
        - 'nof_raw_data_per_packet'
        - 'RSN' (raw sequence number)

    """
    hdr_dict = dict(zip(
        [
            'marker', 'version_id', 'observation_id', 'station_info',
            'source_info', 'antenna_input_index',
            'nof_raw_data_per_packet', 'RSN'],
        struct.unpack(HEADER_FORMAT, header)))

    if assert_valid:
        assert hdr_dict['marker'] == b'r', f"Expect marker 'b'r' but found {hdr_dict['marker']}."
        assert hdr_dict['version_id'] == 2, f"Expect version_id '2' but found {hdr_dict['version_id']}."
        assert hdr_dict['nof_raw_data_per_packet'] == 2000, f"Expect 2000 samples per packet but header claims {hdr_dict['nof_raw_data_per_packet']}."

    return hdr_dict


def unpack_raw_payload(payload: bytes, out=None) -> np.ndarray:
    """
    Unpack tightly-packed transient-buffer bytes into numpy int16 array

    Parameters
    ----------
    payload : bytes
        The transient buffer payload (7000 bytes)
    out : ndarray, optional
        If specified, store the output in the specified array.
        This is passed to ``np.dot``, see docstring there for further info.

    Returns
    -------
    np.ndarray
        The data in the array, as signed 16-bit integers,
        in a numpy array of shape (2000, 2) = (samples, polarizations)

    Notes
    -----
    The raw transient-buffer (TB) data consists of 7000 bytes
    of tightly-packed 14-bit waveform data. This function takes
    the raw bytes as an input, and extracts the 14-bit data by
    treating sets of 4 samples (7 bytes + 1 zero-padding byte)
    as 64-bit unsigned integers, and applying appropriate shifting
    / masking to return the 2000 x 2 (samples x polarizations).
    """
    bit_array = np.unpackbits(np.frombuffer(payload, dtype=np.uint8)).reshape((-1, 2, 14))
    values = np.dot(bit_array, bit_multiplier, out=out)
    values -= sign_conversion[bit_array[..., 0]]

    return values

def parse_packet(packet : bytes) -> dict:
    """
    Convert UDP transient raw data packet

    Parameters
    ----------
    packet : bytes
        The 7066-byte transient raw data packet

    Returns
    -------
    dict
        Dictionary containing the raw transient data
        header and data
    """

    assert len(packet) == 7066, f"Expect packet of length 7066 bytes, but input has length {len(packet)}"

    results_dict = dict(
        header = unpack_raw_header(packet[42:66]),
        data = unpack_raw_payload(packet[66:])
    )
    return results_dict


def unpack_to_buffer(input_buffer : SharedBuffer | str, output_buffer : SharedBuffer | str, timeout : float = 30) -> None:
    """
    Unpack raw TB packets from input buffer to output buffer

    Parameters
    ----------
    input_buffer : SharedBuffer | str
        The input buffer. If a str, attempts to open an existing SharedBuffer with name ``input_buffer``.
    output_buffer : SharedBuffer | str
        The output buffer. If a str, attempts to open an existing SharedBuffer with name ``output_buffer``.

    Other Parameters
    ----------------
    timeout : float, optional
        Maximum amount of time (in seconds) to wait for the next packet from ``input_buffer``,
        after which a TimeoutError will be raised. Default: 30

    """
    if isinstance(input_buffer, str):
        input_buffer = SharedBuffer(input_buffer)
    if isinstance(output_buffer, str):
        output_buffer = SharedBuffer(output_buffer)

    logger.info(f"Start unpacking from {input_buffer.name} to {output_buffer.name}...")
    try:
        while True:
            raw_packet, index = input_buffer.read()
            if index is not None:
                logger.info(f"Unpacking packet with index {index}")
                output_buffer.put(unpack_raw_payload(raw_packet), index)
                input_buffer.free() # release packet from input buffer
                last_failure_time = None # quicker than updating the time every time
            elif input_buffer.n_connections <= 1: # buffer is empty and no more data is coming in
                logger.info(f"Input buffer empty & disconnected, closing buffers...")
                input_buffer.close()
                output_buffer.close()
                break
            else:
                if last_failure_time:
                    if time.time() - last_failure_time > timeout:
                        input_buffer.close()
                        output_buffer.close()
                        raise TimeoutError("No packets received for more than {timeout:.1f} s.")
                    pass
                else:
                    last_failure_time = time.time()
    except Exception as e:
        logger.exception(exc_info=e)

    return None